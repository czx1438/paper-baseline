"""Reliability-routed dual-path stationary-velocity registration.

The wrapped registration backbone predicts a fine stationary velocity.  A
second path removes locally unsupported high-frequency motion and predicts a
small learned correction.  Frozen-LDM correspondence risk routes each pixel
between the two paths before scaling-and-squaring integration.

All vector fields use the LDMMorph convention: channel 0 is normalized y
displacement and channel 1 is normalized x displacement.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _base_grid(batch: int, height: int, width: int, device, dtype):
    y = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
    x = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((xx, yy), dim=-1)[None].expand(batch, -1, -1, -1)


def warp_vector_field(
    source: torch.Tensor,
    displacement: torch.Tensor,
    *,
    align_corners: bool = True,
) -> torch.Tensor:
    """Sample ``source`` at identity + ``displacement``.

    Both tensors are ``[B,2,H,W]`` in normalized ``[dy, dx]`` convention.
    """
    if source.shape != displacement.shape or source.ndim != 4:
        raise ValueError(
            f"expected equal [B,2,H,W] tensors, got {source.shape} and "
            f"{displacement.shape}"
        )
    batch, channels, height, width = source.shape
    if channels != 2:
        raise ValueError(f"vector field must have two channels, got {channels}")
    grid = _base_grid(batch, height, width, source.device, source.dtype)
    offset = displacement[:, [1, 0]].permute(0, 2, 3, 1)
    return F.grid_sample(
        source,
        grid + offset,
        mode="bilinear",
        padding_mode="border",
        align_corners=align_corners,
    )


def compose_displacements(first: torch.Tensor, second: torch.Tensor):
    """Compose normalized displacements as ``first o second``.

    The returned transform applies ``second`` and then ``first``:
    ``second(x) + first(x + second(x))``.
    """
    return second + warp_vector_field(first, second)


class ScalingAndSquaring(nn.Module):
    """Exponentiate a stationary normalized velocity field."""

    def __init__(self, steps: int = 6):
        super().__init__()
        if steps < 0:
            raise ValueError("steps must be non-negative")
        self.steps = int(steps)

    def forward(self, velocity: torch.Tensor) -> torch.Tensor:
        displacement = velocity / float(2 ** self.steps)
        for _ in range(self.steps):
            displacement = compose_displacements(displacement, displacement)
        return displacement


class SafeVelocityPath(nn.Module):
    """Low-frequency velocity path with a bounded learned correction."""

    def __init__(
        self,
        hidden_channels: int = 24,
        pooling_factor: int = 8,
        correction_limit: float = 0.02,
    ):
        super().__init__()
        if pooling_factor < 1:
            raise ValueError("pooling_factor must be positive")
        self.pooling_factor = int(pooling_factor)
        self.correction_limit = float(correction_limit)
        # fine velocity (2), low-frequency velocity (2), image error (1), risk (1)
        self.correction = nn.Sequential(
            nn.Conv2d(6, hidden_channels, 3, padding=1),
            nn.InstanceNorm2d(hidden_channels, affine=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.InstanceNorm2d(hidden_channels, affine=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, 2, 3, padding=1),
        )
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def low_frequency(self, velocity: torch.Tensor) -> torch.Tensor:
        height, width = velocity.shape[-2:]
        target = (
            max(1, height // self.pooling_factor),
            max(1, width // self.pooling_factor),
        )
        low = F.adaptive_avg_pool2d(velocity, target)
        return F.interpolate(
            low, size=(height, width), mode="bilinear", align_corners=True
        )

    def forward(
        self,
        fine_velocity: torch.Tensor,
        moving: torch.Tensor,
        fixed: torch.Tensor,
        risk: torch.Tensor,
    ):
        low = self.low_frequency(fine_velocity)
        if risk.ndim == 3:
            risk = risk[:, None]
        if risk.shape[-2:] != fine_velocity.shape[-2:]:
            risk = F.interpolate(
                risk, size=fine_velocity.shape[-2:],
                mode="bilinear", align_corners=True,
            )
        image_error = (moving - fixed).abs()
        if image_error.shape[-2:] != fine_velocity.shape[-2:]:
            image_error = F.interpolate(
                image_error, size=fine_velocity.shape[-2:],
                mode="bilinear", align_corners=True,
            )
        correction = self.correction(
            torch.cat((fine_velocity, low, image_error, risk), dim=1)
        )
        correction = self.correction_limit * torch.tanh(correction)
        return low + correction, correction


class ReliabilityRoutedDiffeomorphic(nn.Module):
    """Convert a registration backbone into a risk-routed diffeomorphic model."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        integration_steps: int = 6,
        safe_pooling_factor: int = 8,
        safe_hidden_channels: int = 24,
        correction_limit: float = 0.02,
        initial_gate_strength: float = 0.90,
        minimum_gate_strength: float = 0.50,
        velocity_limit: float = 0.25,
    ):
        super().__init__()
        if not 0.0 <= minimum_gate_strength < initial_gate_strength < 1.0:
            raise ValueError(
                "require 0 <= minimum_gate_strength < "
                "initial_gate_strength < 1"
            )
        if velocity_limit <= 0:
            raise ValueError("velocity_limit must be positive")
        self.backbone = backbone
        self.safe_path = SafeVelocityPath(
            hidden_channels=safe_hidden_channels,
            pooling_factor=safe_pooling_factor,
            correction_limit=correction_limit,
        )
        self.integrator = ScalingAndSquaring(integration_steps)
        self.minimum_gate_strength = float(minimum_gate_strength)
        self.velocity_limit = float(velocity_limit)
        free_initial = (
            (float(initial_gate_strength)-self.minimum_gate_strength)
            / (1.0-self.minimum_gate_strength)
        )
        gate_logit = torch.logit(torch.tensor(free_initial))
        self.gate_strength_logit = nn.Parameter(gate_logit)

    def route(
        self,
        fine_velocity: torch.Tensor,
        moving: torch.Tensor,
        fixed: torch.Tensor,
        risk: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if risk is None:
            raise ValueError("risk is required by the routed model")
        if risk.ndim == 3:
            risk = risk[:, None]
        risk = risk.to(device=fine_velocity.device, dtype=fine_velocity.dtype)
        risk = F.interpolate(
            risk, size=fine_velocity.shape[-2:],
            mode="bilinear", align_corners=True,
        ).clamp(0.0, 1.0)
        safe_velocity, safe_correction = self.safe_path(
            fine_velocity, moving, fixed, risk
        )
        strength = self.minimum_gate_strength + (
            1.0-self.minimum_gate_strength
        ) * torch.sigmoid(self.gate_strength_logit)
        gate = (risk * strength).clamp(0.0, 1.0)
        fused_velocity = (1.0 - gate) * fine_velocity + gate * safe_velocity
        fused_velocity = self.velocity_limit * torch.tanh(
            fused_velocity / self.velocity_limit
        )
        displacement = self.integrator(fused_velocity)
        return {
            "displacement": displacement,
            "fine_velocity": fine_velocity,
            "safe_velocity": safe_velocity,
            "safe_correction": safe_correction,
            "fused_velocity": fused_velocity,
            "gate": gate,
            "gate_strength": strength,
        }

    def forward(
        self,
        moving: torch.Tensor,
        fixed: torch.Tensor,
        *scores: torch.Tensor,
        risk: Optional[torch.Tensor] = None,
        phase_id=None,
    ) -> Dict[str, torch.Tensor]:
        # The original SEY LDMMorph has no phase_id argument.  The routed
        # model deliberately remains compatible with that baseline surface.
        backbone_output = self.backbone(moving, fixed, *scores)
        fine_velocity = (
            backbone_output[0]
            if isinstance(backbone_output, (tuple, list))
            else backbone_output
        )
        output = self.route(fine_velocity, moving, fixed, risk)
        output["backbone_output"] = backbone_output
        return output
