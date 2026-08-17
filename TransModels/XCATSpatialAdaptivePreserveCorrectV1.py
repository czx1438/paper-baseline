"""Spatially adaptive preservation-correction head on top of XCAT V2.

V1 design contract
------------------
* Keep the correspondence-conditioned V2 backbone/LWCA path unchanged.
* Reuse the original V2 reg_head output as the preservation-biased base SVF.
* Capture the 32-channel decoder feature immediately before reg_head.
* Build a high-dimensional correction representation from that decoder feature.
* Apply K basis 3x3 correction kernels with a low-frequency soft spatial router.
* Map the mixed correction representation to a bounded residual velocity.
* Add residual velocity to the base SVF, then use the original
  ScalingAndSquaring integrator.

The correction flow head is zero initialized, so at step 0:
    final_velocity == base_velocity
    final_displacement == base_displacement
exactly (up to the integrator's deterministic arithmetic).
"""
from __future__ import annotations

from typing import Dict, Optional, Type

import torch
import torch.nn as nn
import torch.nn.functional as F


EXPERIMENT_VERSION = "XCATSpatialAdaptivePreserveCorrectV1.0"


def _tv2d(x: torch.Tensor) -> torch.Tensor:
    """Mean absolute first-order TV over the last two dimensions."""
    terms = []
    if x.shape[-2] > 1:
        terms.append((x[..., 1:, :] - x[..., :-1, :]).abs().mean())
    if x.shape[-1] > 1:
        terms.append((x[..., :, 1:] - x[..., :, :-1]).abs().mean())
    return torch.stack(terms).mean() if terms else x.new_zeros(())


class SpatialAdaptiveCorrectionOperator(nn.Module):
    """Low-frequency soft mixture of K full-resolution 3x3 correction kernels.

    The router predicts P(k|x) on a coarse grid. Each expert applies one 3x3
    convolution to the same correction representation. Outputs are mixed at
    every spatial location:

        y(x) = sum_k p_k(x) * (W_k * r)(x)

    Therefore the effective local kernel is

        W(x) = sum_k p_k(x) W_k.

    The router is deliberately low-frequency because the privileged oracle
    established that coarse spatial routing can recover meaningful anatomy gain.
    """

    def __init__(
        self,
        decoder_channels: int = 32,
        correction_channels: int = 64,
        expert_count: int = 4,
        router_hidden: int = 32,
        router_cell_size_px: int = 32,
    ) -> None:
        super().__init__()
        if decoder_channels <= 0 or correction_channels <= 0:
            raise ValueError("feature channel counts must be positive")
        if expert_count < 2:
            raise ValueError("expert_count must be at least 2")
        if router_cell_size_px < 1:
            raise ValueError("router_cell_size_px must be positive")
        self.decoder_channels = int(decoder_channels)
        self.correction_channels = int(correction_channels)
        self.expert_count = int(expert_count)
        self.router_hidden = int(router_hidden)
        self.router_cell_size_px = int(router_cell_size_px)

        # Preserve high-dimensional local structure before any 2-channel flow
        # bottleneck. No BatchNorm: batch size is 1 in the formal protocol.
        self.correction_stem = nn.Sequential(
            nn.Conv2d(self.decoder_channels, self.correction_channels, 3, padding=1),
            nn.PReLU(self.correction_channels),
            nn.Conv2d(self.correction_channels, self.correction_channels, 3, padding=1),
            nn.PReLU(self.correction_channels),
        )

        # Router context sees both the shared decoder representation and the
        # correction representation. The final 1x1 is zero initialized, giving
        # exactly uniform routing at initialization.
        self.router_context = nn.Sequential(
            nn.Conv2d(
                self.decoder_channels + self.correction_channels,
                self.router_hidden,
                kernel_size=1,
            ),
            nn.PReLU(self.router_hidden),
        )
        self.router_body = nn.Sequential(
            nn.Conv2d(self.router_hidden, self.router_hidden, 3, padding=1),
            nn.PReLU(self.router_hidden),
        )
        self.router_logits = nn.Conv2d(self.router_hidden, self.expert_count, 1)
        nn.init.zeros_(self.router_logits.weight)
        nn.init.zeros_(self.router_logits.bias)

        # Exactly one 3x3 basis kernel per expert. The linear mixture below is
        # therefore an interpretable dynamic/conditional convolution rather
        # than an arbitrary expert MLP.
        self.experts = nn.ModuleList([
            nn.Conv2d(
                self.correction_channels,
                self.correction_channels,
                kernel_size=3,
                padding=1,
                bias=True,
            )
            for _ in range(self.expert_count)
        ])
        self.post_mix_act = nn.PReLU(self.correction_channels)

        # The last layer is zero initialized so the whole new correction branch
        # is an exact identity residual at step 0. Step 1 updates this head;
        # from subsequent steps gradients also reach router/experts.
        self.correction_flow_head = nn.Sequential(
            nn.Conv2d(self.correction_channels, 32, 3, padding=1),
            nn.PReLU(32),
            nn.Conv2d(32, 2, 3, padding=1),
        )
        last = self.correction_flow_head[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, decoder_feature: torch.Tensor):
        if decoder_feature.ndim != 4:
            raise ValueError("decoder_feature must be BCHW")
        if decoder_feature.shape[1] != self.decoder_channels:
            raise ValueError(
                f"decoder feature has {decoder_feature.shape[1]} channels; "
                f"expected {self.decoder_channels}"
            )
        batch, _, height, width = decoder_feature.shape
        correction_repr = self.correction_stem(decoder_feature)
        context = self.router_context(torch.cat((decoder_feature, correction_repr), dim=1))

        low_h = max(int(round(height / float(self.router_cell_size_px))), 1)
        low_w = max(int(round(width / float(self.router_cell_size_px))), 1)
        context_low = F.adaptive_avg_pool2d(context, (low_h, low_w))
        logits_low = self.router_logits(self.router_body(context_low))
        probs_low = logits_low.softmax(dim=1)
        probs = F.interpolate(
            probs_low, size=(height, width), mode="bilinear", align_corners=True
        )
        # Interpolation preserves non-negativity and sum-to-one up to floating
        # arithmetic; renormalize explicitly to keep the contract exact.
        probs = probs.clamp_min(0.0)
        probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-8)

        expert_outputs = torch.stack(
            [expert(correction_repr) for expert in self.experts], dim=1
        )  # [B,K,C,H,W]
        mixed = (probs[:, :, None] * expert_outputs).sum(dim=1)
        mixed = self.post_mix_act(mixed)
        correction_control = self.correction_flow_head(mixed)

        usage = probs_low.mean(dim=(0, 2, 3))
        entropy = -(
            probs_low * probs_low.clamp_min(1e-8).log()
        ).sum(dim=1).mean()
        audit = {
            "router_usage": usage.detach(),
            "router_entropy": entropy.detach(),
            "router_max_probability": probs_low.detach().amax(dim=1).mean(),
            "router_spatial_std": probs_low.detach().std(dim=(-2, -1), unbiased=False).mean(),
            "router_tv": _tv2d(probs_low.detach()),
            "correction_repr_rms": correction_repr.detach().square().mean().sqrt(),
            "mixed_repr_rms": mixed.detach().square().mean().sqrt(),
            "correction_control_rms": correction_control.detach().square().mean().sqrt(),
            "router_low_h": correction_control.new_tensor(float(low_h)),
            "router_low_w": correction_control.new_tensor(float(low_w)),
        }
        return correction_control, probs_low, audit


class SpatialAdaptivePreserveCorrectDiffeomorphicV1(nn.Module):
    """V2 backbone + preservation-biased base + latent adaptive correction.

    `backbone` is the existing CorrespondenceConditionedLDMMorph. Its internal
    LDMMorph reg_head remains untouched and becomes the base branch. A forward
    pre-hook captures the 32-channel decoder feature entering that reg_head.
    """

    NEW_STATE_PREFIXES = (
        "adaptive_correction.",
    )

    def __init__(
        self,
        backbone: nn.Module,
        integration_steps: int = 6,
        velocity_limit: float = 0.25,
        correction_channels: int = 64,
        expert_count: int = 4,
        router_hidden: int = 32,
        router_cell_size_px: int = 32,
        integrator_cls: Optional[Type[nn.Module]] = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.velocity_limit = float(velocity_limit)
        if self.velocity_limit <= 0:
            raise ValueError("velocity_limit must be positive")
        if integrator_cls is None:
            from TransModels.ReliabilityRoutedDiffeomorphic import ScalingAndSquaring
            integrator_cls = ScalingAndSquaring
        self.integrator = integrator_cls(int(integration_steps))
        self.adaptive_correction = SpatialAdaptiveCorrectionOperator(
            decoder_channels=32,
            correction_channels=correction_channels,
            expert_count=expert_count,
            router_hidden=router_hidden,
            router_cell_size_px=router_cell_size_px,
        )

        if not hasattr(self.backbone, "backbone"):
            raise TypeError("correspondence backbone must expose .backbone (LDMMorph)")
        ldmmorph = self.backbone.backbone
        if not hasattr(ldmmorph, "reg_head"):
            raise TypeError("LDMMorph backbone must expose reg_head")
        self._decoder_feature = None
        self._reg_head_hook = ldmmorph.reg_head.register_forward_pre_hook(
            self._capture_decoder_feature
        )

    def _capture_decoder_feature(self, module, inputs):
        del module
        if len(inputs) != 1:
            raise RuntimeError("reg_head pre-hook expected exactly one decoder tensor")
        feature = inputs[0]
        if feature.ndim != 4 or feature.shape[1] != 32:
            raise RuntimeError(
                f"unexpected decoder feature before reg_head: {tuple(feature.shape)}"
            )
        self._decoder_feature = feature

    @staticmethod
    def _extract_raw_velocity(raw):
        return raw[0] if isinstance(raw, (tuple, list)) else raw

    def _bounded_residual_velocity(
        self, base_velocity: torch.Tensor, correction_control: torch.Tensor
    ) -> torch.Tensor:
        """Map arbitrary correction control to a residual that preserves bounds.

        Let a=tanh(control) in [-1,1], L=velocity_limit. Define

            delta = a*L - |a|*v_base.

        For a=+1, v_final=L. For a=-1, v_final=-L. For a=0,
        delta=0. Hence v_final always remains in [-L,L] component-wise while
        preserving exact identity at zero correction.
        """
        if base_velocity.shape != correction_control.shape:
            raise ValueError("base/correction velocity shape mismatch")
        a = torch.tanh(correction_control)
        delta = a * self.velocity_limit - a.abs() * base_velocity
        final = base_velocity + delta
        # Floating point guard only; the analytical expression is already bounded.
        if torch.is_grad_enabled():
            # Avoid hard clipping in the differentiable path.
            pass
        else:
            if float(final.detach().abs().max()) > self.velocity_limit + 1e-5:
                raise RuntimeError("bounded residual velocity contract failed")
        return delta

    @property
    def finest_fusion(self):
        return self.backbone.finest_fusion

    def forward(
        self,
        moving,
        fixed,
        *scores,
        correspondence=None,
        moving_semantic=None,
        fixed_semantic=None,
    ) -> Dict[str, torch.Tensor]:
        self._decoder_feature = None
        raw = self.backbone(
            moving,
            fixed,
            *scores,
            correspondence=correspondence,
            moving_semantic=moving_semantic,
            fixed_semantic=fixed_semantic,
        )
        raw_base_velocity = self._extract_raw_velocity(raw)
        decoder_feature = self._decoder_feature
        self._decoder_feature = None
        if decoder_feature is None:
            raise RuntimeError("reg_head pre-hook did not capture decoder feature")

        base_velocity = self.velocity_limit * torch.tanh(
            raw_base_velocity / self.velocity_limit
        )
        base_displacement = self.integrator(base_velocity)

        correction_control, router_probs_low, routing_audit = self.adaptive_correction(
            decoder_feature
        )
        correction_velocity = self._bounded_residual_velocity(
            base_velocity, correction_control
        )
        final_velocity = base_velocity + correction_velocity
        displacement = self.integrator(final_velocity)

        routing_audit = {
            **routing_audit,
            "base_velocity_rms": base_velocity.detach().square().mean().sqrt(),
            "correction_velocity_rms": correction_velocity.detach().square().mean().sqrt(),
            "final_velocity_rms": final_velocity.detach().square().mean().sqrt(),
            "correction_to_base_rms_ratio": (
                correction_velocity.detach().square().mean().sqrt()
                / base_velocity.detach().square().mean().sqrt().clamp_min(1e-8)
            ),
            "velocity_near_limit_fraction": (
                final_velocity.detach().abs() >= .98 * self.velocity_limit
            ).float().mean(),
        }
        return {
            "velocity": final_velocity,
            "displacement": displacement,
            "base_velocity": base_velocity,
            "base_displacement": base_displacement,
            "correction_velocity": correction_velocity,
            "correction_control": correction_control,
            "router_probs_low": router_probs_low,
            "routing_audit": routing_audit,
        }


def parameter_count(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def new_parameter_count(module: SpatialAdaptivePreserveCorrectDiffeomorphicV1) -> int:
    return parameter_count(module.adaptive_correction)
