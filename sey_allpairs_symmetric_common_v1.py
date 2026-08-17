"""Shared utilities for symmetric all-pairs SEY registration.

Vector fields use the project convention: channel 0 is normalized vertical
displacement and channel 1 is normalized horizontal displacement.  A field
named ``source_to_target`` samples the source image on the target grid.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from TransModels.ReliabilityRoutedDiffeomorphic import (
    compose_displacements,
)


GATE_COUNT = 4
UNORDERED_PAIRS = (
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 3),
    (2, 3),
)


def resolve_diffeomorphic_config(
    payload: Dict,
    checkpoint_path: str,
) -> Dict:
    """Recover wrapper architecture, including from an older stage checkpoint.

    Early all-pairs checkpoints stored ``parent_ckpt`` but did not duplicate
    ``integration_steps`` and ``velocity_limit`` in their own ``args``.  This
    function makes those existing files loadable without retraining.
    """
    args = dict(payload.get("args") or {})
    for key in ("integration_steps", "velocity_limit"):
        if key in payload and key not in args:
            args[key] = payload[key]
    missing = [
        key for key in ("integration_steps", "velocity_limit")
        if key not in args
    ]
    if not missing:
        return args

    parent_value = args.get("parent_ckpt")
    if not parent_value:
        raise ValueError(
            f"{checkpoint_path}: missing {missing} and no parent_ckpt "
            "is recorded"
        )
    parent_path = Path(parent_value)
    if not parent_path.exists():
        local_candidate = Path(checkpoint_path).parent / parent_path
        if local_candidate.exists():
            parent_path = local_candidate
    if not parent_path.exists():
        raise FileNotFoundError(
            f"{checkpoint_path}: cannot recover {missing}; recorded parent "
            f"checkpoint does not exist: {parent_value}"
        )
    parent_payload = torch.load(str(parent_path), map_location="cpu")
    parent_args = dict(parent_payload.get("args") or {})
    for key in missing:
        if key in parent_args:
            args[key] = parent_args[key]
        elif key in parent_payload:
            args[key] = parent_payload[key]
    still_missing = [
        key for key in ("integration_steps", "velocity_limit")
        if key not in args
    ]
    if still_missing:
        raise ValueError(
            f"{checkpoint_path}: parent {parent_path} also lacks "
            f"{still_missing}"
        )
    return args


def stack_gates(
    fixed: torch.Tensor,
    moving_sequence: torch.Tensor,
) -> torch.Tensor:
    """Return ``[B,4,1,H,W]`` ordered as gate0, gate1, gate2, gate3."""
    if fixed.ndim != 4 or moving_sequence.ndim != 5:
        raise ValueError(
            f"expected [B,1,H,W] and [B,3,1,H,W], got "
            f"{fixed.shape} and {moving_sequence.shape}"
        )
    if moving_sequence.shape[1] != GATE_COUNT - 1:
        raise ValueError(
            f"expected three moving gates, got {moving_sequence.shape[1]}"
        )
    if fixed.shape[0] != moving_sequence.shape[0]:
        raise ValueError("fixed and moving batch sizes differ")
    if fixed.shape[-2:] != moving_sequence.shape[-2:]:
        raise ValueError("fixed and moving spatial sizes differ")
    return torch.cat((fixed[:, None], moving_sequence), dim=1)


def canonical_control_edges(schedule_index: int) -> List[Tuple[int, int]]:
    """Four Gate->Gate0 edges with balanced deterministic repetition."""
    start = int(schedule_index) % 3
    sources = [1 + ((start + offset) % 3) for offset in range(4)]
    return [(source, 0) for source in sources]


def allpairs_edges(
    schedule_index: int,
) -> Tuple[List[Tuple[int, int]], Tuple[int, int, int]]:
    """Return four edges and the triangle ``source -> mediator -> target``.

    The first two edges are an independently inferred forward/reverse pair.
    The final two form an alternative two-edge path for the forward edge.
    Pair orientation and mediator rotate deterministically.
    """
    schedule_index = int(schedule_index)
    first, second = UNORDERED_PAIRS[schedule_index % len(UNORDERED_PAIRS)]
    if (schedule_index // len(UNORDERED_PAIRS)) % 2:
        source, target = second, first
    else:
        source, target = first, second
    remaining = [
        gate for gate in range(GATE_COUNT)
        if gate not in (source, target)
    ]
    mediator = remaining[
        (schedule_index // (2 * len(UNORDERED_PAIRS))) % len(remaining)
    ]
    edges = [
        (source, target),
        (target, source),
        (source, mediator),
        (mediator, target),
    ]
    return edges, (source, mediator, target)


def unique_edges(edges: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    output = []
    for edge in edges:
        edge = (int(edge[0]), int(edge[1]))
        if edge[0] == edge[1]:
            raise ValueError(f"identity edge is not trainable: {edge}")
        if edge not in output:
            output.append(edge)
    return output


def normalized_to_pixel(field: torch.Tensor) -> torch.Tensor:
    output = field.clone()
    output[:, 0] *= max(field.shape[-2] - 1, 1) / 2.0
    output[:, 1] *= max(field.shape[-1] - 1, 1) / 2.0
    return output


def _resize_mask(mask: torch.Tensor, field: torch.Tensor) -> torch.Tensor:
    if mask.ndim == 3:
        mask = mask[:, None]
    if mask.shape[-2:] != field.shape[-2:]:
        mask = F.interpolate(
            mask.float(), size=field.shape[-2:], mode="nearest"
        )
    return mask.to(dtype=field.dtype, device=field.device)


def _sampling_grid(displacement: torch.Tensor) -> torch.Tensor:
    """Return the normalized sampling grid used by the project warper."""
    batch, channels, height, width = displacement.shape
    if channels != 2:
        raise ValueError(
            f"displacement must have two channels, got {channels}"
        )
    y = torch.linspace(
        -1.0, 1.0, height,
        device=displacement.device, dtype=displacement.dtype,
    )
    x = torch.linspace(
        -1.0, 1.0, width,
        device=displacement.device, dtype=displacement.dtype,
    )
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    identity = torch.stack((xx, yy), dim=-1)
    identity = identity[None].expand(batch, -1, -1, -1)
    offset = displacement[:, [1, 0]].permute(0, 2, 3, 1)
    return identity + offset


def warp_mask(
    source_mask: torch.Tensor,
    displacement: torch.Tensor,
) -> torch.Tensor:
    """Sample a scalar source-domain mask on the displacement target grid."""
    source_mask = _resize_mask(source_mask, displacement)
    return F.grid_sample(
        source_mask,
        _sampling_grid(displacement),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )


def displacement_in_bounds(displacement: torch.Tensor) -> torch.Tensor:
    """Hard validity mask for samples that remain inside the source image."""
    grid = _sampling_grid(displacement)
    valid = (
        (grid[..., 0] >= -1.0)
        & (grid[..., 0] <= 1.0)
        & (grid[..., 1] >= -1.0)
        & (grid[..., 1] <= 1.0)
    )
    return valid[:, None].to(dtype=displacement.dtype)


def inverse_validity_masks(
    forward: torch.Tensor,
    reverse: torch.Tensor,
    source_mask: torch.Tensor,
    target_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build bidirectional foreground-overlap masks for inverse closure.

    ``forward`` samples the source image on the target grid.  Its closure is
    therefore valid only where a target-foreground pixel maps in bounds into
    source foreground.  The reverse mask is defined symmetrically.
    """
    source_mask = _resize_mask(source_mask, forward)
    target_mask = _resize_mask(target_mask, reverse)
    target_valid = (
        target_mask
        * warp_mask(source_mask, forward)
        * displacement_in_bounds(forward)
    )
    source_valid = (
        source_mask
        * warp_mask(target_mask, reverse)
        * displacement_in_bounds(reverse)
    )
    # Validity determines where the geometric residual is observable; it is
    # not itself an optimization target.
    return source_valid.detach(), target_valid.detach()


def robust_field_loss(
    field: torch.Tensor,
    mask: torch.Tensor,
    epsilon_px: float = 0.05,
) -> torch.Tensor:
    """Masked Charbonnier magnitude in pixels, zero at zero displacement."""
    if epsilon_px <= 0:
        raise ValueError("epsilon_px must be positive")
    pixels = normalized_to_pixel(field)
    mask = _resize_mask(mask, field)
    magnitude = torch.sqrt(
        pixels.square().sum(dim=1, keepdim=True) + epsilon_px ** 2
    ) - epsilon_px
    return (magnitude * mask).sum() / mask.sum().clamp_min(1.0)


def inverse_consistency(
    forward: torch.Tensor,
    reverse: torch.Tensor,
    source_mask: torch.Tensor,
    target_mask: torch.Tensor,
    epsilon_px: float = 0.05,
    overlap_aware: bool = True,
    return_validity: bool = False,
):
    """Penalize forward/reverse closure on observable common support.

    The legacy one-sided foreground masks can be requested for checkpoint
    reproduction with ``overlap_aware=False``.  New training should keep the
    default because border padding otherwise turns invalid samples into an
    inverse-consistency signal.
    """
    target_closure = compose_displacements(reverse, forward)
    source_closure = compose_displacements(forward, reverse)
    if overlap_aware:
        source_valid, target_valid = inverse_validity_masks(
            forward,
            reverse,
            source_mask,
            target_mask,
        )
    else:
        source_valid = _resize_mask(source_mask, source_closure)
        target_valid = _resize_mask(target_mask, target_closure)
    loss = 0.5 * (
        robust_field_loss(target_closure, target_valid, epsilon_px)
        + robust_field_loss(source_closure, source_valid, epsilon_px)
    )
    if return_validity:
        return (
            loss,
            source_closure,
            target_closure,
            source_valid,
            target_valid,
        )
    return loss, source_closure, target_closure


def triangle_consistency(
    direct: torch.Tensor,
    source_to_mediator: torch.Tensor,
    mediator_to_target: torch.Tensor,
    target_mask: torch.Tensor,
    epsilon_px: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Match a direct edge to an independently inferred two-edge path."""
    composed = compose_displacements(
        source_to_mediator, mediator_to_target
    )
    difference = direct - composed
    return robust_field_loss(
        difference, target_mask, epsilon_px
    ), composed


def field_rms_px(
    first: torch.Tensor,
    second: Optional[torch.Tensor] = None,
    mask: Optional[torch.Tensor] = None,
) -> float:
    difference = first if second is None else first - second
    pixels = normalized_to_pixel(difference)
    magnitude2 = pixels.square().sum(dim=1, keepdim=True)
    if mask is None:
        return float(magnitude2.mean().sqrt().item())
    mask = _resize_mask(mask, difference)
    return float(
        ((magnitude2 * mask).sum() / mask.sum().clamp_min(1.0))
        .sqrt()
        .item()
    )


def pair_scores_from_taps(
    taps: Sequence[Sequence[torch.Tensor]],
    source_gate: int,
    target_gate: int,
) -> List[torch.Tensor]:
    moving = taps[int(source_gate)]
    fixed = taps[int(target_gate)]
    return [
        torch.cat((moving[0], moving[2], fixed[0], fixed[2]), dim=1),
        torch.cat((moving[3], moving[5], fixed[3], fixed[5]), dim=1),
        torch.cat((moving[6], moving[8], fixed[6], fixed[8]), dim=1),
        torch.cat((moving[9], moving[11], fixed[9], fixed[11]), dim=1),
    ]


def cache_gate_taps(
    ldm,
    gates: torch.Tensor,
    timestep: int,
    shared_noise: Optional[torch.Tensor] = None,
    noise_seeds: Optional[Sequence[int]] = None,
) -> Tuple[List[torch.Tensor], List[Sequence[torch.Tensor]]]:
    """Encode every gate once and extract all frozen LDM taps."""
    if gates.ndim != 5 or gates.shape[1] != GATE_COUNT:
        raise ValueError(f"expected [B,4,C,H,W], got {gates.shape}")
    batch = gates.shape[0]
    time = torch.full(
        (batch,), int(timestep), dtype=torch.long, device=gates.device
    )
    latents = []
    with torch.no_grad():
        for gate in range(GATE_COUNT):
            latent = ldm.get_first_stage_encoding(
                ldm.encode_first_stage(gates[:, gate])
            ).detach()
            latents.append(latent)
        if shared_noise is None:
            if noise_seeds is None or len(noise_seeds) != batch:
                raise ValueError(
                    "provide shared_noise or one deterministic seed per batch"
                )
            noise_items = []
            for batch_index, seed in enumerate(noise_seeds):
                generator = torch.Generator(device=gates.device)
                generator.manual_seed(int(seed))
                noise_items.append(torch.randn(
                    latents[0][batch_index : batch_index + 1].shape,
                    generator=generator,
                    device=gates.device,
                    dtype=latents[0].dtype,
                ))
            shared_noise = torch.cat(noise_items, dim=0)
        if latents[0].shape != shared_noise.shape:
            raise ValueError(
                f"shared noise {shared_noise.shape} does not match "
                f"gate latent {latents[0].shape}"
            )
        taps = []
        for latent in latents:
            noisy = ldm.q_sample(latent, time, noise=shared_noise)
            output = ldm.apply_model(
                noisy, time, cond=None, return_ids=True
            )
            taps.append(output[1][0])
    return latents, taps


def edge_category(source_gate: int, target_gate: int) -> str:
    if source_gate > 0 and target_gate == 0:
        return "canonical_to_gate0"
    if source_gate > 0 and target_gate > 0:
        return "nonzero_gate_pair"
    if source_gate == 0 and target_gate > 0:
        return "reverse_from_gate0"
    raise ValueError(f"invalid directed edge {source_gate}->{target_gate}")


def mean_dict(rows: Sequence[Dict[str, float]], key: str) -> float:
    if not rows:
        return float("nan")
    return float(sum(float(row[key]) for row in rows) / len(rows))
