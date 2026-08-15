"""Frozen Scale2->Scale1->Scale0 diffusion correspondence for CC-LWCA V2."""
from __future__ import annotations

import hashlib
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


VERSION = "XCATCrossScaleDiffusionAnchorLWCAV2.0"
METHODS = (
    "original_lgca",
    "v2_fixed_query_r1",
    "v2_swin_context_r1",
    "v2_swin_context_r0",
    "v2_swin_context_r1_shuffle",
)
ANCHOR_SCALE = 2
REFINE_SCALE = 1
FINE_SCALE = 0
ANCHOR_RADIUS = 3
REFINE_RADIUS = 1
FINE_RADIUS = 1
TEMPERATURE = .07
SHUFFLE_MINIMUM_CENTER_DISTANCE = .5
SHUFFLE_MAX_NEAR_CENTER_FRACTION = .01


def pack_raw_ldm_taps(moving_taps, fixed_taps):
    """Preserve explicit Moving/Fixed taps while reproducing LDMMorph scores.

    This is deliberately the single source of truth for the score packing
    contract.  The finest semantic streams are returned before concatenation,
    so CC-LWCA never has to infer their identity by slicing score1.
    """
    if len(moving_taps) < 12 or len(fixed_taps) < 12:
        raise ValueError("LDM tap lists must contain at least 12 tensors")
    groups = ((0, 2), (3, 5), (6, 8), (9, 11))
    scores = tuple(
        torch.cat((moving_taps[a], moving_taps[b],
                   fixed_taps[a], fixed_taps[b]), dim=1)
        for a, b in groups
    )
    moving_semantic = torch.cat((moving_taps[0], moving_taps[2]), dim=1)
    fixed_semantic = torch.cat((fixed_taps[0], fixed_taps[2]), dim=1)
    expected_score1 = torch.cat(
        (moving_taps[0], moving_taps[2], fixed_taps[0], fixed_taps[2]), dim=1
    )
    if not torch.equal(scores[0], expected_score1):
        raise RuntimeError("explicit raw-tap packing failed exact score1 reconstruction")
    return scores, {
        "moving": moving_semantic,
        "fixed": fixed_semantic,
        "score1_exact_reconstruction": True,
    }


def stable_seed(*parts) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2 ** 31 - 1)


def offset_lattice(radius: int, device, dtype) -> torch.Tensor:
    values = torch.arange(-int(radius), int(radius) + 1, device=device, dtype=dtype)
    dy, dx = torch.meshgrid(values, values, indexing="ij")
    return torch.stack((dy.flatten(), dx.flatten()), dim=1)


def centered_local_cost(
    moving: torch.Tensor,
    fixed: torch.Tensor,
    center: torch.Tensor,
    radius: int,
    temperature: float = TEMPERATURE,
    candidate_chunk: int = 16,
) -> Dict[str, torch.Tensor]:
    """Evaluate Moving at x + center(x) + delta on the Fixed grid."""
    if moving.shape != fixed.shape:
        raise ValueError("moving/fixed descriptor shapes differ")
    if center.shape != (fixed.shape[0], 2, fixed.shape[2], fixed.shape[3]):
        raise ValueError("center must be B2HW on the descriptor grid")
    if radius < 0 or candidate_chunk < 1 or temperature <= 0:
        raise ValueError("invalid Cost configuration")
    batch, channels, height, width = fixed.shape
    lattice = offset_lattice(radius, fixed.device, fixed.dtype)
    yy = torch.linspace(-1, 1, height, device=fixed.device, dtype=fixed.dtype)
    xx = torch.linspace(-1, 1, width, device=fixed.device, dtype=fixed.dtype)
    grid_y, grid_x = torch.meshgrid(yy, xx, indexing="ij")
    base = torch.stack((grid_x, grid_y), dim=-1)[None, None]
    center_x = center[:, 1:2] * (2.0 / max(width - 1, 1))
    center_y = center[:, 0:1] * (2.0 / max(height - 1, 1))
    logits, validities = [], []
    for start in range(0, lattice.shape[0], int(candidate_chunk)):
        current = lattice[start:start + int(candidate_chunk)]
        count = current.shape[0]
        grid = base.expand(batch, count, height, width, 2).clone()
        grid[..., 0] += center_x + current[:, 1].view(1, count, 1, 1) * (
            2.0 / max(width - 1, 1)
        )
        grid[..., 1] += center_y + current[:, 0].view(1, count, 1, 1) * (
            2.0 / max(height - 1, 1)
        )
        valid = (
            (grid[..., 0] >= -1) & (grid[..., 0] <= 1)
            & (grid[..., 1] >= -1) & (grid[..., 1] <= 1)
        )
        sampled = F.grid_sample(
            moving[:, None].expand(batch, count, channels, height, width).reshape(
                batch * count, channels, height, width
            ),
            grid.reshape(batch * count, height, width, 2),
            mode="bilinear", padding_mode="zeros", align_corners=True,
        ).reshape(batch, count, channels, height, width)
        logits.append((sampled * fixed[:, None]).sum(2) / float(temperature))
        validities.append(valid)
    logits = torch.cat(logits, dim=1)
    valid = torch.cat(validities, dim=1)
    probability = logits.masked_fill(~valid, -1e4).softmax(1) * valid.to(logits.dtype)
    probability = probability / probability.sum(1, keepdim=True).clamp_min(1e-8)
    residual = torch.einsum("bkhw,kd->bdhw", probability, lattice)
    if probability.shape[1] == 1:
        peak = probability[:, 0]
        margin = peak.clone()
    else:
        top = probability.topk(2, dim=1).values
        peak, margin = top[:, 0], top[:, 0] - top[:, 1]
    return {
        "offset": center + residual,
        "residual": residual,
        "probability": probability,
        "entropy": -(probability * probability.clamp_min(1e-8).log()).sum(1),
        "margin": margin,
        "peak": peak,
        "lattice": lattice,
        "valid": valid,
    }


def resize_feature_offset(offset: torch.Tensor, size) -> torch.Tensor:
    """Resize dy/dx and preserve displacement in destination-grid pixels."""
    source_h, source_w = offset.shape[-2:]
    target_h, target_w = map(int, size)
    resized = F.interpolate(offset, size=(target_h, target_w), mode="bilinear",
                            align_corners=True).clone()
    resized[:, 0] *= max(target_h - 1, 1) / max(source_h - 1, 1)
    resized[:, 1] *= max(target_w - 1, 1) / max(source_w - 1, 1)
    return resized


def absolute_centers(center: torch.Tensor) -> torch.Tensor:
    batch, _, height, width = center.shape
    yy, xx = torch.meshgrid(
        torch.arange(height, device=center.device, dtype=center.dtype),
        torch.arange(width, device=center.device, dtype=center.dtype), indexing="ij",
    )
    base = torch.stack((yy, xx), dim=0)[None].expand(batch, -1, -1, -1)
    return base + center


def candidate_validity(center: torch.Tensor, lattice: torch.Tensor) -> torch.Tensor:
    absolute = absolute_centers(center)
    height, width = center.shape[-2:]
    y = absolute[:, 0:1] + lattice[:, 0].view(1, -1, 1, 1)
    x = absolute[:, 1:2] + lattice[:, 1].view(1, -1, 1, 1)
    return (y >= 0) & (y <= height - 1) & (x >= 0) & (x <= width - 1)


def validity_statistics(center: torch.Tensor, lattice: torch.Tensor) -> Dict[str, torch.Tensor]:
    valid = candidate_validity(center, lattice)
    counts = valid.float().sum(1)
    return {
        "valid_fraction": valid.float().mean(),
        "valid_candidates_per_pixel": counts.mean(),
        "no_valid_pixel_fraction": (counts == 0).float().mean(),
        "valid_count": counts,
    }


@torch.no_grad()
def exact_validity_absolute_center_shuffle(
    center: torch.Tensor,
    lattice: torch.Tensor,
    seed: int,
    minimum_center_distance: float = SHUFFLE_MINIMUM_CENTER_DISTANCE,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Permute absolute centers within exact valid-candidate-count bins.

    Candidate validity depends on the absolute sampled center, not on the
    displacement vector itself.  Grouping by the exact count and permuting
    absolute centers therefore preserves each pixel's number of valid
    candidates exactly, while destroying its anatomical correspondence.
    """
    if center.shape[0] != 1:
        raise ValueError("exact shuffle currently requires batch size one")
    correct = validity_statistics(center, lattice)
    counts = correct["valid_count"].reshape(-1).to(torch.long)
    absolute = absolute_centers(center).permute(0, 2, 3, 1).reshape(-1, 2)
    shuffled = absolute.clone()
    eligible = torch.zeros(counts.numel(), device=center.device, dtype=torch.bool)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    for count in range(int(lattice.shape[0]) + 1):
        indices = torch.nonzero(counts == count, as_tuple=False).flatten()
        number = int(indices.numel())
        if number < 2:
            continue
        eligible[indices] = True
        best_source, best_destination, best_near, best_mean = None, None, None, None
        attempts = min(max(number - 1, 1), 128)
        for _ in range(attempts):
            order = torch.randperm(number, generator=generator).to(indices.device)
            destination = indices[order]
            shift = int(torch.randint(1, number, (1,), generator=generator).item())
            source = indices[order.roll(shifts=shift)]
            distances = (absolute[source] - absolute[destination]).square().sum(1).sqrt()
            near = int((distances < float(minimum_center_distance)).sum().item())
            mean_distance = float(distances.mean().item())
            if (best_near is None or near < best_near
                    or (near == best_near and mean_distance > best_mean)):
                best_source = source
                best_destination = destination
                best_near, best_mean = near, mean_distance
            if near == 0:
                break
        shuffled[best_destination] = absolute[best_source]
    height, width = center.shape[-2:]
    shuffled_absolute = shuffled.view(1, height, width, 2).permute(0, 3, 1, 2)
    yy, xx = torch.meshgrid(
        torch.arange(height, device=center.device, dtype=center.dtype),
        torch.arange(width, device=center.device, dtype=center.dtype), indexing="ij",
    )
    base = torch.stack((yy, xx), dim=0)[None]
    shuffled_center = shuffled_absolute - base
    applied = validity_statistics(shuffled_center, lattice)
    distance = (shuffled - absolute).square().sum(1).sqrt()
    count_match = applied["valid_count"] == correct["valid_count"]
    if not bool(count_match.all()):
        raise RuntimeError("absolute-center shuffle violated exact validity matching")
    eligible_distance = distance[eligible]
    near_fraction = (
        (eligible_distance < float(minimum_center_distance)).float().mean()
        if bool(eligible.any()) else distance.new_zeros(())
    )
    if float(near_fraction) > SHUFFLE_MAX_NEAR_CENTER_FRACTION:
        raise RuntimeError(
            "validity-matched shuffle could not move enough centers away: "
            f"near_fraction={float(near_fraction):.6f}"
        )
    audit = {
        "correct_valid_fraction": correct["valid_fraction"],
        "applied_valid_fraction": applied["valid_fraction"],
        "correct_valid_candidates_per_pixel": correct["valid_candidates_per_pixel"],
        "applied_valid_candidates_per_pixel": applied["valid_candidates_per_pixel"],
        "correct_no_valid_pixel_fraction": correct["no_valid_pixel_fraction"],
        "applied_no_valid_pixel_fraction": applied["no_valid_pixel_fraction"],
        "validity_match_abs_error": (
            applied["valid_candidates_per_pixel"]
            - correct["valid_candidates_per_pixel"]
        ).abs(),
        "valid_count_exact_match_fraction": count_match.float().mean(),
        "shuffle_changed_fraction": (distance > 1e-6).float().mean(),
        "shuffle_near_center_fraction": near_fraction,
        "shuffle_center_distance_mean": distance.mean(),
        "shuffle_singleton_fraction": (~eligible).float().mean(),
        "shuffle_minimum_center_distance": distance.new_tensor(float(minimum_center_distance)),
    }
    return shuffled_center, audit


@torch.no_grad()
def build_correspondence(
    adapted_descriptors,
    method: str,
    shuffle_seed: int,
    candidate_chunk: int = 16,
) -> Tuple[Optional[Dict[str, torch.Tensor]], Dict[str, torch.Tensor]]:
    if method == "original_lgca":
        return None, {}
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    # Stage A: broad native search on Scale2. Radius 3 is the descriptor's
    # frozen native radius at this scale, not a newly tuned hyperparameter.
    anchor_moving = adapted_descriptors[ANCHOR_SCALE]["moving_fused"]
    anchor_fixed = adapted_descriptors[ANCHOR_SCALE]["fixed_fused"]
    anchor_zero = anchor_fixed.new_zeros(
        (anchor_fixed.shape[0], 2, *anchor_fixed.shape[-2:])
    )
    anchor = centered_local_cost(
        anchor_moving, anchor_fixed, anchor_zero, ANCHOR_RADIUS,
        candidate_chunk=candidate_chunk,
    )

    # Stage B: transport the Scale2 displacement with an explicit dy/dx unit
    # conversion, then refine only a 3x3 residual neighborhood on Scale1.
    refine_moving = adapted_descriptors[REFINE_SCALE]["moving_fused"]
    refine_fixed = adapted_descriptors[REFINE_SCALE]["fixed_fused"]
    refine_center = resize_feature_offset(anchor["offset"], refine_fixed.shape[-2:])
    refine = centered_local_cost(
        refine_moving, refine_fixed, refine_center, REFINE_RADIUS,
        candidate_chunk=candidate_chunk,
    )

    # Stage C: transport the refined Scale1 anchor to Scale0 and retain the
    # V1/V1.1 r=1 candidate geometry inside finest-scale CC-LWCA.
    fine_moving = adapted_descriptors[FINE_SCALE]["moving_fused"]
    fine_fixed = adapted_descriptors[FINE_SCALE]["fixed_fused"]
    correct_center = resize_feature_offset(refine["offset"], fine_fixed.shape[-2:])
    fine_lattice = offset_lattice(FINE_RADIUS, correct_center.device, correct_center.dtype)
    center = correct_center
    if method == "v2_swin_context_r1_shuffle":
        center, validity_audit = exact_validity_absolute_center_shuffle(
            correct_center, fine_lattice, shuffle_seed
        )
    else:
        correct_stats = validity_statistics(correct_center, fine_lattice)
        applied_stats = validity_statistics(center, fine_lattice)
        validity_audit = {
            "correct_valid_fraction": correct_stats["valid_fraction"],
            "applied_valid_fraction": applied_stats["valid_fraction"],
            "correct_valid_candidates_per_pixel": correct_stats["valid_candidates_per_pixel"],
            "applied_valid_candidates_per_pixel": applied_stats["valid_candidates_per_pixel"],
            "correct_no_valid_pixel_fraction": correct_stats["no_valid_pixel_fraction"],
            "applied_no_valid_pixel_fraction": applied_stats["no_valid_pixel_fraction"],
            "validity_match_abs_error": (
                applied_stats["valid_candidates_per_pixel"]
                - correct_stats["valid_candidates_per_pixel"]
            ).abs(),
            "valid_count_exact_match_fraction": (
                applied_stats["valid_count"] == correct_stats["valid_count"]
            ).float().mean(),
            "shuffle_changed_fraction": center.new_zeros(()),
            "shuffle_near_center_fraction": center.new_zeros(()),
            "shuffle_center_distance_mean": center.new_zeros(()),
            "shuffle_singleton_fraction": center.new_zeros(()),
            "shuffle_minimum_center_distance": center.new_zeros(()),
        }
    fine_radius = 0 if method == "v2_swin_context_r0" else FINE_RADIUS
    fine = centered_local_cost(
        fine_moving, fine_fixed, center, fine_radius,
        candidate_chunk=candidate_chunk,
    )
    audit = {
        "center_magnitude": center.square().sum(1).sqrt().mean(),
        "residual_magnitude": fine["residual"].square().sum(1).sqrt().mean(),
        "final_magnitude": fine["offset"].square().sum(1).sqrt().mean(),
        "anchor_scale": center.new_tensor(float(ANCHOR_SCALE)),
        "anchor_radius": center.new_tensor(float(ANCHOR_RADIUS)),
        "refine_scale": center.new_tensor(float(REFINE_SCALE)),
        "refine_radius": center.new_tensor(float(REFINE_RADIUS)),
        "fine_scale": center.new_tensor(float(FINE_SCALE)),
        "fine_radius": center.new_tensor(float(fine_radius)),
        "anchor_entropy": anchor["entropy"].mean(),
        "refine_entropy": refine["entropy"].mean(),
        "fine_entropy": fine["entropy"].mean(),
        "anchor_magnitude_scale2_px": anchor["offset"].square().sum(1).sqrt().mean(),
        "refine_center_magnitude_scale1_px": refine_center.square().sum(1).sqrt().mean(),
        "refine_residual_magnitude_scale1_px": refine["residual"].square().sum(1).sqrt().mean(),
        "refine_final_magnitude_scale1_px": refine["offset"].square().sum(1).sqrt().mean(),
        **validity_audit,
    }
    payload = {
        "center": center.detach(),
        "probability": fine["probability"].detach(),
        "lattice": fine["lattice"].detach(),
        "expected_offset": fine["offset"].detach(),
        "candidate_valid": fine["valid"].detach(),
        "moving_descriptor": fine_moving.detach(),
        "fixed_descriptor": fine_fixed.detach(),
    }
    return payload, audit
