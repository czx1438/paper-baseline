"""CPU contracts for correspondence-conditioned finest fusion."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from TransModels.XCATCorrespondenceConditionedLWCAV1 import (
    CorrespondenceConditionedFinestFusion,
    SemanticCandidateAttention,
    sample_at_offset,
)
from xcat_cc_lwca_common_v1 import (
    METHODS,
    build_correspondence,
    centered_local_cost,
    exact_validity_absolute_center_shuffle,
    offset_lattice,
    pack_raw_ldm_taps,
    resize_feature_offset,
    stable_seed,
    validity_statistics,
)


class CountingLWCA(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x, y):
        self.calls += 1
        return x + y


def payload(center, probability, lattice):
    return {"center": center, "probability": probability, "lattice": lattice}


def main():
    assert "unified_r1" not in METHODS
    assert "v2_swin_context_r1" in METHODS
    torch.manual_seed(7)
    fixed = F.normalize(torch.randn(1, 12, 25, 27), dim=1)
    moving = torch.roll(fixed, shifts=(2, -1), dims=(-2, -1))
    zero = torch.zeros(1, 2, 25, 27)
    recovered = centered_local_cost(moving, fixed, zero, 4, temperature=.01,
                                    candidate_chunk=7)
    interior = (..., slice(5, -5), slice(5, -5))
    mean = recovered["offset"][interior].mean(dim=(-2, -1))
    assert torch.allclose(mean, torch.tensor([[2.0, -1.0]]), atol=.05), mean

    sampled, valid = sample_at_offset(moving, recovered["offset"])
    assert float((sampled - fixed).abs()[..., 5:-5, 5:-5].mean()) < .02
    assert float(valid.float().mean()) > .8

    coarse = torch.ones(1, 2, 7, 9)
    resized = resize_feature_offset(coarse, (13, 17))
    assert torch.allclose(resized[:, 0].mean(), torch.tensor(2.0), atol=1e-6)
    assert torch.allclose(resized[:, 1].mean(), torch.tensor(2.0), atol=1e-6)

    # End-to-end V2 hierarchy: Scale2 shift (1,-1) must become Scale1
    # (2,-2), then Scale0 (4,-4), while both refinement radii remain one.
    hierarchy = {}
    for scale, size, shift in ((2, 9, (1, -1)), (1, 17, (2, -2)),
                               (0, 33, (4, -4))):
        fixed_scale = F.normalize(torch.randn(1, 16, size, size), dim=1)
        moving_scale = torch.roll(fixed_scale, shifts=shift, dims=(-2, -1))
        hierarchy[scale] = {
            "moving_fused": moving_scale,
            "fixed_fused": fixed_scale,
        }
    hierarchy_payload, hierarchy_audit = build_correspondence(
        hierarchy, "v2_swin_context_r1", stable_seed("v2", 7),
        candidate_chunk=7,
    )
    hierarchy_interior = hierarchy_payload["expected_offset"][..., 7:-7, 7:-7]
    hierarchy_mean = hierarchy_interior.mean(dim=(-2, -1))
    assert torch.allclose(hierarchy_mean, torch.tensor([[4.0, -4.0]]), atol=.12), hierarchy_mean
    assert float(hierarchy_audit["anchor_scale"]) == 2.0
    assert float(hierarchy_audit["anchor_radius"]) == 3.0
    assert float(hierarchy_audit["refine_scale"]) == 1.0
    assert float(hierarchy_audit["refine_radius"]) == 1.0
    assert float(hierarchy_audit["fine_scale"]) == 0.0
    assert float(hierarchy_audit["fine_radius"]) == 1.0

    lattice = offset_lattice(1, zero.device, zero.dtype)
    edge_center = recovered["offset"].detach()
    shuffled, shuffle_audit = exact_validity_absolute_center_shuffle(
        edge_center, lattice, stable_seed("shuffle", 7)
    )
    correct_count = validity_statistics(edge_center, lattice)["valid_count"]
    shuffled_count = validity_statistics(shuffled, lattice)["valid_count"]
    assert torch.equal(correct_count, shuffled_count)
    assert float(shuffle_audit["validity_match_abs_error"]) == 0.0
    assert float(shuffle_audit["valid_count_exact_match_fraction"]) == 1.0
    assert float(shuffle_audit["shuffle_changed_fraction"]) > .95
    assert float(shuffle_audit["shuffle_near_center_fraction"]) <= .01

    # Explicitly preserve raw taps; do not infer identities by slicing score1.
    moving_taps = [torch.randn(1, 2, 9, 11) for _ in range(12)]
    fixed_taps = [torch.randn(1, 2, 9, 11) for _ in range(12)]
    packed_scores, raw_semantics = pack_raw_ldm_taps(moving_taps, fixed_taps)
    expected_score1 = torch.cat(
        (moving_taps[0], moving_taps[2], fixed_taps[0], fixed_taps[2]), 1
    )
    assert torch.equal(packed_scores[0], expected_score1)
    assert torch.equal(raw_semantics["moving"], torch.cat((moving_taps[0], moving_taps[2]), 1))
    assert torch.equal(raw_semantics["fixed"], torch.cat((fixed_taps[0], fixed_taps[2]), 1))

    # The original mode must execute old LWCA twice.
    old = CountingLWCA()
    fusion = CorrespondenceConditionedFinestFusion(
        old, pair_score_channels=16, pair_channels=8, fusion_channels=8, heads=2
    )
    x, y = torch.randn(1, 8, 9, 11), torch.randn(1, 8, 9, 11)
    moving_semantic = torch.randn(1, 8, 9, 11)
    fixed_semantic = torch.randn(1, 8, 9, 11)
    fusion.set_pair_context("original_lgca", None)
    original_first, original_second = fusion(x, y), fusion(y, x)
    fusion.clear_pair_context()
    assert old.calls == 2
    assert torch.equal(original_first, x + y) and torch.equal(original_second, y + x)

    # Unified R1 must never call old LWCA and must return two 64-like skips.
    old.calls = 0
    r1_payload = payload(
        torch.zeros(1, 2, 9, 11),
        torch.full((1, 9, 9, 11), 1 / 9),
        offset_lattice(1, x.device, x.dtype),
    )
    fusion.set_pair_context(
        "v2_swin_context_r1", r1_payload, moving_semantic, fixed_semantic
    )
    global_skip, latent_skip = fusion(x, y), fusion(y, x)
    unified_audit = fusion.audit
    fusion.clear_pair_context()
    assert old.calls == 0
    assert float(unified_audit["old_lwca_called"]) == 0.0
    assert global_skip.shape == latent_skip.shape == x.shape
    assert float(unified_audit["candidate_count"]) == 9
    assert unified_audit["candidate_count"].is_floating_point()
    assert .5 < float(unified_audit["valid_fraction"]) <= 1.0
    assert float(unified_audit["valid_candidates_per_pixel"]) > 4.0
    assert 0.0 <= float(unified_audit["no_valid_pixel_fraction"]) < .2
    assert torch.isfinite(unified_audit["semantic_logit_std"])
    assert torch.isfinite(unified_audit["geometry_logit_std"])
    assert torch.isfinite(unified_audit["geometry_to_semantic_std_ratio"])
    assert float(unified_audit["context_query_norm"]) == 0.0
    fusion.set_pair_context(
        "v2_fixed_query_r1", r1_payload, moving_semantic, fixed_semantic
    )
    fixed_global, fixed_latent = fusion(x, y), fusion(y, x)
    fusion.clear_pair_context()
    assert torch.equal(global_skip, fixed_global)
    assert torch.equal(latent_skip, fixed_latent)
    loss = global_skip.square().mean() + latent_skip.square().mean()
    loss.backward()
    for parameter in (
        fusion.semantic_attention.query.weight,
        fusion.semantic_attention.context_query.weight,
        fusion.semantic_attention.key.weight,
        fusion.semantic_attention.value.weight,
        fusion.global_fuse[0].weight,
        fusion.latent_fuse[0].weight,
    ):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert float(parameter.grad.abs().sum()) > 0

    # Pair-LDM input y is not a bypass in unified mode. Changing it cannot
    # alter either finest skip when explicit semantics/context are fixed.
    fusion.eval()
    fusion.set_pair_context(
        "v2_swin_context_r1", r1_payload, moving_semantic, fixed_semantic
    )
    skip_a1, skip_a2 = fusion(x, y), fusion(y, x)
    fusion.clear_pair_context()
    fusion.set_pair_context(
        "v2_swin_context_r1", r1_payload, moving_semantic, fixed_semantic
    )
    skip_b1, skip_b2 = fusion(x, y * 100), fusion(y * 100, x)
    fusion.clear_pair_context()
    assert torch.equal(skip_a1, skip_b1) and torch.equal(skip_a2, skip_b2)

    # Geometry is defined on one exact finest grid; no silent interpolation.
    bad_fixed_semantic = torch.randn(1, 8, 8, 11)
    fusion.set_pair_context(
        "v2_swin_context_r1", r1_payload, moving_semantic[..., :8, :], bad_fixed_semantic
    )
    try:
        fusion(x, y)
        raise AssertionError("mismatched semantic/Swin grids were not rejected")
    except ValueError as error:
        assert "same spatial grid" in str(error)
    finally:
        fusion.clear_pair_context(verify_calls=False)

    # R0 has one candidate and therefore exactly zero attention entropy.
    r0_payload = payload(
        torch.zeros(1, 2, 9, 11), torch.ones(1, 1, 9, 11),
        torch.zeros(1, 2),
    )
    fusion.set_pair_context(
        "v2_swin_context_r0", r0_payload, moving_semantic, fixed_semantic
    )
    _ = fusion(x, y); _ = fusion(y, x)
    r0_audit = fusion.audit
    fusion.clear_pair_context()
    assert float(r0_audit["candidate_count"]) == 1
    assert r0_audit["candidate_count"].is_floating_point()
    assert abs(float(r0_audit["attention_entropy"])) < 1e-7

    # Isolate WHERE/WHAT: posterior chooses delta=(+1,0), while V comes from
    # the rich Moving semantic ramp rather than from the descriptor tensor.
    attention = SemanticCandidateAttention(1, 1, 1, 1)
    with torch.no_grad():
        attention.query.weight.zero_()
        attention.key.weight.zero_()
        attention.value.weight.fill_(1.0)
        attention.relative_bias.zero_()
    ramp = torch.arange(25, dtype=torch.float32).view(1, 1, 5, 5)
    posterior = torch.zeros(1, 9, 5, 5)
    posterior[:, 7] = 1.0
    message, audit = attention(
        torch.zeros(1, 1, 5, 5), ramp, torch.zeros(1, 1, 5, 5),
        payload(torch.zeros(1, 2, 5, 5), posterior,
                offset_lattice(1, ramp.device, ramp.dtype)), False,
    )
    assert torch.allclose(message[..., 1:3, 1:4], ramp[..., 2:4, 1:4], atol=1e-4)
    assert float(audit["candidate_count"]) == 9

    print("XCAT CC-LWCA checks passed", {
        "known_offset_dy_dx": mean.tolist(),
        "v2_cross_scale_offset_dy_dx": hierarchy_mean.tolist(),
        "v2_chain": "Scale2(r3)->Scale1(r1)->Scale0(r1)",
        "where_what_contract": True,
        "explicit_raw_tap_contract": True,
        "pair_ldm_bypass_removed": True,
        "fixed_query_moving_kv_direction": True,
        "center_direction_and_units": True,
        "qkv_and_fusion_gradients": True,
        "swin_query_zero_initialization": True,
        "original_semantics_optional": True,
        "exact_finest_grid_required": True,
        "unified_old_lwca_calls": old.calls,
        "r1_valid_fraction": float(unified_audit["valid_fraction"]),
        "r1_valid_candidates_per_pixel": float(
            unified_audit["valid_candidates_per_pixel"]
        ),
        "r0_attention_entropy": float(r0_audit["attention_entropy"]),
        "shuffle_validity_exact": True,
        "shuffle_changed_fraction": float(shuffle_audit["shuffle_changed_fraction"]),
    })


if __name__ == "__main__":
    main()
