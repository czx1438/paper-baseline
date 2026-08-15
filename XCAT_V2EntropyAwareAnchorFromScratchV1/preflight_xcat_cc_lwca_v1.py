"""One-pair CUDA preflight before expensive five-group CC-LWCA training."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from TransModels.LDMMorph import LDMMorph
from TransModels.XCATCorrespondenceConditionedLWCAV1 import (
    CorrespondenceConditionedDiffeomorphic,
    CorrespondenceConditionedLDMMorph,
    METHODS,
    parameter_count,
)
from train_xcat_cc_lwca_v1 import FrozenDescriptorStack
from train_xcat_phase_graph_registration_v1 import freeze
from xcat_geometry_descriptor_common_v1 import (
    encode,
    extract_scores_from_latents,
    sha256,
)
from xcat_phase_graph_common_v1 import load_image
from xcat_registration_runtime_v1 import load_ldm, seed_everything
from xcat_cc_lwca_common_v1 import SHUFFLE_MAX_NEAR_CENTER_FRACTION


def options():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--ldm_config", required=True)
    parser.add_argument("--ldm_ckpt", required=True)
    parser.add_argument("--parent_descriptor_ckpt", required=True)
    parser.add_argument("--descriptor_kill_ckpt", required=True)
    parser.add_argument("--descriptor_audit_summary", required=True)
    parser.add_argument("--descriptor_method", default="continued_control")
    parser.add_argument("--initial_checkpoint", required=True)
    parser.add_argument("--seed", type=int, default=20260808)
    parser.add_argument("--candidate_chunk", type=int, default=16)
    return parser.parse_args()


def image_tensor(root, patient, phase, slice_id):
    return torch.from_numpy(load_image(root, patient, phase, slice_id))[None, None].cuda().float()


def make_model(method):
    base = LDMMorph(256, 384, 640, 896, use_ldm=True, use_motion_film=False)
    wrapped = CorrespondenceConditionedLDMMorph(base, method, pair_score_channels=256)
    return CorrespondenceConditionedDiffeomorphic(wrapped, 6, .25).cuda()


def state_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    opt = options()
    seed_everything(opt.seed)
    ldm = load_ldm(opt.ldm_config, opt.ldm_ckpt)
    freeze(ldm)
    stack = FrozenDescriptorStack(
        ldm, opt.parent_descriptor_ckpt, opt.descriptor_kill_ckpt,
        opt.descriptor_audit_summary,
        opt.descriptor_method, torch.device("cuda"),
    )
    fixed = image_tensor(opt.data_root, 2, 0, 9)
    moving = image_tensor(opt.data_root, 2, 5, 9)
    minimum, maximum = fixed.min(), fixed.max()
    fixed = (fixed - minimum) / (maximum - minimum).clamp_min(1e-6)
    moving = (moving - minimum) / (maximum - minimum).clamp_min(1e-6)
    legacy_raw = extract_scores_from_latents(
        ldm, encode(ldm, moving), encode(ldm, fixed),
        [{"timestep": 1, "clean": False}], opt.seed,
    )[0]
    initial = torch.load(opt.initial_checkpoint, map_location="cpu")
    if initial.get("seed") != opt.seed:
        raise RuntimeError("shared initialization seed mismatch")
    if initial.get("parent_descriptor_sha256") != sha256(opt.parent_descriptor_ckpt):
        raise RuntimeError("shared initialization descriptor provenance mismatch")

    # Algebraic zero-init equivalence must be tested on the same model and
    # payload in eval mode. Comparing independent train-mode forwards would
    # incorrectly include dropout/random-state differences.
    probe_scores, probe_semantics, probe_correspondence, _ = stack.scores_and_offset(
        moving, fixed, "v2_fixed_query_r1", 1, opt.seed, opt.candidate_chunk,
        shuffle_seed=opt.seed + 91,
    )
    probe = make_model("v2_fixed_query_r1")
    probe.load_state_dict(initial["model_state_dict"], strict=True)
    probe.eval()
    with torch.no_grad():
        fixed_query_output = probe(
            moving, fixed, *probe_scores, correspondence=probe_correspondence,
            moving_semantic=probe_semantics["moving"],
            fixed_semantic=probe_semantics["fixed"],
        )["displacement"]
        probe.backbone.method = "v2_swin_context_r1"
        swin_query_output = probe(
            moving, fixed, *probe_scores, correspondence=probe_correspondence,
            moving_semantic=probe_semantics["moving"],
            fixed_semantic=probe_semantics["fixed"],
        )["displacement"]
    if not torch.equal(fixed_query_output, swin_query_output):
        difference = float((fixed_query_output - swin_query_output).abs().max())
        raise RuntimeError(
            "zero-init Swin Query is not algebraically bit-exact to the "
            f"Fixed-only Query control; max_abs_error={difference:.3e}"
        )
    del probe, fixed_query_output, swin_query_output

    reports = []
    state_keys = None
    parameter_counts = set()
    state_digests = set()
    for method in METHODS:
        scores, raw_semantics, correspondence, cost_audit = stack.scores_and_offset(
            moving, fixed, method, 1, opt.seed, opt.candidate_chunk,
            shuffle_seed=opt.seed + 91,
        )
        model = make_model(method)
        model.load_state_dict(initial["model_state_dict"], strict=True)
        keys = tuple(model.state_dict())
        state_keys = keys if state_keys is None else state_keys
        if keys != state_keys:
            raise RuntimeError(f"state key mismatch for {method}")
        parameter_counts.add(parameter_count(model))
        state_digests.add(state_digest(model))
        model.train()
        if not raw_semantics["score1_exact_reconstruction"]:
            raise RuntimeError("raw score1 was not reconstructed exactly from explicit taps")
        if not all(torch.equal(explicit, legacy) for explicit, legacy in zip(scores, legacy_raw)):
            raise RuntimeError("explicit raw-tap extraction differs from legacy score packing")
        unified = method != "original_lgca"
        output = model(
            moving, fixed, *scores, correspondence=correspondence,
            moving_semantic=raw_semantics["moving"] if unified else None,
            fixed_semantic=raw_semantics["fixed"] if unified else None,
        )
        displacement = output["displacement"]
        if displacement.shape != (1, 2, 512, 512):
            raise RuntimeError(f"unexpected displacement for {method}: {displacement.shape}")
        displacement.square().mean().backward()
        fusion = model.backbone.finest_fusion
        c1_gradient = sum(
            0.0 if parameter.grad is None else float(parameter.grad.abs().sum())
            for parameter in model.backbone.backbone.c1.parameters()
        )
        if unified:
            if float(fusion.audit["old_lwca_called"]) != 0.0:
                raise RuntimeError(f"old lwca1 executed in {method}")
            always_required_gradients = [
                fusion.semantic_attention.value.weight.grad,
                fusion.global_fuse[0].weight.grad,
                fusion.latent_fuse[0].weight.grad,
            ]
            if not all(value is not None and torch.isfinite(value).all()
                       and float(value.abs().sum()) > 0
                       for value in always_required_gradients):
                raise RuntimeError(
                    f"CC-LWCA Value/fusion path has missing gradient in {method}"
                )
            query_gradient = fusion.semantic_attention.query.weight.grad
            key_gradient = fusion.semantic_attention.key.weight.grad
            context_gradient = fusion.semantic_attention.context_query.weight.grad
            if method == "v2_swin_context_r0":
                # With one candidate softmax is identically one. Q/K and the
                # Query context cannot affect candidate selection, so their
                # mathematically correct gradients are zero (or absent).
                for name, value in (
                    ("query", query_gradient), ("key", key_gradient),
                    ("context_query", context_gradient),
                ):
                    if value is not None and (
                        not torch.isfinite(value).all()
                        or float(value.abs().sum()) != 0.0
                    ):
                        raise RuntimeError(
                            f"R0 unexpectedly has a nonzero {name} gradient"
                        )
            else:
                for name, value in (("query", query_gradient), ("key", key_gradient)):
                    if (value is None or not torch.isfinite(value).all()
                            or float(value.abs().sum()) <= 0):
                        raise RuntimeError(f"R1 has no {name} gradient in {method}")
            if method in ("v2_swin_context_r1", "v2_swin_context_r1_shuffle"):
                if (context_gradient is None or not torch.isfinite(context_gradient).all()
                        or float(context_gradient.abs().sum()) <= 0):
                    raise RuntimeError(f"Swin query context has no gradient in {method}")
            elif method == "v2_fixed_query_r1" and context_gradient is not None and float(context_gradient.abs().sum()) != 0.0:
                raise RuntimeError("fixed-query control unexpectedly trains Swin query context")
            if c1_gradient != 0.0:
                raise RuntimeError(f"pair-LDM c1 remains a finest bypass in {method}")
            context_norm = float(fusion.audit["context_query_norm"])
            if method in ("v2_swin_context_r0", "v2_swin_context_r1",
                          "v2_swin_context_r1_shuffle") and context_norm != 0.0:
                raise RuntimeError(
                    "zero-initialized Swin Query is unexpectedly active before training"
                )
        else:
            if float(fusion.audit["old_lwca_called"]) != 1.0:
                raise RuntimeError("Original did not execute old lwca1")
            if c1_gradient <= 0.0:
                raise RuntimeError("Original no longer uses its pair-LDM c1 path")
        candidate_count = float(fusion.audit["candidate_count"])
        expected = 0 if method == "original_lgca" else (1 if method == "v2_swin_context_r0" else 9)
        if candidate_count != expected:
            raise RuntimeError((method, candidate_count, expected))
        valid_fraction = float(fusion.audit["valid_fraction"])
        valid_candidates = float(fusion.audit["valid_candidates_per_pixel"])
        no_valid_fraction = float(fusion.audit["no_valid_pixel_fraction"])
        if method in ("v2_fixed_query_r1", "v2_swin_context_r1", "v2_swin_context_r1_shuffle"):
            if not (.5 < valid_fraction <= 1.0):
                raise RuntimeError(f"abnormal R1 valid fraction in {method}: {valid_fraction}")
            if valid_candidates <= 4.0:
                raise RuntimeError(f"too few valid R1 candidates in {method}: {valid_candidates}")
            if not (0.0 <= no_valid_fraction < .2):
                raise RuntimeError(
                    f"too many pixels without an R1 candidate in {method}: "
                    f"{no_valid_fraction}"
                )
        logit_audit = {
            name: float(fusion.audit[name])
            for name in (
                "semantic_logit_std",
                "geometry_logit_std",
                "geometry_to_semantic_std_ratio",
            )
        }
        if not all(torch.isfinite(torch.tensor(value)) for value in logit_audit.values()):
            raise RuntimeError(f"non-finite attention logit audit in {method}: {logit_audit}")
        if method == "v2_swin_context_r1_shuffle":
            if float(cost_audit["validity_match_abs_error"]) != 0.0:
                raise RuntimeError("Shuffle validity is not exact")
            if float(cost_audit["valid_count_exact_match_fraction"]) != 1.0:
                raise RuntimeError("Shuffle per-pixel valid count is not exact")
            if float(cost_audit["shuffle_near_center_fraction"]) > SHUFFLE_MAX_NEAR_CENTER_FRACTION:
                raise RuntimeError("Shuffle centers remain too close to correct centers")
            if float(cost_audit["shuffle_changed_fraction"]) < .95:
                raise RuntimeError("Shuffle changed fewer than 95% of spatial centers")
            if float(cost_audit["shuffle_singleton_fraction"]) > .05:
                raise RuntimeError("Too many centers belong to unshufflable singleton bins")
        reports.append({
            "method": method,
            "candidates": expected,
            "old_lwca_called": float(fusion.audit["old_lwca_called"]),
            "message_norm": float(fusion.audit["message_norm"]),
            "valid_fraction": float(fusion.audit["valid_fraction"]),
            "valid_candidates_per_pixel": valid_candidates,
            "no_valid_pixel_fraction": no_valid_fraction,
            "center_mean_feature_px": 0.0 if not cost_audit else float(cost_audit["center_magnitude"]),
            "anchor_scale": 0.0 if not cost_audit else float(cost_audit["anchor_scale"]),
            "anchor_radius": 0.0 if not cost_audit else float(cost_audit["anchor_radius"]),
            "refine_scale": 0.0 if not cost_audit else float(cost_audit["refine_scale"]),
            "refine_radius": 0.0 if not cost_audit else float(cost_audit["refine_radius"]),
            "fine_scale": 0.0 if not cost_audit else float(cost_audit["fine_scale"]),
            "fine_radius": 0.0 if not cost_audit else float(cost_audit["fine_radius"]),
            "explicit_raw_taps": True,
            "pair_ldm_c1_gradient_l1": c1_gradient,
            "fixed_query_norm": float(fusion.audit["fixed_query_norm"]),
            "context_query_norm": float(fusion.audit["context_query_norm"]),
            "context_query_gradient_l1": 0.0 if fusion.semantic_attention.context_query.weight.grad is None else float(fusion.semantic_attention.context_query.weight.grad.abs().sum()),
            **logit_audit,
        })
    if len(parameter_counts) != 1:
        raise RuntimeError(f"five methods have different parameter counts: {parameter_counts}")
    if len(state_digests) != 1:
        raise RuntimeError("five methods did not load bit-exact identical parameters")
    if any(parameter.requires_grad for parameter in stack.descriptor.parameters()):
        raise RuntimeError("geometry descriptor is not frozen")
    print(json.dumps({
        "patient_used": 2,
        "test_patient_4_read": False,
        "bit_exact_initial_checkpoint": sha256(opt.initial_checkpoint),
        "equal_parameter_count": parameter_counts.pop(),
        "bit_exact_loaded_state_sha256": state_digests.pop(),
        "zero_init_primary_equals_fixed_query": True,
        "descriptor_frozen": True,
        "descriptor_selected_state_key": stack.selected_state_key,
        "descriptor_selected_state_sha256": stack.selected_state_sha256,
        "audited_selected_state_sha256": stack.audited_selected_state_sha256,
        "selected_state_exact_match": True,
        "checkpoint_file_exact_match": stack.checkpoint_file_exact_match,
        "continued_control_state_sha256": stack.continued_control_sha256,
        "equivariant_count_state_sha256": stack.equivariant_count_sha256,
        "fixed_step_checkpoint_sha256": stack.fixed_step_checkpoint_sha256,
        "fixed_step_audit_sha256": stack.fixed_step_audit_sha256,
        "reports": reports,
        "passed": True,
    }, indent=2))


if __name__ == "__main__":
    main()
