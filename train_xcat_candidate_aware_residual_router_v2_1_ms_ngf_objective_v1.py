#!/usr/bin/env python3
"""Train XCAT Candidate-Aware Residual Router V2.1 + MS-NGF objective.

Scientific intervention
-----------------------
Keep the entire Candidate-Aware Residual Router V2.1 architecture, data protocol,
initialization, optimizer, Strong-dose Base anchor, inverse term, and historical
registration objective intact. Add exactly one mask-free training variable:

    L_total_new = L_total_V2.1 + geo_w * L_MS_NGF(final warped, fixed, body mask).

MS-NGF is the exact sign-invariant {1,2,4}-scale proxy that won the frozen
proxy-gradient alignment diagnostic. Heart/Liver masks remain validation-only.

The candidate-aware architecture is unchanged:

The historical V1 state-only router remains the baseline logit z_state. The new
branch observes the centered expert proposal Y_k-mean(Y) and a bilinear
context×proposal interaction, then predicts a shared scalar residual delta_z_k:

    z_final_k = z_state_k + delta_z_k.

The residual score head is zero initialized, so step0 network function is
identical to V1/V2.1. Because the training objective intentionally changes,
step1 parameter gradients are not required to equal V1/V2.1. No anatomy mask is
used in training; masks remain validation-only judges.
"""
from __future__ import annotations

import argparse
import inspect
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.utils.data as Data

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Reuse already audited data/descriptor/loss helpers from the Strong experiment.
# The runner prints the actual imported path so a stale duplicate cannot stay hidden.
import train_xcat_anchor_dose_shuffle_v1 as anchor_train

from TransModels.LDMMorph import LDMMorph
from TransModels.XCATAnchorAblationLWCAV1 import (
    CorrespondenceConditionedLDMMorph,
    parameter_count as v2_parameter_count,
)
from TransModels.XCATCandidateAwareResidualRouterV2_1 import (
    EXPERIMENT_VERSION as MODEL_EXPERIMENT_VERSION,
    CandidateAwarePreserveCorrectDiffeomorphicV2_1,
    candidate_parameter_count,
    correction_parameter_count,
    parameter_count,
)
from sey_allpairs_symmetric_common_v1 import field_rms_px, inverse_consistency
from train_xcat_phase_graph_registration_v1 import (
    append_csv,
    base_loss,
    masked_similarity,
    next_batch,
    oob_ratio,
    sampled_directed_pairs,
    summarize,
    summarize_by_phase,
)
from utils.utils import MSE, SpatialTransform
from xcat_anatomy_metrics_v1 import anatomy_metrics, warp_binary_mask
from xcat_cc_lwca_common_v1 import stable_seed
from xcat_geometry_descriptor_common_v1 import (
    LOCKED_TEST_PATIENTS,
    TRAIN_PATIENTS,
    VAL_PATIENTS,
    assert_split,
    sha256,
)
from xcat_phase_graph_common_v1 import (
    SPLITS,
    XCATGraphSequenceDataset,
    collate_sequences,
    graph_audit,
    load_mask,
)
from xcat_registration_runtime_v1 import (
    body_mask,
    jacobian_values,
    load_ldm,
    masked_mse,
    ncc_loss,
    seed_everything,
)
from xcat_proxy_gradient_alignment_common_v1 import multiscale_ngf_loss


METHOD = "v2_swin_context_r1"
OBJECTIVE_EXPERIMENT_VERSION = "XCATCandidateAwareResidualRouterV2_1_MSNGFObjectiveV1.0"
EXPECTED_V21_MODEL_SOURCE_SHA256 = "efdb7efd81ceb1b2cb2bfe9d97a11b77aa668bc4841ba69ecff674ab1a027d69"
EXPECTED_V21_TRAIN_SOURCE_SHA256 = "7c21076feaae8a1939c8cf74f4727cd2d25d4e09b77f01a94f931475ca8f3532"
EXPECTED_PROXY_COMMON_SOURCE_SHA256 = "9315b1bb161d508d0579fef91a6a61994fd3d697c622b131d619a69cb9a2f946"
V1_REFERENCE_SHA256 = "23a788793a7d035da680a68f43a77ac2024ec55289f0d0c93dd7d7e9c46db9e6"
EXPECTED_V1_MODEL_SOURCE_SHA256 = "64de29b9ccab86341b636a6e62b5044beca92d3ce781312460cf14debfb0486e"
EXPECTED_V1_TRAIN_SOURCE_SHA256 = "faa9bd6443be2e38ecf0a1e7e5e5df6d1f24822058e12e5b2e95bbd796e62f35"
EXPECTED_ANCHOR_SOURCE_SHA256 = "028c4f8e70673a06a926c17963a7c84a4100be5e057cd342928c705c4e910b88"


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--method", default=METHOD, choices=(METHOD,))
    p.add_argument("--graph_mode", default="bidirectional_reference",
                   choices=("reference_only", "bidirectional_reference", "sparse_phase_graph"))
    p.add_argument("--data_root", default="./xcat_data")
    p.add_argument("--mask_root", default="./ldm/data/coronal_slice_npz")
    p.add_argument("--ldm_config", required=True)
    p.add_argument("--ldm_ckpt", required=True)
    p.add_argument("--parent_descriptor_ckpt", required=True)
    p.add_argument("--descriptor_kill_ckpt", required=True)
    p.add_argument("--descriptor_audit_summary", required=True)
    p.add_argument("--descriptor_method", default="continued_control",
                   choices=("current_adapter", "continued_control", "equivariant_count"))
    p.add_argument("--initial_checkpoint", required=True)
    p.add_argument("--anchor1_checkpoint", required=True)
    p.add_argument("--anchor1_calibration", required=True)
    p.add_argument("--strong_checkpoint", required=True)
    p.add_argument("--strong_validation_dir", required=True)
    p.add_argument("--v1_reference_checkpoint", required=True)
    p.add_argument("--v1_validation_dir", required=True)
    p.add_argument("--nested_interaction_audit_summary", required=True)
    p.add_argument("--proxy_alignment_summary", required=True)
    p.add_argument("--save_root", required=True)
    p.add_argument("--run_mode", choices=("pilot", "formal"), default="pilot")

    # Exact historical fair-training protocol.
    p.add_argument("--max_steps", type=int, default=5000)
    p.add_argument("--checkpoint_interval", type=int, default=500)
    p.add_argument("--validation_interval", type=int, default=1250)
    p.add_argument("--early_stop_patience", type=int, default=0)
    p.add_argument("--early_stop_min_delta", type=float, default=1e-4)
    p.add_argument("--log_interval", type=int, default=25)
    p.add_argument("--bs", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=20260808)
    p.add_argument("--data_seed", type=int, default=20260809)
    p.add_argument("--t_enc", type=int, default=1)
    p.add_argument("--candidate_chunk", type=int, default=16)
    p.add_argument("--fg_thr", type=float, default=.05)
    p.add_argument("--beta", type=float, default=.8)
    p.add_argument("--smth_labda", type=float, default=.4)
    p.add_argument("--inverse_w", type=float, default=.002)
    p.add_argument("--closure_epsilon_px", type=float, default=.05)
    p.add_argument("--integration_steps", type=int, default=6)
    p.add_argument("--velocity_limit", type=float, default=.25)
    p.add_argument("--grad_clip", type=float, default=5.)
    p.add_argument("--loss_type", choices=("ncc", "mse"), default="ncc")

    # Single new scientific variable: exact MS-NGF proxy selected by the
    # frozen proxy-gradient alignment diagnostic.  geo_w is explicit/required
    # so a formal run cannot silently use an unintended coefficient.
    p.add_argument("--geo_w", type=float, required=True)
    p.add_argument("--ngf_scales", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--ngf_eta", type=float, default=.01)

    # Preservation branch = exactly Strong's descriptor-anchor dose.
    p.add_argument("--anchor_target_fraction", type=float, default=.10)
    p.add_argument("--anchor_warmup_steps", type=int, default=500)
    p.add_argument("--anchor_calibration_batches", type=int, default=32)
    p.add_argument("--base_anchor_multiplier", type=float, default=2.0)

    # New architecture. Kept deliberately small/pre-registered in V1.
    p.add_argument("--correction_channels", type=int, default=64)
    p.add_argument("--expert_count", type=int, default=4)
    p.add_argument("--router_hidden", type=int, default=32)
    p.add_argument("--router_cell_size_px", type=int, default=32)
    p.add_argument("--candidate_rank", type=int, default=8)
    return p.parse_args()


def module_paths():
    modules = {
        "train_xcat_anchor_dose_shuffle_v1": anchor_train,
    }
    import TransModels.XCATAnchorAblationLWCAV1 as v2mod
    import TransModels.XCATCandidateAwareResidualRouterV2_1 as newmod
    import train_xcat_phase_graph_registration_v1 as phase_train
    import xcat_registration_runtime_v1 as runtime
    import xcat_proxy_gradient_alignment_common_v1 as proxy_common
    import train_xcat_candidate_aware_residual_router_v2_1 as v21_train_source
    modules.update({
        "TransModels.XCATAnchorAblationLWCAV1": v2mod,
        "TransModels.XCATCandidateAwareResidualRouterV2_1": newmod,
        "train_xcat_candidate_aware_residual_router_v2_1": v21_train_source,
        "train_xcat_phase_graph_registration_v1": phase_train,
        "xcat_registration_runtime_v1": runtime,
        "xcat_proxy_gradient_alignment_common_v1": proxy_common,
    })
    return {name: str(Path(inspect.getfile(mod)).resolve()) for name, mod in modules.items()}



def verify_anchor1_reference(opt):
    payload = torch.load(opt.anchor1_checkpoint, map_location="cpu")
    if payload.get("method") != METHOD or int(payload.get("step", -1)) != 5000:
        raise RuntimeError("Anchor1 reference must be v2_swin_context_r1 @ step5000")
    if payload.get("initial_checkpoint_sha256") != sha256(opt.initial_checkpoint):
        raise RuntimeError("Anchor1/shared-step0 checkpoint mismatch")
    for field, path in (
        ("ldm_sha256", opt.ldm_ckpt),
        ("parent_descriptor_sha256", opt.parent_descriptor_ckpt),
        ("descriptor_kill_sha256", opt.descriptor_kill_ckpt),
    ):
        if payload.get(field) != sha256(path):
            raise RuntimeError(f"Anchor1 reference {field} mismatch")
    ref_opt = payload.get("options", {})
    # A 1250-step pilot is allowed, so max_steps/validation_interval are not
    # required to equal the completed 5000-step reference. Every optimization
    # field that changes the trajectory up to step 1250 remains locked.
    locked = (
        "graph_mode", "bs", "lr", "seed", "data_seed", "t_enc",
        "candidate_chunk", "fg_thr", "beta", "smth_labda", "inverse_w",
        "closure_epsilon_px", "integration_steps", "velocity_limit",
        "grad_clip", "loss_type", "anchor_target_fraction",
        "anchor_warmup_steps", "anchor_calibration_batches", "descriptor_method",
    )
    for field in locked:
        current = getattr(opt, field)
        reference = ref_opt.get(field)
        if current != reference:
            raise RuntimeError(
                f"Anchor1 protocol mismatch {field}: current={current}, reference={reference}"
            )
    return {
        "path": str(Path(opt.anchor1_checkpoint).resolve()),
        "sha256": sha256(opt.anchor1_checkpoint),
        "step": int(payload["step"]),
        "validation": payload.get("validation"),
        "locked_fields": {k: ref_opt.get(k) for k in locked},
    }

def verify_strong_reference(opt):
    payload = torch.load(opt.strong_checkpoint, map_location="cpu")
    if payload.get("method") != METHOD or int(payload.get("step", -1)) != 5000:
        raise RuntimeError("Strong reference must be v2_swin_context_r1 @ step5000")
    if payload.get("initial_checkpoint_sha256") != sha256(opt.initial_checkpoint):
        raise RuntimeError("Strong/shared-step0 checkpoint mismatch")
    for field, path in (
        ("ldm_sha256", opt.ldm_ckpt),
        ("parent_descriptor_sha256", opt.parent_descriptor_ckpt),
        ("descriptor_kill_sha256", opt.descriptor_kill_ckpt),
    ):
        if payload.get(field) != sha256(path):
            raise RuntimeError(f"Strong reference {field} mismatch")
    ref_opt = payload.get("options", {})
    if ref_opt.get("anchor_ablation_mode") != "strong":
        raise RuntimeError("reference checkpoint is not Anchor-Strong")
    if abs(float(ref_opt.get("anchor_weight_multiplier", -1)) - 2.0) > 1e-12:
        raise RuntimeError("Strong reference does not use 2x Anchor1 weight")
    locked = (
        "graph_mode", "bs", "lr", "seed", "data_seed", "t_enc",
        "candidate_chunk", "fg_thr", "beta", "smth_labda", "inverse_w",
        "closure_epsilon_px", "integration_steps", "velocity_limit",
        "grad_clip", "loss_type", "anchor_target_fraction",
        "anchor_warmup_steps", "anchor_calibration_batches", "descriptor_method",
    )
    for field in locked:
        current = getattr(opt, field)
        reference = ref_opt.get(field)
        if current != reference:
            raise RuntimeError(
                f"Strong protocol mismatch {field}: current={current}, reference={reference}"
            )
    return {
        "path": str(Path(opt.strong_checkpoint).resolve()),
        "sha256": sha256(opt.strong_checkpoint),
        "step": int(payload["step"]),
        "validation": payload.get("validation"),
        "locked_fields": {k: ref_opt.get(k) for k in locked},
    }


def verify_v1_source_contract():
    expected = {
        "TransModels/XCATSpatialAdaptivePreserveCorrectV1.py": EXPECTED_V1_MODEL_SOURCE_SHA256,
        "train_xcat_spatial_adaptive_preserve_correct_v1.py": EXPECTED_V1_TRAIN_SOURCE_SHA256,
        "train_xcat_anchor_dose_shuffle_v1.py": EXPECTED_ANCHOR_SOURCE_SHA256,
    }
    result = {}
    for path, wanted in expected.items():
        if not Path(path).is_file():
            raise RuntimeError(f"missing historical V1 source required for fairness: {path}")
        actual = sha256(path)
        if actual != wanted:
            raise RuntimeError(
                f"historical V1 source contract mismatch for {path}: "
                f"actual={actual}, expected={wanted}"
            )
        result[path] = actual
    return result


def verify_objective_source_contract():
    expected = {
        "TransModels/XCATCandidateAwareResidualRouterV2_1.py": EXPECTED_V21_MODEL_SOURCE_SHA256,
        "train_xcat_candidate_aware_residual_router_v2_1.py": EXPECTED_V21_TRAIN_SOURCE_SHA256,
        "xcat_proxy_gradient_alignment_common_v1.py": EXPECTED_PROXY_COMMON_SOURCE_SHA256,
    }
    result = {}
    for path, wanted in expected.items():
        if not Path(path).is_file():
            raise RuntimeError(f"missing source required for MS-NGF objective fairness: {path}")
        actual = sha256(path)
        if actual != wanted:
            raise RuntimeError(
                f"MS-NGF objective source contract mismatch for {path}: "
                f"actual={actual}, expected={wanted}"
            )
        result[path] = actual
    return result


def verify_v1_reference(opt):
    actual_sha = sha256(opt.v1_reference_checkpoint)
    if actual_sha != V1_REFERENCE_SHA256:
        raise RuntimeError(
            "wrong V1 rerun reference checkpoint: "
            f"actual={actual_sha}, expected={V1_REFERENCE_SHA256}"
        )
    payload = torch.load(opt.v1_reference_checkpoint, map_location="cpu")
    if payload.get("version") != "XCATSpatialAdaptivePreserveCorrectV1.0":
        raise RuntimeError("V1 reference version mismatch")
    if payload.get("method") != METHOD or int(payload.get("step", -1)) != 5000:
        raise RuntimeError("V1 reference must be rerun V1 @ step5000")
    if payload.get("initial_checkpoint_sha256") != sha256(opt.initial_checkpoint):
        raise RuntimeError("V1/shared-step0 checkpoint mismatch")
    split = payload.get("split") or {}
    normalized = {k: [int(v) for v in split.get(k, [])] for k in ("train", "val", "test")}
    expected_split = {"train": [0, 1, 3, 5], "val": [2], "test": [4]}
    if normalized != expected_split:
        raise RuntimeError(f"V1 reference split mismatch: {normalized}")
    ref_opt = payload.get("options", {})
    locked = (
        "graph_mode", "bs", "lr", "seed", "data_seed", "t_enc",
        "candidate_chunk", "fg_thr", "beta", "smth_labda", "inverse_w",
        "closure_epsilon_px", "integration_steps", "velocity_limit",
        "grad_clip", "loss_type", "anchor_target_fraction",
        "anchor_warmup_steps", "anchor_calibration_batches", "descriptor_method",
        "base_anchor_multiplier", "correction_channels", "expert_count",
        "router_hidden", "router_cell_size_px",
    )
    for field in locked:
        current = getattr(opt, field)
        reference = ref_opt.get(field)
        if current != reference:
            raise RuntimeError(
                f"V1 trajectory contract mismatch {field}: "
                f"current={current}, reference={reference}"
            )
    validation = payload.get("validation") or {}
    if abs(float(validation.get("heart_dice", -1)) - 0.6805043209397555) > 2e-6:
        raise RuntimeError("V1 reference Heart Dice mismatch")
    if abs(float(validation.get("large_motion_heart_dice", -1)) - 0.6303198150591817) > 2e-6:
        raise RuntimeError("V1 reference large-motion Heart Dice mismatch")
    return {
        "path": str(Path(opt.v1_reference_checkpoint).resolve()),
        "sha256": actual_sha,
        "step": int(payload["step"]),
        "validation": validation,
        "locked_fields": {k: ref_opt.get(k) for k in locked},
    }


def verify_nested_interaction_audit(opt):
    path = Path(opt.nested_interaction_audit_summary)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("version") != "XCATExpertProposalNestedInteractionAuditV2.0":
        raise RuntimeError("nested interaction diagnostic version mismatch")
    if payload.get("upstream_checkpoint_sha256") != V1_REFERENCE_SHA256:
        raise RuntimeError("nested interaction diagnostic used the wrong V1 checkpoint")
    if payload.get("patient4_read") is not False:
        raise RuntimeError("nested interaction diagnostic violated patient4 lock")
    contract = payload.get("sample_contract") or {}
    expected = {
        "active_cells": 6183, "pairs": 171, "logical_slices": 19,
        "large_motion_pairs": 43, "state_channels": 32, "experts": 4,
        "expert_feature_channels": 64, "state_pca_rank": 8,
        "proposal_pca_rank": 8, "interaction_residual_features": 72,
    }
    for key, wanted in expected.items():
        if int(contract.get(key, -1)) != int(wanted):
            raise RuntimeError(
                f"nested interaction diagnostic contract changed {key}: "
                f"{contract.get(key)} != {wanted}"
            )
    overall = payload["oof_probe_clustered_pair_macro"]
    large = payload["oof_probe_clustered_pair_macro_large_motion"]
    # Pre-registered go/no-go evidence: correct association must beat both the
    # state-only baseline and same-capacity shuffled association on held slices.
    required_positive = (
        (overall, "interaction_minus_state", "centered_spearman"),
        (overall, "interaction_minus_state", "mean_cell_cosine"),
        (overall, "interaction_minus_state", "positive_descent_alignment_fraction"),
        (overall, "interaction_minus_shuffled", "centered_spearman"),
        (overall, "interaction_minus_shuffled", "mean_cell_cosine"),
        (large, "interaction_minus_shuffled", "centered_spearman"),
        (large, "interaction_minus_shuffled", "mean_cell_cosine"),
        (large, "interaction_minus_shuffled", "top_expert_accuracy"),
    )
    evidence = {}
    for table, contrast, metric in required_positive:
        stats = table[contrast][metric]
        low = float(stats["ci95_low"])
        if low <= 0.0:
            raise RuntimeError(
                f"diagnostic no longer supports training: {contrast}/{metric} "
                f"CI low={low}"
            )
        evidence[f"{contrast}/{metric}"] = dict(stats)
    return {
        "path": str(path.resolve()),
        "sha256": sha256(path),
        "version": payload["version"],
        "upstream_checkpoint_sha256": payload["upstream_checkpoint_sha256"],
        "sample_contract": contract,
        "required_positive_evidence": evidence,
    }


def load_shared_initialization(model, initial_payload):
    """Load every historical V2 tensor exactly; allow only new head parameters missing."""
    result = model.load_state_dict(initial_payload["model_state_dict"], strict=False)
    unexpected = list(result.unexpected_keys)
    missing = list(result.missing_keys)
    if unexpected:
        raise RuntimeError(f"unexpected shared-step0 keys: {unexpected[:10]}")
    illegal_missing = [
        key for key in missing
        if not key.startswith("adaptive_correction.")
    ]
    if illegal_missing:
        raise RuntimeError(f"non-new parameters missing from shared step0: {illegal_missing[:10]}")
    current = model.state_dict()
    max_abs = 0.0
    for key, ref in initial_payload["model_state_dict"].items():
        if key not in current:
            raise RuntimeError(f"shared step0 key disappeared: {key}")
        err = float((current[key].detach().cpu() - ref.detach().cpu()).abs().max())
        max_abs = max(max_abs, err)
    if max_abs != 0.0:
        raise RuntimeError(f"shared step0 tensors are not bit-exact: max_abs={max_abs}")
    return {"missing_new_keys": missing, "existing_tensor_max_abs_error": max_abs}


def make_model(opt, stack):
    base = LDMMorph(256, 384, 640, 896, use_ldm=True, use_motion_film=False)
    backbone = CorrespondenceConditionedLDMMorph(base, METHOD, pair_score_channels=256)
    model = CandidateAwarePreserveCorrectDiffeomorphicV2_1(
        backbone,
        integration_steps=opt.integration_steps,
        velocity_limit=opt.velocity_limit,
        correction_channels=opt.correction_channels,
        expert_count=opt.expert_count,
        router_hidden=opt.router_hidden,
        router_cell_size_px=opt.router_cell_size_px,
        candidate_rank=opt.candidate_rank,
    )
    return model


def _mean_audit(outputs, key):
    values = [out["routing_audit"][key] for out in outputs]
    return torch.stack(values).mean()


def _usage_mean(outputs):
    return torch.stack([out["routing_audit"]["router_usage"] for out in outputs]).mean(0)


def _state_usage_mean(outputs):
    return torch.stack([out["routing_audit"]["state_router_usage"] for out in outputs]).mean(0)


def _raw_grad_norm(parameters):
    terms = []
    for parameter in parameters:
        if parameter.grad is not None:
            terms.append(parameter.grad.detach().float().square().sum())
    if not terms:
        return 0.0
    return float(torch.stack(terms).sum().sqrt())


def validate(opt, model, stack, transform, loader, step):
    """Historical validation + base-vs-final mechanism readout in the same forward."""
    model.eval()
    rows = []
    with torch.no_grad():
        for images, patients, slices in loader:
            images = images.cuda().float()
            for item in range(images.shape[0]):
                patient, slice_id = int(patients[item]), int(slices[item])
                fixed = images[item:item + 1, 0]
                shape = fixed.shape[-2:]
                fixed_masks = {
                    organ: load_mask(opt.mask_root, patient, 0, slice_id, organ, shape)
                    for organ in ("heart", "liver")
                }
                for phase in range(1, 10):
                    moving = images[item:item + 1, phase]
                    seed = stable_seed("validation_noise", opt.seed, patient, slice_id, phase, 0)
                    shuffle_seed = stable_seed(
                        "validation_shuffle", opt.seed, patient, slice_id, phase, 0
                    )
                    output, cost_audit, encoder_audit, correspondence = anchor_train.forward_pair(
                        opt, model, stack, transform, moving, fixed, seed, shuffle_seed,
                        return_correspondence=True,
                    )
                    reverse, _, _ = anchor_train.forward_pair(
                        opt, model, stack, transform, fixed, moving,
                        stable_seed("validation_noise", opt.seed, patient, slice_id, 0, phase),
                        stable_seed("validation_shuffle", opt.seed, patient, slice_id, 0, phase),
                    )
                    displacement = output["displacement"]
                    base_displacement = output["base_displacement"]
                    warped = output["warped"]
                    _, base_warped = transform(
                        moving, base_displacement.permute(0, 2, 3, 1)
                    )
                    source_mask = body_mask(moving, opt.fg_thr)
                    target_mask = body_mask(fixed, opt.fg_thr)
                    _, sc, tc, sv, tv = inverse_consistency(
                        displacement, reverse["displacement"], source_mask, target_mask,
                        opt.closure_epsilon_px, overlap_aware=True, return_validity=True,
                    )
                    inverse_rms = .5 * (
                        field_rms_px(sc, mask=sv) + field_rms_px(tc, mask=tv)
                    )
                    foreground = body_mask(fixed, opt.fg_thr)
                    base_anchor = anchor_train.anchor_loss_native(
                        base_displacement, correspondence, foreground
                    )
                    final_anchor = anchor_train.anchor_loss_native(
                        displacement, correspondence, foreground
                    )
                    negative, folds, minimum = jacobian_values(displacement)[0]
                    base_negative, base_folds, base_minimum = jacobian_values(base_displacement)[0]
                    routing = output["routing_audit"]
                    row = {
                        "patient": patient, "slice_id": slice_id, "phase": phase,
                        "foreground_ncc": float(1 - ncc_loss(fixed, warped, mask=foreground).item()),
                        "foreground_mse": float(masked_mse(warped, fixed, foreground).item()),
                        "foreground_ncc_before": float(1 - ncc_loss(fixed, moving, mask=foreground).item()),
                        "foreground_mse_before": float(masked_mse(moving, fixed, foreground).item()),
                        "base_foreground_ncc": float(1 - ncc_loss(fixed, base_warped, mask=foreground).item()),
                        "base_foreground_mse": float(masked_mse(base_warped, fixed, foreground).item()),
                        "inverse_rms_px": inverse_rms,
                        "neg_ratio": negative, "folds": folds, "min_jac": minimum,
                        "oob_ratio": oob_ratio(displacement),
                        "base_neg_ratio": base_negative, "base_folds": base_folds,
                        "base_min_jac": base_minimum, "base_oob_ratio": oob_ratio(base_displacement),
                        "base_anchor_epe_px": float(base_anchor["loss"]),
                        "final_anchor_epe_px": float(final_anchor["loss"]),
                        "base_final_gap_rms_px": field_rms_px(
                            output["correction_velocity"]
                        ),
                        "router_entropy": float(routing["router_entropy"]),
                        "router_max_probability": float(routing["router_max_probability"]),
                        "router_spatial_std": float(routing["router_spatial_std"]),
                        "router_tv": float(routing["router_tv"]),
                        "state_router_entropy": float(routing["state_router_entropy"]),
                        "state_router_max_probability": float(routing["state_router_max_probability"]),
                        "state_router_spatial_std": float(routing["state_router_spatial_std"]),
                        "state_router_tv": float(routing["state_router_tv"]),
                        "final_vs_state_router_l1": float(routing["final_vs_state_router_l1"]),
                        "candidate_delta_logit_rms": float(routing["candidate_delta_logit_rms"]),
                        "candidate_delta_logit_abs_mean": float(routing["candidate_delta_logit_abs_mean"]),
                        "candidate_delta_logit_max_abs": float(routing["candidate_delta_logit_max_abs"]),
                        "candidate_state_projection_rms": float(routing["candidate_state_projection_rms"]),
                        "candidate_proposal_projection_rms": float(routing["candidate_proposal_projection_rms"]),
                        "candidate_interaction_feature_rms": float(routing["candidate_interaction_feature_rms"]),
                        "correction_velocity_rms_norm": float(routing["correction_velocity_rms"]),
                        "correction_to_base_rms_ratio": float(routing["correction_to_base_rms_ratio"]),
                        "velocity_near_limit_fraction": float(routing["velocity_near_limit_fraction"]),
                        "cc_message_norm": float(encoder_audit["message_norm"]),
                        "cc_global_skip_norm": float(encoder_audit["global_skip_norm"]),
                        "cc_latent_skip_norm": float(encoder_audit["latent_skip_norm"]),
                        "old_lwca_called": float(encoder_audit["old_lwca_called"]),
                    }
                    for k, value in enumerate(routing["router_usage"]):
                        row[f"expert_usage_{k}"] = float(value)
                    for k, value in enumerate(routing["state_router_usage"]):
                        row[f"state_expert_usage_{k}"] = float(value)
                    if cost_audit:
                        row["anchor_entropy"] = float(cost_audit["anchor_entropy"])
                        row["refine_entropy"] = float(cost_audit["refine_entropy"])
                        row["fine_entropy"] = float(cost_audit["fine_entropy"])
                    for organ in ("heart", "liver"):
                        moving_mask = load_mask(
                            opt.mask_root, patient, phase, slice_id, organ, shape
                        )
                        final_mask = warp_binary_mask(moving_mask, displacement, transform)
                        base_mask = warp_binary_mask(moving_mask, base_displacement, transform)
                        final_metrics = anatomy_metrics(final_mask, fixed_masks[organ])
                        base_metrics = anatomy_metrics(base_mask, fixed_masks[organ])
                        before = anatomy_metrics(moving_mask, fixed_masks[organ])
                        row.update({f"{organ}_{k}": v for k, v in final_metrics.items()})
                        row.update({f"base_{organ}_{k}": v for k, v in base_metrics.items()})
                        row.update({f"{organ}_{k}_before": v for k, v in before.items()})
                        ncc, mse = masked_similarity(fixed, warped, fixed_masks[organ])
                        bncc, bmse = masked_similarity(fixed, base_warped, fixed_masks[organ])
                        ncc0, mse0 = masked_similarity(fixed, moving, fixed_masks[organ])
                        row.update({
                            f"{organ}_ncc": ncc, f"{organ}_mse": mse,
                            f"base_{organ}_ncc": bncc, f"base_{organ}_mse": bmse,
                            f"{organ}_ncc_before": ncc0, f"{organ}_mse_before": mse0,
                            f"{organ}_dice_gain": final_metrics["dice"] - before["dice"],
                            f"base_{organ}_dice_gain": base_metrics["dice"] - before["dice"],
                        })
                    row["foreground_ncc_gain"] = row["foreground_ncc"] - row["foreground_ncc_before"]
                    rows.append(row)

    overall = summarize(rows)
    # `summarize` historically knows the canonical final metrics; explicitly add
    # new mechanism metrics so their meaning cannot depend on helper internals.
    for key in (
        "base_heart_dice", "base_heart_assd_px", "base_heart_hd95_px",
        "base_liver_dice", "base_anchor_epe_px", "final_anchor_epe_px",
        "base_final_gap_rms_px", "router_entropy", "router_max_probability",
        "router_spatial_std", "router_tv", "state_router_entropy",
        "state_router_max_probability", "state_router_spatial_std", "state_router_tv",
        "final_vs_state_router_l1", "candidate_delta_logit_rms",
        "candidate_delta_logit_abs_mean", "candidate_delta_logit_max_abs",
        "candidate_state_projection_rms", "candidate_proposal_projection_rms",
        "candidate_interaction_feature_rms", "correction_velocity_rms_norm",
        "correction_to_base_rms_ratio", "velocity_near_limit_fraction",
        "base_neg_ratio", "base_min_jac", "base_oob_ratio",
    ):
        values = [float(r[key]) for r in rows if np.isfinite(float(r[key]))]
        overall[key] = float(np.mean(values)) if values else float("nan")
    for k in range(opt.expert_count):
        overall[f"expert_usage_{k}"] = float(np.mean([r[f"expert_usage_{k}"] for r in rows]))
        overall[f"state_expert_usage_{k}"] = float(
            np.mean([r[f"state_expert_usage_{k}"] for r in rows])
        )

    motion_threshold = float(np.quantile(
        [row["heart_centroid_px_before"] for row in rows], .75
    ))
    large_rows = [r for r in rows if r["heart_centroid_px_before"] >= motion_threshold]
    large_summary = summarize(large_rows)
    for key, value in large_summary.items():
        overall[f"large_motion_{key}"] = value
    for key in (
        "base_heart_dice", "base_heart_assd_px", "base_heart_hd95_px",
        "base_anchor_epe_px", "final_anchor_epe_px", "base_final_gap_rms_px",
        "router_entropy", "router_max_probability", "router_spatial_std",
        "router_tv", "state_router_entropy", "state_router_max_probability",
        "state_router_spatial_std", "state_router_tv", "final_vs_state_router_l1",
        "candidate_delta_logit_rms", "candidate_delta_logit_abs_mean",
        "candidate_delta_logit_max_abs", "candidate_state_projection_rms",
        "candidate_proposal_projection_rms", "candidate_interaction_feature_rms",
        "correction_velocity_rms_norm", "correction_to_base_rms_ratio",
        "base_neg_ratio", "base_min_jac",
    ):
        vals = [float(r[key]) for r in large_rows if np.isfinite(float(r[key]))]
        overall[f"large_motion_{key}"] = float(np.mean(vals)) if vals else float("nan")
    for k in range(opt.expert_count):
        overall[f"large_motion_expert_usage_{k}"] = float(
            np.mean([r[f"expert_usage_{k}"] for r in large_rows])
        )
        overall[f"large_motion_state_expert_usage_{k}"] = float(
            np.mean([r[f"state_expert_usage_{k}"] for r in large_rows])
        )
    overall["large_motion_definition"] = "top quartile of unregistered heart centroid distance"
    overall["large_motion_threshold_centroid_px"] = motion_threshold
    overall.update({"step": step, "method": opt.method, "graph_mode": opt.graph_mode})
    model.train()
    return overall, rows



def load_strong_validation_at_step(opt, step):
    path = Path(opt.strong_validation_dir) / f"validation_step_{int(step):06d}.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    summary = payload.get("summary", payload)
    if int(summary.get("step", step)) != int(step):
        raise RuntimeError(f"Strong synchronized validation step mismatch: {path}")
    return {
        "path": str(path.resolve()),
        "sha256": sha256(path),
        "heart_dice": float(summary["heart_dice"]),
        "large_motion_heart_dice": float(summary["large_motion_heart_dice"]),
    }

def load_v1_validation_at_step(opt, step):
    path = Path(opt.v1_validation_dir) / f"validation_step_{int(step):06d}.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    summary = payload.get("summary", payload)
    if int(summary.get("step", step)) != int(step):
        raise RuntimeError(f"V1 synchronized validation step mismatch: {path}")
    return {
        "path": str(path.resolve()),
        "sha256": sha256(path),
        "heart_dice": float(summary["heart_dice"]),
        "large_motion_heart_dice": float(summary["large_motion_heart_dice"]),
        "router_entropy": float(summary.get("router_entropy", float("nan"))),
        "router_spatial_std": float(summary.get("router_spatial_std", float("nan"))),
    }


def verify_proxy_alignment_diagnostic(opt):
    path = Path(opt.proxy_alignment_summary)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("version") != "XCATV2_1ProxyGradientAlignmentAuditV1.0":
        raise RuntimeError("proxy-gradient alignment diagnostic version mismatch")
    if payload.get("patient4_read") is not False:
        raise RuntimeError("proxy-gradient alignment diagnostic violated patient4 lock")
    protocol = payload.get("protocol") or {}
    if protocol.get("registration_training_performed") is not False:
        raise RuntimeError("proxy-gradient diagnostic must be frozen/no-training")
    if protocol.get("registration_weights_updated") is not False:
        raise RuntimeError("proxy-gradient diagnostic unexpectedly updated registration weights")
    lm = protocol.get("large_motion_definition") or {}
    if abs(float(lm.get("locked_threshold_px", -1.0)) - 21.540577046975454) > 1e-12:
        raise RuntimeError("proxy-gradient large-motion threshold mismatch")
    if int(lm.get("expected_pairs", -1)) != 43:
        raise RuntimeError("proxy-gradient large-motion pair-count contract mismatch")
    definition = (protocol.get("proxy_definitions") or {}).get("ms_ngf") or {}
    if tuple(int(scale) for scale in definition.get("scales", [])) != (1, 2, 4):
        raise RuntimeError("proxy-gradient MS-NGF scales mismatch")
    if abs(float(definition.get("eta", -1.0)) - 0.01) > 1e-12:
        raise RuntimeError("proxy-gradient MS-NGF eta mismatch")
    summary = payload.get("summary") or {}
    evidence = {}
    for checkpoint_step in (1000, 2500, 4000, 5000):
        step_table = summary.get(str(checkpoint_step)) or {}
        for subset in ("overall", "large_motion"):
            stats = (((step_table.get(subset) or {}).get("ms_ngf") or {})
                     .get("global_cosine_minus_ncc") or {})
            low = float(stats.get("ci_low", float("nan")))
            mean = float(stats.get("mean", float("nan")))
            high = float(stats.get("ci_high", float("nan")))
            if not (np.isfinite(low) and np.isfinite(mean) and np.isfinite(high)):
                raise RuntimeError(
                    f"missing proxy-gradient evidence for step={checkpoint_step}, subset={subset}"
                )
            if low <= 0.0:
                raise RuntimeError(
                    f"MS-NGF no longer beats NCC with positive 95% CI at "
                    f"step={checkpoint_step}, subset={subset}: mean={mean}, ci=[{low},{high}]"
                )
            evidence[f"{checkpoint_step}/{subset}"] = {
                "mean": mean, "ci_low": low, "ci_high": high
            }
    return {
        "path": str(path.resolve()),
        "sha256": sha256(path),
        "version": payload["version"],
        "patient4_read": False,
        "ms_ngf_definition": definition,
        "ms_ngf_minus_ncc_evidence": evidence,
    }


def checkpoint_payload(opt, model, optimizer, step, validation, best, stale, references):
    return {
        "version": OBJECTIVE_EXPERIMENT_VERSION,
        "model_version": MODEL_EXPERIMENT_VERSION,
        "objective_intervention": "exact_multiscale_ngf_scales_1_2_4_eta_0.01",
        "parent_v21_training_source_sha256": EXPECTED_V21_TRAIN_SOURCE_SHA256,
        "proxy_common_source_sha256": EXPECTED_PROXY_COMMON_SOURCE_SHA256,
        "method": opt.method,
        "graph_mode": opt.graph_mode,
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "validation": validation,
        "best_heart_dice": best,
        "stale_validations": stale,
        "ldm_sha256": sha256(opt.ldm_ckpt),
        "parent_descriptor_sha256": sha256(opt.parent_descriptor_ckpt),
        "descriptor_kill_sha256": sha256(opt.descriptor_kill_ckpt),
        "initial_checkpoint_sha256": sha256(opt.initial_checkpoint),
        "strong_reference_sha256": references["strong"]["sha256"],
        "v1_reference_sha256": references["v1"]["sha256"],
        "nested_interaction_audit_sha256": references["diagnostic"]["sha256"],
        "proxy_alignment_diagnostic_sha256": references["proxy_alignment"]["sha256"],
        "split": {key: list(value) for key, value in SPLITS.items()},
        "options": vars(opt),
    }


def main():
    opt = options()
    if opt.descriptor_method != "continued_control":
        raise RuntimeError("formal V2.1 is locked to continued_control descriptor")
    if opt.bs != 1:
        raise RuntimeError("formal protocol requires bs=1")
    if abs(opt.base_anchor_multiplier - 2.0) > 1e-12:
        raise RuntimeError("V2.1 base_anchor_multiplier is locked at 2.0 (same as V1)")
    if opt.expert_count != 4 or opt.router_cell_size_px != 32:
        raise RuntimeError("V2.1 primary architecture is fixed to K=4 and 32px router cells")
    if opt.correction_channels != 64 or opt.router_hidden != 32:
        raise RuntimeError("V2.1 must preserve V1 correction/router widths 64/32")
    if opt.candidate_rank != 8:
        raise RuntimeError("V2.1 candidate_rank is pre-registered at 8 from the nested audit")
    if opt.loss_type != "ncc":
        raise RuntimeError("MS-NGF objective experiment is locked to the V2.1 NCC base objective")
    if not np.isfinite(opt.geo_w) or opt.geo_w <= 0.0:
        raise RuntimeError("geo_w must be finite and > 0")
    if tuple(int(s) for s in opt.ngf_scales) != (1, 2, 4):
        raise RuntimeError("MS-NGF scales are locked to diagnostic contract (1,2,4)")
    if abs(float(opt.ngf_eta) - 0.01) > 1e-12:
        raise RuntimeError("MS-NGF eta is locked to diagnostic contract 0.01")
    assert_split(TRAIN_PATIENTS, "train")
    assert_split(VAL_PATIENTS, "val")
    if tuple(LOCKED_TEST_PATIENTS) != (4,):
        raise RuntimeError("patient4 lock contract changed")

    paths = module_paths()
    print("[Runtime module paths]", json.dumps(paths, indent=2))
    v1_source_contract = verify_v1_source_contract()
    objective_source_contract = verify_objective_source_contract()
    strong_reference = verify_strong_reference(opt)
    anchor1_reference = verify_anchor1_reference(opt)
    v1_reference = verify_v1_reference(opt)
    diagnostic_reference = verify_nested_interaction_audit(opt)
    proxy_alignment_reference = verify_proxy_alignment_diagnostic(opt)

    seed_everything(opt.seed)
    rng = random.Random(opt.data_seed)
    save = Path(opt.save_root) / opt.method
    if save.exists() and any(save.glob("step_*.pth")):
        raise RuntimeError(f"refuse existing trained directory: {save}")
    save.mkdir(parents=True, exist_ok=True)

    train_loader = Data.DataLoader(
        XCATGraphSequenceDataset(opt.data_root, "train", flip=True),
        batch_size=opt.bs, shuffle=True, num_workers=opt.num_workers,
        collate_fn=collate_sequences,
        generator=torch.Generator().manual_seed(opt.data_seed),
    )
    val_loader = Data.DataLoader(
        XCATGraphSequenceDataset(opt.data_root, "val", flip=False),
        batch_size=1, shuffle=False, num_workers=opt.num_workers,
        collate_fn=collate_sequences,
    )
    iterator = iter(train_loader)

    ldm = load_ldm(opt.ldm_config, opt.ldm_ckpt)
    anchor_train.freeze(ldm)
    stack = anchor_train.FrozenDescriptorStack(
        ldm, opt.parent_descriptor_ckpt, opt.descriptor_kill_ckpt,
        opt.descriptor_audit_summary, opt.descriptor_method, torch.device("cuda")
    )
    model = make_model(opt, stack).cuda()
    initial = torch.load(opt.initial_checkpoint, map_location="cpu")
    expected_initial = {
        "seed": opt.seed,
        "fine_channels": stack.fine_channels,
        "integration_steps": opt.integration_steps,
        "velocity_limit": opt.velocity_limit,
        "parent_descriptor_sha256": sha256(opt.parent_descriptor_ckpt),
        "pair_score_channels": 256,
        "finest_query_source": "explicit_fixed_raw_ldm_plus_pair_swin_context",
        "context_query_zero_initialized": True,
        "training_origin": "random_step0_no_registration_continuation",
        "finest_kv_source": "explicit_moving_raw_ldm_at_correspondence_candidates",
        "pair_ldm_finest_bypass": False,
    }
    for key, wanted in expected_initial.items():
        if initial.get(key) != wanted:
            raise RuntimeError(f"shared initial {key} mismatch: {initial.get(key)} != {wanted}")
    init_audit = load_shared_initialization(model, initial)

    transform = SpatialTransform().cuda().eval()
    anchor_train.freeze(transform)
    latent_mse = MSE().loss

    # Exact Anchor1 calibration reproduction; correction is zero at step0, so
    # final==base and this must reproduce the historical calibration exactly.
    computed_anchor1_weight, computed_calibration = anchor_train.calibrate_anchor_weight(
        opt, model, stack, transform, ldm, latent_mse, train_loader
    )
    stored_calibration = json.loads(Path(opt.anchor1_calibration).read_text(encoding="utf-8"))
    stored_anchor1_weight = float(stored_calibration["anchor_weight_max"])
    rel_error = abs(computed_anchor1_weight - stored_anchor1_weight) / max(
        abs(stored_anchor1_weight), 1e-12
    )
    if rel_error > 1e-5:
        raise RuntimeError(
            f"Anchor1 calibration reproduction failed: computed={computed_anchor1_weight}, "
            f"stored={stored_anchor1_weight}, rel={rel_error}"
        )
    base_anchor_weight_max = stored_anchor1_weight * opt.base_anchor_multiplier

    # Full step0 validation. New correction head is zero initialized, therefore
    # final and base anatomy must be exactly identical at this point.
    preflight, preflight_rows = validate(opt, model, stack, transform, val_loader, step=0)
    if len(preflight_rows) != 171:
        raise RuntimeError("validation preflight must contain 171 patient2 pairs")
    max_step0_base_final_dice = max(
        abs(float(r["heart_dice"]) - float(r["base_heart_dice"]))
        for r in preflight_rows
    )
    max_step0_base_final_disp = max(
        abs(float(r["base_final_gap_rms_px"])) for r in preflight_rows
    )
    max_step0_final_vs_state_router_l1 = max(
        abs(float(r["final_vs_state_router_l1"])) for r in preflight_rows
    )
    max_step0_candidate_delta_logit = max(
        abs(float(r["candidate_delta_logit_max_abs"])) for r in preflight_rows
    )
    if (
        max_step0_base_final_dice > 1e-8
        or max_step0_base_final_disp > 1e-7
        or max_step0_final_vs_state_router_l1 > 1e-8
        or max_step0_candidate_delta_logit > 1e-8
    ):
        raise RuntimeError(
            "zero-init nested-router identity failed: "
            f"dice={max_step0_base_final_dice}, gap={max_step0_base_final_disp}, "
            f"router_l1={max_step0_final_vs_state_router_l1}, "
            f"delta_logit={max_step0_candidate_delta_logit}"
        )
    (save / "validation_preflight_step0.json").write_text(json.dumps({
        "status": "pass",
        "pairs": 171,
        "final_equals_base": True,
        "max_abs_heart_dice_difference": max_step0_base_final_dice,
        "max_base_final_gap_rms_px": max_step0_base_final_disp,
        "max_final_vs_state_router_l1": max_step0_final_vs_state_router_l1,
        "max_candidate_delta_logit_abs": max_step0_candidate_delta_logit,
        "summary": preflight,
        "per_pair": preflight_rows,
    }, indent=2), encoding="utf-8")
    print("[Validation preflight PASS]", {
        "heart_dice": preflight["heart_dice"],
        "base_heart_dice": preflight["base_heart_dice"],
        "router_entropy": preflight["router_entropy"],
        "state_router_entropy": preflight["state_router_entropy"],
        "final_vs_state_router_l1": preflight["final_vs_state_router_l1"],
        "candidate_delta_logit_rms": preflight["candidate_delta_logit_rms"],
        "base_final_gap_rms_px": preflight["base_final_gap_rms_px"],
    })

    # Reset historical tensors after calibration/preflight. New tensors have not
    # been updated because no optimizer existed yet.
    load_shared_initialization(model, initial)
    seed_everything(opt.seed)
    rng = random.Random(opt.data_seed)
    train_loader = Data.DataLoader(
        XCATGraphSequenceDataset(opt.data_root, "train", flip=True),
        batch_size=opt.bs, shuffle=True, num_workers=opt.num_workers,
        collate_fn=collate_sequences,
        generator=torch.Generator().manual_seed(opt.data_seed),
    )
    iterator = iter(train_loader)
    optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr)

    protocol = {
        "version": OBJECTIVE_EXPERIMENT_VERSION,
        "scientific_hypothesis": (
            "Frozen V2.1 proxy-gradient alignment diagnostics showed that exact multi-scale NGF "
            "at scales {1,2,4}, eta=0.01 gives a consistently more Heart-anatomy-aligned learned-"
            "router gradient than the existing NCC objective, overall and in large-motion pairs. "
            "Keep the complete V2.1 architecture/protocol unchanged and add only this mask-free "
            "MS-NGF term to test whether the alignment advantage converts to endpoint Heart Dice."
        ),
        "method": opt.method,
        "graph_mode": opt.graph_mode,
        "graph": graph_audit()[opt.graph_mode],
        "split": {k: list(v) for k, v in SPLITS.items()},
        "patient4_locked": True,
        "training_objective_intervention": {
            "single_new_term": "MS-NGF(final warped source, fixed target, fixed-derived body mask)",
            "weight": float(opt.geo_w),
            "scales": [int(s) for s in opt.ngf_scales],
            "eta": float(opt.ngf_eta),
            "sign_invariant": True,
            "scale_reduction": "equal-weight mean",
            "anatomy_masks_used": False,
            "proxy_implementation_sha256": EXPECTED_PROXY_COMMON_SOURCE_SHA256,
            "formula": "L_total_new = L_total_V2.1 + geo_w * mean_pair(L_MS_NGF)",
        },
        "unchanged_components": [
            "frozen PET-LDM", "frozen continued_control descriptor",
            "V2 cross-scale correspondence", "V2 finest CC-LWCA1",
            "LWSA/Swin", "lwca2/3/4", "decoder up0/up1/up2/up3",
            "V1 Strong-dose base descriptor anchor",
            "V2.1 NCC/latent/smooth/inverse/base-anchor objective retained verbatim",
            "V1 correction stem and four 3x3 experts",
            "V1 state-only router_context/router_body/router_logits",
            "V1 correction_flow_head and bounded residual SVF",
            "original ScalingAndSquaring integrator",
        ],
        "changed_motion_decision_stage": {
            "base": "original V2 reg_head -> bounded base SVF",
            "base_anchor": "descriptor Expected EPE on Exp(v_base), Strong 2x dose",
            "correction_repr": f"32ch decoder feature -> {opt.correction_channels}ch representation",
            "state_router": (
                f"unchanged V1 {opt.expert_count}-expert state-only soft router on "
                f"~{opt.router_cell_size_px}px cells"
            ),
            "candidate_proposal": (
                "raw 64D expert output average-pooled to router grid and centered across experts"
            ),
            "candidate_interaction": (
                f"learned {opt.router_hidden}D state -> {opt.candidate_rank}D and "
                f"64D centered proposal -> {opt.candidate_rank}D; shared feature is "
                f"[proposal, vec(state outer proposal)] with "
                f"{opt.candidate_rank + opt.candidate_rank ** 2} channels"
            ),
            "candidate_residual": (
                "shared 1x1 scalar scorer per expert; expert-centered delta logits; "
                "z_final = z_state + delta_z"
            ),
            "final": "same V1 expert mixing -> correction head -> bounded residual SVF",
        },
        "zero_init_identity": True,
        "candidate_residual_is_strict_nested_extension_of_v1": True,
        "step0_final_router_equals_v1_state_router": True,
        "step0_network_function_equals_original_v21": True,
        "step1_gradient_difference_is_intentional_objective_effect": True,
        "gradient_bootstrap_note": (
            "Architecture and step0 network function are identical to original V2.1. The added "
            "MS-NGF loss intentionally changes optimization gradients from step1 onward; this is "
            "the sole scientific intervention. Candidate-router zero-init semantics remain unchanged."
        ),
        "router_balance_regularizer": 0.0,
        "anatomy_masks_used_in_training": False,
        "anatomy_masks_validation_judge_only": True,
        "base_anchor_weight_max": base_anchor_weight_max,
        "stored_anchor1_weight": stored_anchor1_weight,
        "base_anchor_multiplier": opt.base_anchor_multiplier,
        "anchor_calibration_reproduction_relative_error": rel_error,
        "anchor_calibration_audit": computed_calibration,
        "shared_initialization_audit": init_audit,
        "initial_checkpoint_sha256": sha256(opt.initial_checkpoint),
        "anchor1_reference": anchor1_reference,
        "strong_reference": strong_reference,
        "v1_rerun_reference": v1_reference,
        "nested_interaction_diagnostic_reference": diagnostic_reference,
        "proxy_gradient_alignment_reference": proxy_alignment_reference,
        "historical_v1_source_contract": v1_source_contract,
        "objective_source_contract": objective_source_contract,
        "runtime_module_paths": paths,
        "trainable_parameters_total": parameter_count(model),
        "trainable_parameters_correction_total": correction_parameter_count(model),
        "trainable_parameters_new_candidate_router": candidate_parameter_count(model),
        "trainable_parameters_historical_v1_correction": (
            correction_parameter_count(model) - candidate_parameter_count(model)
        ),
        "trainable_parameters_existing_v2_backbone": (
            parameter_count(model) - correction_parameter_count(model)
        ),
        "cc_lwca_trainable_parameters": v2_parameter_count(model.backbone.finest_fusion)
            - v2_parameter_count(model.backbone.finest_fusion.base_lwca),
        "model_seed": opt.seed,
        "data_seed": opt.data_seed,
        "run_mode": opt.run_mode,
        "validation_steps": [s for s in (1250, 2500, 3750, 5000, 6250, 7500, 8750, 10000) if s <= opt.max_steps],
        "primary_endpoint": "patient2 Heart Dice; large-motion Heart Dice secondary mechanism endpoint",
        "options": vars(opt),
    }
    (save / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    start_step, best, stale = 1, -float("inf"), 0
    stop_reason = "maximum_steps"
    references = {
        "strong": strong_reference,
        "anchor1": anchor1_reference,
        "v1": v1_reference,
        "diagnostic": diagnostic_reference,
        "proxy_alignment": proxy_alignment_reference,
    }

    for step in range(start_step, opt.max_steps + 1):
        batch, iterator = next_batch(iterator, train_loader)
        images = batch[0].cuda().float()
        patient, slice_id = int(batch[1][0]), int(batch[2][0])
        pairs = sampled_directed_pairs(opt.graph_mode, rng)
        optimizer.zero_grad(set_to_none=True)

        losses, metrics, outputs = [], [], []
        source_masks, target_masks = [], []
        cost_audits, encoder_audits = [], []
        base_anchor_audits, final_anchor_audits = [], []
        ms_ngf_losses = []

        for pair_index, (source_phase, target_phase) in enumerate(pairs):
            source, target = images[:, source_phase], images[:, target_phase]
            foreground = body_mask(target, opt.fg_thr)
            output, cost_audit, encoder_audit, correspondence = anchor_train.forward_pair(
                opt, model, stack, transform, source, target,
                stable_seed(
                    "train_noise", opt.seed, step, patient, slice_id,
                    source_phase, target_phase, pair_index,
                ),
                stable_seed(
                    "train_shuffle", opt.seed, step, patient, slice_id,
                    source_phase, target_phase, pair_index,
                ),
                return_correspondence=True,
            )
            target_latent = ldm.get_first_stage_encoding(
                ldm.encode_first_stage(target)
            ).detach()
            final_loss, values = base_loss(
                opt, output, target, foreground, ldm, target_latent, latent_mse
            )
            losses.append(final_loss)
            ms_ngf = multiscale_ngf_loss(
                target, output["warped"], foreground,
                scales=tuple(opt.ngf_scales), eta=opt.ngf_eta,
            )
            if not torch.isfinite(ms_ngf):
                raise FloatingPointError(
                    f"nonfinite MS-NGF at step={step}, patient={patient}, slice={slice_id}, "
                    f"pair=({source_phase},{target_phase})"
                )
            ms_ngf_losses.append(ms_ngf)
            metrics.append(values)
            outputs.append(output)
            source_masks.append(body_mask(source, opt.fg_thr))
            target_masks.append(foreground)
            cost_audits.append(cost_audit)
            encoder_audits.append(encoder_audit)
            base_anchor_audits.append(anchor_train.anchor_loss_native(
                output["base_displacement"], correspondence, foreground,
                target_mode="correct",
            ))
            final_anchor_audits.append(anchor_train.anchor_loss_native(
                output["displacement"], correspondence, foreground,
                target_mode="correct",
            ))

        inverse = losses[0].new_zeros(())
        inverse_rms = 0.0
        if opt.graph_mode != "reference_only":
            terms, rms_values = [], []
            for index in (0, 2):
                term, sc, tc, sv, tv = inverse_consistency(
                    outputs[index]["displacement"], outputs[index + 1]["displacement"],
                    source_masks[index], target_masks[index], opt.closure_epsilon_px,
                    overlap_aware=True, return_validity=True,
                )
                terms.append(term)
                rms_values.append(.5 * (
                    field_rms_px(sc, mask=sv) + field_rms_px(tc, mask=tv)
                ))
            inverse = torch.stack(terms).mean()
            inverse_rms = float(np.mean(rms_values))

        final_registration = torch.stack(losses).mean()
        total = final_registration
        if opt.graph_mode != "reference_only":
            total = total + opt.inverse_w * inverse
        base_anchor_mean = torch.stack([
            a["loss"] for a in base_anchor_audits
        ]).mean()
        final_anchor_mean = torch.stack([
            a["loss"] for a in final_anchor_audits
        ]).mean()
        anchor_weight = base_anchor_weight_max * min(
            float(step) / float(opt.anchor_warmup_steps), 1.0
        )
        total = total + anchor_weight * base_anchor_mean
        v21_total_before_geo = total
        ms_ngf_mean = torch.stack(ms_ngf_losses).mean()
        ms_ngf_weighted = float(opt.geo_w) * ms_ngf_mean
        total = v21_total_before_geo + ms_ngf_weighted
        if not torch.isfinite(total):
            raise FloatingPointError(f"nonfinite total objective at step {step}")

        total.backward()
        op = model.adaptive_correction
        candidate_score_grad_norm = _raw_grad_norm(op.candidate_shared_score.parameters())
        candidate_projection_grad_norm = _raw_grad_norm(
            list(op.candidate_state_projection.parameters())
            + list(op.candidate_proposal_projection.parameters())
        )
        state_router_grad_norm = _raw_grad_norm(
            list(op.router_context.parameters())
            + list(op.router_body.parameters())
            + list(op.router_logits.parameters())
        )
        expert_grad_norm = _raw_grad_norm(op.experts.parameters())
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), opt.grad_clip)
        if not torch.isfinite(gradient):
            raise FloatingPointError(f"nonfinite gradient at step {step}")
        optimizer.step()

        if step == 1 or step % opt.log_interval == 0:
            usage = _usage_mean(outputs)
            state_usage = _state_usage_mean(outputs)
            record = {
                "step": step,
                "method": opt.method,
                "loss": float(total.detach()),
                "v21_total_before_ms_ngf": float(v21_total_before_geo.detach()),
                "ms_ngf_loss": float(ms_ngf_mean.detach()),
                "ms_ngf_weight": float(opt.geo_w),
                "ms_ngf_weighted": float(ms_ngf_weighted.detach()),
                "ms_ngf_fraction_of_abs_v21_total": float(
                    ms_ngf_weighted.detach().abs()
                    / v21_total_before_geo.detach().abs().clamp_min(1e-12)
                ),
                "final_registration_loss_before_base_anchor": float(
                    (v21_total_before_geo - anchor_weight * base_anchor_mean).detach()
                ),
                "base_anchor_weight": anchor_weight,
                "base_anchor_weight_max": base_anchor_weight_max,
                "base_anchor_epe_px": float(base_anchor_mean.detach()),
                "final_anchor_epe_px_audit_only": float(final_anchor_mean.detach()),
                "base_anchor_weighted": float((anchor_weight * base_anchor_mean).detach()),
                "image_loss": float(torch.stack([m["image"] for m in metrics]).mean()),
                "latent_loss": float(torch.stack([m["latent"] for m in metrics]).mean()),
                "velocity_smooth_final": float(torch.stack([m["smooth"] for m in metrics]).mean()),
                "inverse_loss": float(inverse.detach()),
                "inverse_rms_px": inverse_rms,
                "base_final_gap_rms_px": float(np.mean([
                    field_rms_px(o["correction_velocity"]) for o in outputs
                ])),
                "router_entropy": float(_mean_audit(outputs, "router_entropy")),
                "router_max_probability": float(_mean_audit(outputs, "router_max_probability")),
                "router_spatial_std": float(_mean_audit(outputs, "router_spatial_std")),
                "router_tv": float(_mean_audit(outputs, "router_tv")),
                "state_router_entropy": float(_mean_audit(outputs, "state_router_entropy")),
                "state_router_max_probability": float(_mean_audit(outputs, "state_router_max_probability")),
                "state_router_spatial_std": float(_mean_audit(outputs, "state_router_spatial_std")),
                "state_router_tv": float(_mean_audit(outputs, "state_router_tv")),
                "final_vs_state_router_l1": float(_mean_audit(outputs, "final_vs_state_router_l1")),
                "candidate_delta_logit_rms": float(_mean_audit(outputs, "candidate_delta_logit_rms")),
                "candidate_delta_logit_abs_mean": float(_mean_audit(outputs, "candidate_delta_logit_abs_mean")),
                "candidate_delta_logit_max_abs": float(_mean_audit(outputs, "candidate_delta_logit_max_abs")),
                "candidate_state_projection_rms": float(_mean_audit(outputs, "candidate_state_projection_rms")),
                "candidate_proposal_projection_rms": float(_mean_audit(outputs, "candidate_proposal_projection_rms")),
                "candidate_interaction_feature_rms": float(_mean_audit(outputs, "candidate_interaction_feature_rms")),
                "candidate_score_grad_norm_raw": candidate_score_grad_norm,
                "candidate_projection_grad_norm_raw": candidate_projection_grad_norm,
                "state_router_grad_norm_raw": state_router_grad_norm,
                "expert_grad_norm_raw": expert_grad_norm,
                "correction_control_rms": float(_mean_audit(outputs, "correction_control_rms")),
                "correction_velocity_rms_norm": float(_mean_audit(outputs, "correction_velocity_rms")),
                "correction_to_base_rms_ratio": float(_mean_audit(outputs, "correction_to_base_rms_ratio")),
                "velocity_near_limit_fraction": float(_mean_audit(outputs, "velocity_near_limit_fraction")),
                "cc_message_norm": float(torch.stack([
                    a["message_norm"] for a in encoder_audits
                ]).mean()),
                "cc_global_skip_norm": float(torch.stack([
                    a["global_skip_norm"] for a in encoder_audits
                ]).mean()),
                "cc_latent_skip_norm": float(torch.stack([
                    a["latent_skip_norm"] for a in encoder_audits
                ]).mean()),
                "old_lwca_called": float(torch.stack([
                    a["old_lwca_called"] for a in encoder_audits
                ]).mean()),
                "gradient_norm": float(gradient),
                "edges": str(pairs),
            }
            for k in range(opt.expert_count):
                record[f"expert_usage_{k}"] = float(usage[k])
                record[f"state_expert_usage_{k}"] = float(state_usage[k])
            append_csv(save / "train_log.csv", record)
            print(record)

        validation = None
        if step % opt.validation_interval == 0 or step == opt.max_steps:
            validation, rows = validate(opt, model, stack, transform, val_loader, step)
            score = float(validation["heart_dice"])
            improved = score > best + opt.early_stop_min_delta
            if improved:
                best, stale = score, 0
            else:
                stale += 1
            synchronized_strong = load_strong_validation_at_step(opt, step)
            synchronized_v1 = load_v1_validation_at_step(opt, step)
            validation.update({
                "selection_score": score,
                "best_selection_score": best,
                "stale_validations": stale,
                "selection_improved": improved,
                "gain_final_vs_base_heart_dice": (
                    float(validation["heart_dice"]) - float(validation["base_heart_dice"])
                ),
                "strong_synchronized_reference": synchronized_strong,
                "v1_synchronized_reference": synchronized_v1,
                "gain_final_vs_v1_synchronized": (
                    None if synchronized_v1 is None else
                    float(validation["heart_dice"]) - synchronized_v1["heart_dice"]
                ),
                "large_motion_gain_final_vs_v1_synchronized": (
                    None if synchronized_v1 is None else
                    float(validation["large_motion_heart_dice"])
                    - synchronized_v1["large_motion_heart_dice"]
                ),
                "gain_final_vs_strong_synchronized": (
                    None if synchronized_strong is None else
                    float(validation["heart_dice"]) - synchronized_strong["heart_dice"]
                ),
                "large_motion_gain_final_vs_strong_synchronized": (
                    None if synchronized_strong is None else
                    float(validation["large_motion_heart_dice"])
                    - synchronized_strong["large_motion_heart_dice"]
                ),
            })
            append_csv(save / "validation_log.csv", validation)
            (save / f"validation_step_{step:06d}.json").write_text(json.dumps({
                "summary": validation,
                "by_phase": summarize_by_phase(rows),
                "per_pair": rows,
            }, indent=2), encoding="utf-8")
            print("[Validation]", validation)
            if improved:
                torch.save(
                    checkpoint_payload(
                        opt, model, optimizer, step, validation, best, stale, references
                    ),
                    save / "best_val_heart.pth",
                )

        if step % opt.checkpoint_interval == 0 or step == opt.max_steps:
            torch.save(
                checkpoint_payload(
                    opt, model, optimizer, step, validation, best, stale, references
                ),
                save / f"step_{step:06d}.pth",
            )
        if (
            validation is not None and opt.early_stop_patience > 0
            and stale >= opt.early_stop_patience
        ):
            stop_reason = f"no_heart_dice_improvement_{stale}_validations"
            break

    (save / "training_complete.json").write_text(json.dumps({
        "version": OBJECTIVE_EXPERIMENT_VERSION,
        "method": opt.method,
        "stopped_step": step,
        "stop_reason": stop_reason,
        "best_heart_dice": best,
        "primary_checkpoint": "best_val_heart.pth",
        "geo_w": float(opt.geo_w),
        "ngf_scales": [int(s) for s in opt.ngf_scales],
        "ngf_eta": float(opt.ngf_eta),
    }, indent=2), encoding="utf-8")
    print("[Done]", save)


if __name__ == "__main__":
    main()
