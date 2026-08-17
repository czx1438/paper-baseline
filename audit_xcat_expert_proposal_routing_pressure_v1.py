#!/usr/bin/env python3
"""Zero-registration-training audit of candidate-expert routing observability.

Scientific question
-------------------
At the trained K=4 spatial router, do expert proposals contain mask-free
information that helps predict the *privileged anatomy-directed direction* in
which routing should change, beyond the current state-only router context?

The registration/LDM/descriptor weights are frozen.  Heart masks are loaded
only after the state, expert proposals, and learned routing for a pair have
been produced and detached.  Masks define a privileged diagnostic target:
negative gradient of soft Heart-Dice loss with respect to the low-grid router
logits.  No registration parameter is updated.

The audit has two complementary parts:
1) descriptive spatial statistics: expert proposal disagreement vs privileged
   routing-pressure magnitude;
2) a fixed-lambda LOSO diagnostic probe comparing state-only observability to
   candidate-aware observability [state, Y_k, Y_k-mean(Y)].

The second part is primary because raw disagreement-vs-gradient magnitude is
partly coupled by the mixture derivative and is not, by itself, sufficient
causal evidence for a candidate-aware router.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data as Data

import train_xcat_anchor_dose_shuffle_v1 as anchor_train
import train_xcat_spatial_adaptive_preserve_correct_v1 as spatial_train
from utils.utils import SpatialTransform
from xcat_anatomy_metrics_v1 import anatomy_metrics, warp_binary_mask
from xcat_cc_lwca_common_v1 import stable_seed
from xcat_geometry_descriptor_common_v1 import LOCKED_TEST_PATIENTS, VAL_PATIENTS, assert_split
from xcat_phase_graph_common_v1 import XCATGraphSequenceDataset, collate_sequences, load_mask
from xcat_registration_runtime_v1 import body_mask, load_ldm, seed_everything

from xcat_expert_proposal_routing_pressure_common_v1 import (
    average_pool_expert_features,
    average_pool_expert_vectors,
    centered_expert_utility,
    cluster_bootstrap_mean,
    expert_utility_metrics,
    feature_disagreement_map,
    native_vector_field,
    oof_loso_ridge_predictions,
    routing_pressure_from_logit_grad,
    soft_dice_loss,
    spearman,
    top_bottom_quartile_difference,
    top_quartile_pressure_capture,
    vector_disagreement_map,
)


VERSION = "XCATExpertProposalRoutingPressureAuditV1.0"
METHOD = "v2_swin_context_r1"
EXPECTED_CHECKPOINT_SHA256 = "23a788793a7d035da680a68f43a77ac2024ec55289f0d0c93dd7d7e9c46db9e6"
EXPECTED_MODEL_SOURCE_SHA256 = "64de29b9ccab86341b636a6e62b5044beca92d3ce781312460cf14debfb0486e"
EXPECTED_TRAIN_SOURCE_SHA256 = "faa9bd6443be2e38ecf0a1e7e5e5df6d1f24822058e12e5b2e95bbd796e62f35"
EXPECTED_ANCHOR_SOURCE_SHA256 = "028c4f8e70673a06a926c17963a7c84a4100be5e057cd342928c705c4e910b88"
EXPECTED_HEART_DICE = 0.6805043209397555
EXPECTED_LARGE_HEART_DICE = 0.6303198150591817
REPLAY_TOL = 2e-6
EXPECTED_TRAINING_SEED = 20260808
STATE_ONLY_LINEAR_COEFFICIENTS = 32 * 4
CANDIDATE_SHARED_LINEAR_COEFFICIENTS = 32 + 64 + 64


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def options():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--checkpoint",
        default="./logs/XCAT_SpatialAdaptivePreserveCorrectV1_Rerun5000/v2_swin_context_r1/step_005000.pth",
    )
    p.add_argument("--data_root", default="./xcat_data")
    p.add_argument("--mask_root", default="./ldm/data/coronal_slice_npz")
    p.add_argument("--ldm_config", default="./configs/latent-diffusion/xcat_no_motion.yaml")
    p.add_argument(
        "--ldm_ckpt",
        default="./logs/2026-07-10T23-15-21_xcat-ldm-block0135_vq23/checkpoints/last.ckpt",
    )
    p.add_argument(
        "--parent_descriptor_ckpt",
        default="./logs/XCAT_GeometryDescriptorStageA1V1_1/checkpoints/best_validation.pth",
    )
    p.add_argument(
        "--descriptor_kill_ckpt",
        default="./logs/XCAT_EquivariantCountDescriptorKillV1/checkpoints/best_candidate_validation.pth",
    )
    p.add_argument(
        "--descriptor_audit_summary",
        default="./logs/XCAT_EquivariantCountDescriptorKillV1/audit_fixed_step/summary.json",
    )
    p.add_argument(
        "--save_root",
        default="./logs/XCAT_ExpertProposalRoutingPressureAuditV1",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--ridge_lambda", type=float, default=1e-2)
    p.add_argument("--bootstrap_draws", type=int, default=4000)
    p.add_argument("--seed", type=int, default=20260808)
    p.add_argument("--body_low_occupancy_threshold", type=float, default=0.05)
    p.add_argument("--save_feature_npz", type=int, choices=(0, 1), default=1)
    return p.parse_args()


def file_contract():
    return {
        "TransModels/XCATSpatialAdaptivePreserveCorrectV1.py": EXPECTED_MODEL_SOURCE_SHA256,
        "train_xcat_spatial_adaptive_preserve_correct_v1.py": EXPECTED_TRAIN_SOURCE_SHA256,
        "train_xcat_anchor_dose_shuffle_v1.py": EXPECTED_ANCHOR_SOURCE_SHA256,
    }


def verify_source_contract():
    result = {}
    for path, expected in file_contract().items():
        if not Path(path).is_file():
            raise RuntimeError(f"missing required source: {path}")
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(
                f"source contract mismatch for {path}:\nexpected={expected}\nactual={actual}"
            )
        result[path] = actual
    return result


def runtime_module_paths():
    import TransModels.XCATSpatialAdaptivePreserveCorrectV1 as model_module
    import xcat_phase_graph_common_v1 as phase_common
    import xcat_registration_runtime_v1 as runtime
    modules = {
        "train_xcat_anchor_dose_shuffle_v1": anchor_train,
        "train_xcat_spatial_adaptive_preserve_correct_v1": spatial_train,
        "TransModels.XCATSpatialAdaptivePreserveCorrectV1": model_module,
        "xcat_phase_graph_common_v1": phase_common,
        "xcat_registration_runtime_v1": runtime,
    }
    return {k: str(Path(inspect.getfile(v)).resolve()) for k, v in modules.items()}




def ensure_bchw_mask(mask, device):
    if not torch.is_tensor(mask):
        mask = torch.as_tensor(mask)
    if mask.ndim == 2:
        mask = mask[None, None]
    elif mask.ndim == 3:
        mask = mask[:, None]
    elif mask.ndim != 4:
        raise RuntimeError(f"unexpected mask shape: {tuple(mask.shape)}")
    if mask.shape[0] != 1 or mask.shape[1] != 1:
        raise RuntimeError(f"audit expects single-channel batch-1 masks, got {tuple(mask.shape)}")
    return mask.to(device).float()

def build_runtime_options(args, checkpoint):
    saved = dict(checkpoint.get("options", {}))
    if not saved:
        raise RuntimeError("checkpoint has no saved options")
    saved.update({
        "data_root": args.data_root,
        "mask_root": args.mask_root,
        "ldm_config": args.ldm_config,
        "ldm_ckpt": args.ldm_ckpt,
        "parent_descriptor_ckpt": args.parent_descriptor_ckpt,
        "descriptor_kill_ckpt": args.descriptor_kill_ckpt,
        "descriptor_audit_summary": args.descriptor_audit_summary,
        "descriptor_method": "continued_control",
        "method": METHOD,
    })
    opt = SimpleNamespace(**saved)
    required = (
        "integration_steps", "velocity_limit", "correction_channels", "expert_count",
        "router_hidden", "router_cell_size_px", "t_enc", "candidate_chunk", "fg_thr",
        "seed", "method", "descriptor_method",
    )
    missing = [k for k in required if not hasattr(opt, k)]
    if missing:
        raise RuntimeError(f"checkpoint options missing fields: {missing}")
    if int(opt.expert_count) != 4 or int(opt.router_cell_size_px) != 32:
        raise RuntimeError("audit is locked to trained K=4, 32px routing checkpoint")
    if int(opt.correction_channels) != 64 or int(opt.router_hidden) != 32:
        raise RuntimeError("audit expects the formal V1 64D experts and 32D router state")
    if int(opt.seed) != EXPECTED_TRAINING_SEED:
        raise RuntimeError(
            f"checkpoint training seed changed: {opt.seed} != {EXPECTED_TRAINING_SEED}"
        )
    if opt.descriptor_method != "continued_control":
        raise RuntimeError("audit is locked to continued_control descriptor")
    return opt


def verify_checkpoint_contract(args, checkpoint):
    actual = sha256(args.checkpoint)
    if actual != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError(
            "wrong rerun checkpoint for the pre-registered audit:\n"
            f"expected={EXPECTED_CHECKPOINT_SHA256}\nactual={actual}\npath={args.checkpoint}"
        )
    if int(checkpoint.get("step", -1)) != 5000 or checkpoint.get("method") != METHOD:
        raise RuntimeError("checkpoint must be rerun V1 v2_swin_context_r1 @ step5000")
    saved_options = checkpoint.get("options") or {}
    if int(saved_options.get("seed", -1)) != EXPECTED_TRAINING_SEED:
        raise RuntimeError("checkpoint training seed does not match the formal rerun protocol")
    split = checkpoint.get("split") or {}
    expected_split = {"train": [0, 1, 3, 5], "val": [2], "test": [4]}
    normalized_split = {k: [int(v) for v in split.get(k, [])] for k in expected_split}
    if normalized_split != expected_split:
        raise RuntimeError(
            f"checkpoint split contract changed: {normalized_split} != {expected_split}"
        )
    validation = checkpoint.get("validation") or {}
    if abs(float(validation.get("heart_dice", -1)) - EXPECTED_HEART_DICE) > REPLAY_TOL:
        raise RuntimeError("checkpoint validation Heart Dice does not match locked rerun result")
    if abs(float(validation.get("large_motion_heart_dice", -1)) - EXPECTED_LARGE_HEART_DICE) > REPLAY_TOL:
        raise RuntimeError("checkpoint validation large-motion Heart Dice mismatch")
    for field, path in (
        ("ldm_sha256", args.ldm_ckpt),
        ("parent_descriptor_sha256", args.parent_descriptor_ckpt),
        ("descriptor_kill_sha256", args.descriptor_kill_ckpt),
    ):
        expected = checkpoint.get(field)
        actual_asset = sha256(path)
        if expected != actual_asset:
            raise RuntimeError(f"checkpoint asset mismatch {field}: {expected} != {actual_asset}")
    return {
        "path": str(Path(args.checkpoint).resolve()),
        "sha256": actual,
        "step": int(checkpoint["step"]),
        "training_validation_heart_dice": float(validation["heart_dice"]),
        "training_validation_large_motion_heart_dice": float(validation["large_motion_heart_dice"]),
        "expert_count": int(checkpoint["options"]["expert_count"]),
        "router_cell_size_px": int(checkpoint["options"]["router_cell_size_px"]),
        "training_seed": int(checkpoint["options"]["seed"]),
        "split": normalized_split,
    }


class RoutingFeatureCapture:
    """Capture mask-free tensors already computed by the trained router path."""
    def __init__(self, model):
        self.correction_repr = None
        self.router_state_low = None
        self._hooks = []
        op = model.adaptive_correction

        def stem_hook(module, inputs, output):
            del module, inputs
            self.correction_repr = output.detach()
            return None

        def router_state_hook(module, inputs, output):
            del module, inputs
            self.router_state_low = output.detach()
            return None

        self._hooks.append(op.correction_stem.register_forward_hook(stem_hook))
        self._hooks.append(op.router_body.register_forward_hook(router_state_hook))

    def pop(self):
        if self.correction_repr is None or self.router_state_low is None:
            raise RuntimeError("routing capture did not receive correction/router tensors")
        result = self.correction_repr, self.router_state_low
        self.correction_repr = None
        self.router_state_low = None
        return result

    def close(self):
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()


def reconstruct_from_router(model, base_velocity, expert_outputs, probs_low):
    """Re-run only expert mixing/correction/integration with arbitrary low-grid routing."""
    op = model.adaptive_correction
    height, width = expert_outputs.shape[-2:]
    probs = F.interpolate(probs_low, (height, width), mode="bilinear", align_corners=True)
    probs = probs.clamp_min(0.0)
    probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-8)
    mixed = (probs[:, :, None] * expert_outputs).sum(dim=1)
    mixed = op.post_mix_act(mixed)
    control = op.correction_flow_head(mixed)
    correction_velocity = model._bounded_residual_velocity(base_velocity, control)
    final_velocity = base_velocity + correction_velocity
    displacement = model.integrator(final_velocity)
    return {
        "control": control,
        "correction_velocity": correction_velocity,
        "velocity": final_velocity,
        "displacement": displacement,
    }


def candidate_correction_velocities(model, base_velocity, expert_outputs):
    """Functional candidate motion proposed by each one-hot expert choice."""
    op = model.adaptive_correction
    candidates = []
    for k in range(expert_outputs.shape[1]):
        mixed = op.post_mix_act(expert_outputs[:, k])
        control = op.correction_flow_head(mixed)
        corr = model._bounded_residual_velocity(base_velocity, control)
        candidates.append(corr)
    return torch.stack(candidates, dim=1)  # [B,K,2,H,W]


def make_privileged_target(
    model,
    transform,
    base_velocity,
    expert_outputs,
    learned_probs_low,
    moving_heart,
    fixed_heart,
):
    """Negative d(soft Heart-Dice loss)/d(router logits) at learned routing."""
    # log(p) is a valid representative of the learned softmax logits up to an
    # additive cell-wise constant, which softmax ignores exactly.
    logits0 = learned_probs_low.detach().clamp_min(1e-8).log()
    delta = torch.zeros_like(logits0, requires_grad=True)
    probs = (logits0 + delta).softmax(dim=1)
    routed = reconstruct_from_router(
        model, base_velocity.detach(), expert_outputs.detach(), probs
    )
    _, warped_heart = transform(
        moving_heart.float(), routed["displacement"].permute(0, 2, 3, 1)
    )
    loss = soft_dice_loss(warped_heart, fixed_heart.float())
    grad = torch.autograd.grad(loss, delta, retain_graph=False, create_graph=False)[0]
    utility = centered_expert_utility(grad).detach()
    pressure = routing_pressure_from_logit_grad(grad).detach()
    return utility, pressure, float(loss.detach())


def per_pair_probe_metrics(pred, target, pair_ids, pair_meta):
    rows = []
    for pair_id in np.unique(pair_ids):
        mask = pair_ids == pair_id
        metrics = expert_utility_metrics(pred[mask], target[mask])
        meta = pair_meta[int(pair_id)]
        rows.append({
            "pair_id": int(pair_id),
            "patient": int(meta["patient"]),
            "slice_id": int(meta["slice_id"]),
            "phase": int(meta["phase"]),
            "large_motion": bool(meta["large_motion"]),
            **metrics,
        })
    return rows


def bootstrap_probe_metric(rows, key, seed, draws):
    return cluster_bootstrap_mean(
        [float(r[key]) for r in rows],
        [int(r["slice_id"]) for r in rows],
        seed=seed,
        draws=draws,
    )


def paired_bootstrap_difference(rows_a, rows_b, key, seed, draws):
    by_a = {int(r["pair_id"]): r for r in rows_a}
    by_b = {int(r["pair_id"]): r for r in rows_b}
    ids = sorted(set(by_a) & set(by_b))
    diffs, clusters = [], []
    for i in ids:
        a, b = float(by_a[i][key]), float(by_b[i][key])
        if np.isfinite(a) and np.isfinite(b):
            diffs.append(b - a)  # candidate-aware minus state-only
            clusters.append(int(by_a[i]["slice_id"]))
    return cluster_bootstrap_mean(diffs, clusters, seed=seed, draws=draws)


def write_csv(path: Path, rows: List[dict]):
    if not rows:
        return
    fields = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = options()
    if args.device != "cuda":
        raise RuntimeError("formal audit is CUDA-only because the frozen LDM stack is CUDA-bound")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if abs(args.ridge_lambda - 1e-2) > 1e-12:
        raise RuntimeError("primary diagnostic ridge lambda is pre-registered at 1e-2")
    if int(args.seed) != EXPECTED_TRAINING_SEED:
        raise RuntimeError(
            f"formal audit seed is locked to {EXPECTED_TRAINING_SEED}, got {args.seed}"
        )
    if args.bootstrap_draws < 1000:
        raise RuntimeError("bootstrap_draws must be >=1000")
    if tuple(LOCKED_TEST_PATIENTS) != (4,):
        raise RuntimeError("patient4 lock contract changed")
    assert_split(VAL_PATIENTS, "val")
    if tuple(VAL_PATIENTS) != (2,):
        raise RuntimeError(f"audit is locked to patient2 development validation, got {VAL_PATIENTS}")

    required_paths = (
        args.checkpoint, args.data_root, args.mask_root, args.ldm_config, args.ldm_ckpt,
        args.parent_descriptor_ckpt, args.descriptor_kill_ckpt, args.descriptor_audit_summary,
    )
    for path in required_paths:
        if not Path(path).exists():
            raise RuntimeError(f"missing required asset: {path}")

    source_contract = verify_source_contract()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    checkpoint_contract = verify_checkpoint_contract(args, checkpoint)
    opt = build_runtime_options(args, checkpoint)

    seed_everything(args.seed)
    device = torch.device("cuda")
    ldm = load_ldm(args.ldm_config, args.ldm_ckpt)
    anchor_train.freeze(ldm)
    stack = anchor_train.FrozenDescriptorStack(
        ldm,
        args.parent_descriptor_ckpt,
        args.descriptor_kill_ckpt,
        args.descriptor_audit_summary,
        "continued_control",
        device,
    )
    model = spatial_train.make_model(opt, stack).to(device).eval()
    load_result = model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(f"strict model replay failed: {load_result}")
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    transform = SpatialTransform().to(device).eval()
    anchor_train.freeze(transform)
    capture = RoutingFeatureCapture(model)

    loader = Data.DataLoader(
        XCATGraphSequenceDataset(args.data_root, "val", flip=False),
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_sequences,
    )

    save = Path(args.save_root) / METHOD
    save.mkdir(parents=True, exist_ok=True)
    protocol = {
        "version": VERSION,
        "scientific_question": (
            "Do mask-free expert proposals improve observability of privileged Heart-Dice "
            "routing utility beyond the trained state-only router context?"
        ),
        "registration_training_performed": False,
        "registration_weights_updated": False,
        "diagnostic_probe_training_performed": True,
        "probe_outer_cv": "leave-one-logical-slice-out; all 9 phases of held slice together",
        "probe_ridge_lambda": args.ridge_lambda,
        "probe_ridge_definition": (
            "standardized ridge on mean-squared loss; Gram/target products divided by training-row N "
            "so lambda is comparable despite candidate shared scoring having Kx scalar rows"
        ),
        "probe_input_contract": {
            "state_only": ["router_state_low[32]"],
            "candidate_aware_shared_score": [
                "router_state_low[32]",
                "expert_feature_low_k[64]",
                "expert_feature_low_k_minus_expert_mean[64]",
            ],
            "privileged_fields_explicitly_not_probe_inputs": [
                "heart_mask",
                "fixed_heart_occupancy",
                "privileged_utility_direction",
                "privileged_pressure",
                "large_motion_label",
            ],
        },
        "linear_probe_capacity_sanity": {
            "state_only_coefficients_excluding_intercepts": STATE_ONLY_LINEAR_COEFFICIENTS,
            "candidate_shared_coefficients_excluding_intercept": CANDIDATE_SHARED_LINEAR_COEFFICIENTS,
            "note": "candidate scorer is shared across experts; there is no expert-ID-specific head",
        },
        "feature_extraction_mask_used": False,
        "body_domain_role": "intensity-derived mask-free domain filter only",
        "heart_mask_role": (
            "loaded only after state/expert/routing tensors are produced and detached; "
            "defines privileged d(soft Heart-Dice)/d(router-logit) diagnostic target only"
        ),
        "primary_comparison": (
            "OOF state-only utility probe vs OOF candidate-aware shared-score probe using "
            "[state, expert proposal, expert proposal - ensemble mean]"
        ),
        "descriptive_guardrail": (
            "proposal-disagreement vs routing-pressure magnitude is descriptive and partly "
            "coupled by mixture calculus; it is not sufficient alone to justify V2.1"
        ),
        "checkpoint": checkpoint_contract,
        "source_contract": source_contract,
        "runtime_module_paths": runtime_module_paths(),
        "patient4_read": False,
        "options": vars(args),
    }
    (save / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    pair_rows: List[dict] = []
    pair_meta: List[dict] = []
    state_chunks = []
    expert_feature_chunks = []
    utility_chunks = []
    learned_score_chunks = []
    group_chunks = []
    pair_id_chunks = []
    cell_y_chunks = []
    cell_x_chunks = []
    feature_dis_chunks = []
    velocity_dis_chunks = []
    pressure_chunks = []
    heart_occ_chunks = []

    max_control_replay_error = 0.0
    max_disp_replay_error = 0.0
    learned_dices = []
    learned_before_centroids = []
    pair_id = 0

    try:
        for images, patients, slices in loader:
            images = images.to(device).float()
            for item in range(images.shape[0]):
                patient, slice_id = int(patients[item]), int(slices[item])
                if patient != 2:
                    raise RuntimeError(f"validation loader leaked non-patient2 sample: {patient}")
                fixed = images[item:item + 1, 0]
                shape = fixed.shape[-2:]
                for phase in range(1, 10):
                    moving = images[item:item + 1, phase]

                    # ---- MASK-FREE FEATURE EXTRACTION. ----
                    with torch.no_grad():
                        output, _, _, _ = anchor_train.forward_pair(
                            opt,
                            model,
                            stack,
                            transform,
                            moving,
                            fixed,
                            stable_seed("validation_noise", opt.seed, patient, slice_id, phase, 0),
                            stable_seed("validation_shuffle", opt.seed, patient, slice_id, phase, 0),
                            return_correspondence=True,
                        )
                        correction_repr, router_state_low = capture.pop()
                        op = model.adaptive_correction
                        expert_outputs = torch.stack(
                            [expert(correction_repr) for expert in op.experts], dim=1
                        ).detach()
                        learned_probs_low = output["router_probs_low"].detach()
                        replay = reconstruct_from_router(
                            model,
                            output["base_velocity"].detach(),
                            expert_outputs,
                            learned_probs_low,
                        )
                        control_err = float(
                            (replay["control"] - output["correction_control"]).abs().max()
                        )
                        disp_err = float(
                            (replay["displacement"] - output["displacement"]).abs().max()
                        )
                        max_control_replay_error = max(max_control_replay_error, control_err)
                        max_disp_replay_error = max(max_disp_replay_error, disp_err)
                        if control_err > 2e-6 or disp_err > 2e-6:
                            raise RuntimeError(
                                "diagnostic re-routing path does not replay learned model: "
                                f"control={control_err}, displacement={disp_err}"
                            )

                        low_hw = tuple(int(v) for v in learned_probs_low.shape[-2:])
                        expert_feature_low = average_pool_expert_features(
                            expert_outputs, low_hw
                        ).detach()
                        candidate_vel = candidate_correction_velocities(
                            model, output["base_velocity"].detach(), expert_outputs
                        ).detach()
                        # Convert each candidate correction to native pixels before
                        # measuring functional disagreement.
                        b, k, d, h, w = candidate_vel.shape
                        candidate_vel_px = native_vector_field(
                            candidate_vel.reshape(b * k, d, h, w)
                        ).reshape(b, k, d, h, w)
                        candidate_vel_low_px = average_pool_expert_vectors(
                            candidate_vel_px, low_hw
                        ).detach()
                        feature_disagreement = feature_disagreement_map(
                            expert_feature_low
                        ).detach()
                        velocity_disagreement = vector_disagreement_map(
                            candidate_vel_low_px
                        ).detach()
                        foreground = body_mask(fixed, opt.fg_thr).float()
                        if foreground.ndim == 3:
                            foreground = foreground[:, None]
                        if foreground.ndim != 4:
                            raise RuntimeError(f"unexpected body mask shape: {tuple(foreground.shape)}")
                        body_occ_low = F.adaptive_avg_pool2d(foreground, low_hw).detach()
                        body_valid = body_occ_low[0, 0] > args.body_low_occupancy_threshold
                        if not bool(body_valid.any()):
                            raise RuntimeError("no mask-free body-domain router cells")

                    # ---- PRIVILEGED TARGET ONLY AFTER MASK-FREE FEATURES DETACHED. ----
                    # Preserve the exact historical validation types for the hard
                    # learned-Dice replay. Tensor copies are created only for the
                    # differentiable privileged soft-Dice target below.
                    fixed_heart_raw = load_mask(
                        args.mask_root, patient, 0, slice_id, "heart", shape
                    )
                    moving_heart_raw = load_mask(
                        args.mask_root, patient, phase, slice_id, "heart", shape
                    )
                    fixed_heart = ensure_bchw_mask(fixed_heart_raw, device)
                    moving_heart = ensure_bchw_mask(moving_heart_raw, device)
                    utility, pressure, privileged_soft_loss = make_privileged_target(
                        model,
                        transform,
                        output["base_velocity"].detach(),
                        expert_outputs,
                        learned_probs_low,
                        moving_heart,
                        fixed_heart,
                    )
                    with torch.no_grad():
                        heart_occ_low = F.adaptive_avg_pool2d(fixed_heart.float(), low_hw)
                        learned_mask = warp_binary_mask(
                            moving_heart_raw, output["displacement"], transform
                        )
                        learned_metrics = anatomy_metrics(learned_mask, fixed_heart_raw)
                        before_metrics = anatomy_metrics(moving_heart_raw, fixed_heart_raw)

                    learned_dice = float(learned_metrics["dice"])
                    before_centroid = float(before_metrics["centroid_px"])
                    learned_dices.append(learned_dice)
                    learned_before_centroids.append(before_centroid)

                    valid_np = body_valid.detach().cpu().numpy().astype(bool)
                    yy, xx = np.nonzero(valid_np)
                    if yy.size < 4:
                        raise RuntimeError("too few valid coarse cells for pair")

                    state_np = router_state_low[0].permute(1, 2, 0).cpu().numpy()[valid_np]
                    expert_np = (
                        expert_feature_low[0].permute(2, 3, 0, 1).cpu().numpy()[valid_np]
                    )
                    utility_np = utility[0].permute(1, 2, 0).cpu().numpy()[valid_np]
                    learned_probs_np = (
                        learned_probs_low[0].permute(1, 2, 0).cpu().numpy()[valid_np]
                    )
                    learned_scores_np = np.log(np.clip(learned_probs_np, 1e-8, 1.0))
                    fdis_np = feature_disagreement[0].cpu().numpy()[valid_np]
                    vdis_np = velocity_disagreement[0].cpu().numpy()[valid_np]
                    pressure_np = pressure[0].cpu().numpy()[valid_np]
                    heart_occ_np = heart_occ_low[0, 0].cpu().numpy()[valid_np]

                    # Normalize utility per cell for the LOSO direction probe.  The
                    # raw magnitude remains separately represented by `pressure`.
                    norms = np.linalg.norm(utility_np, axis=1, keepdims=True)
                    active = norms[:, 0] > 1e-14
                    utility_dir = np.zeros_like(utility_np, dtype=np.float64)
                    utility_dir[active] = utility_np[active] / norms[active]

                    rho_feature = spearman(fdis_np, pressure_np)
                    rho_velocity = spearman(vdis_np, pressure_np)
                    pair_row = {
                        "pair_id": pair_id,
                        "patient": patient,
                        "slice_id": slice_id,
                        "phase": phase,
                        "learned_heart_dice": learned_dice,
                        "heart_centroid_px_before": before_centroid,
                        "privileged_soft_heart_dice": 1.0 - privileged_soft_loss,
                        "body_cells": int(yy.size),
                        "active_utility_fraction": float(active.mean()),
                        "feature_disagreement_mean": float(np.mean(fdis_np)),
                        "velocity_disagreement_px_mean": float(np.mean(vdis_np)),
                        "privileged_pressure_mean": float(np.mean(pressure_np)),
                        "feature_disagreement_vs_pressure_spearman": rho_feature,
                        "velocity_disagreement_vs_pressure_spearman": rho_velocity,
                        "feature_top_bottom_pressure_difference": top_bottom_quartile_difference(
                            fdis_np, pressure_np
                        ),
                        "velocity_top_bottom_pressure_difference": top_bottom_quartile_difference(
                            vdis_np, pressure_np
                        ),
                        "feature_top_quartile_pressure_capture": top_quartile_pressure_capture(
                            fdis_np, pressure_np
                        ),
                        "velocity_top_quartile_pressure_capture": top_quartile_pressure_capture(
                            vdis_np, pressure_np
                        ),
                    }
                    pair_rows.append(pair_row)
                    pair_meta.append({
                        "patient": patient,
                        "slice_id": slice_id,
                        "phase": phase,
                        "large_motion": False,  # filled after global threshold is known
                    })

                    # Probe arrays use only cells with non-negligible privileged
                    # utility direction.  This is a diagnostic target filter, not
                    # an inference-time feature or deployment mask.
                    if bool(active.any()):
                        state_chunks.append(state_np[active].astype(np.float32))
                        expert_feature_chunks.append(expert_np[active].astype(np.float32))
                        utility_chunks.append(utility_dir[active].astype(np.float32))
                        learned_score_chunks.append(learned_scores_np[active].astype(np.float32))
                        group_chunks.append(np.full(active.sum(), slice_id, dtype=np.int16))
                        pair_id_chunks.append(np.full(active.sum(), pair_id, dtype=np.int16))
                        cell_y_chunks.append(yy[active].astype(np.int16))
                        cell_x_chunks.append(xx[active].astype(np.int16))
                        feature_dis_chunks.append(fdis_np[active].astype(np.float32))
                        velocity_dis_chunks.append(vdis_np[active].astype(np.float32))
                        pressure_chunks.append(pressure_np[active].astype(np.float32))
                        heart_occ_chunks.append(heart_occ_np[active].astype(np.float32))

                    print(
                        f"[pair {pair_id + 1:03d}/171] slice={slice_id:02d} phase={phase} "
                        f"Dice={learned_dice:.6f} body_cells={yy.size} "
                        f"rho(vdis,pressure)={rho_velocity:.4f}"
                    )
                    pair_id += 1
                    del expert_outputs, correction_repr, router_state_low, utility, pressure

        if pair_id != 171:
            raise RuntimeError(f"expected 171 patient2 pairs, got {pair_id}")
    finally:
        capture.close()

    # Learned replay is a hard stop: the audit must study the exact trained checkpoint.
    learned_mean = float(np.mean(learned_dices))
    threshold = float(np.quantile(learned_before_centroids, 0.75))
    large_ids = [
        i for i, d in enumerate(learned_before_centroids) if float(d) >= threshold
    ]
    large_mean = float(np.mean([learned_dices[i] for i in large_ids]))
    if abs(learned_mean - EXPECTED_HEART_DICE) > REPLAY_TOL:
        raise RuntimeError(
            f"learned Heart Dice replay failed: {learned_mean} vs {EXPECTED_HEART_DICE}"
        )
    if abs(large_mean - EXPECTED_LARGE_HEART_DICE) > REPLAY_TOL:
        raise RuntimeError(
            f"large-motion Heart Dice replay failed: {large_mean} vs {EXPECTED_LARGE_HEART_DICE}"
        )
    if len(large_ids) != 43:
        raise RuntimeError(f"large-motion subset must contain 43 pairs, got {len(large_ids)}")
    large_id_set = set(large_ids)
    for i, meta in enumerate(pair_meta):
        meta["large_motion"] = i in large_id_set
        pair_rows[i]["large_motion"] = meta["large_motion"]

    if not state_chunks:
        raise RuntimeError("no active privileged-utility cells were collected for the LOSO probe")
    state = np.concatenate(state_chunks, axis=0)
    expert_features = np.concatenate(expert_feature_chunks, axis=0)
    target = np.concatenate(utility_chunks, axis=0)
    learned_scores = np.concatenate(learned_score_chunks, axis=0)
    groups = np.concatenate(group_chunks, axis=0)
    pair_ids = np.concatenate(pair_id_chunks, axis=0)
    cell_y = np.concatenate(cell_y_chunks, axis=0)
    cell_x = np.concatenate(cell_x_chunks, axis=0)
    fdis = np.concatenate(feature_dis_chunks, axis=0)
    vdis = np.concatenate(velocity_dis_chunks, axis=0)
    pressure = np.concatenate(pressure_chunks, axis=0)
    heart_occ = np.concatenate(heart_occ_chunks, axis=0)

    if np.unique(groups).size != 19:
        raise RuntimeError(f"LOSO requires 19 logical slices, got {np.unique(groups).size}")
    oof = oof_loso_ridge_predictions(
        state,
        expert_features,
        target,
        groups,
        ridge_lambda=args.ridge_lambda,
    )

    learned_metrics = expert_utility_metrics(learned_scores, target)
    state_metrics = expert_utility_metrics(oof["state_only"], target)
    candidate_metrics = expert_utility_metrics(oof["candidate_aware"], target)
    learned_pair_probe = per_pair_probe_metrics(learned_scores, target, pair_ids, pair_meta)
    state_pair_probe = per_pair_probe_metrics(oof["state_only"], target, pair_ids, pair_meta)
    candidate_pair_probe = per_pair_probe_metrics(oof["candidate_aware"], target, pair_ids, pair_meta)

    probe_keys = (
        "centered_spearman",
        "mean_cell_cosine",
        "positive_descent_alignment_fraction",
        "top_expert_accuracy",
    )
    probe_clustered = {"learned_router_scores": {}, "state_only_oof": {}, "candidate_aware_oof": {}, "candidate_minus_state": {}}
    learned_pair_probe_large = [r for r in learned_pair_probe if r["large_motion"]]
    state_pair_probe_large = [r for r in state_pair_probe if r["large_motion"]]
    candidate_pair_probe_large = [r for r in candidate_pair_probe if r["large_motion"]]
    probe_clustered_large = {"learned_router_scores": {}, "state_only_oof": {}, "candidate_aware_oof": {}, "candidate_minus_state": {}}
    for j, key in enumerate(probe_keys):
        probe_clustered["learned_router_scores"][key] = bootstrap_probe_metric(
            learned_pair_probe, key, args.seed + 100 + j, args.bootstrap_draws
        )
        probe_clustered["state_only_oof"][key] = bootstrap_probe_metric(
            state_pair_probe, key, args.seed + 200 + j, args.bootstrap_draws
        )
        probe_clustered["candidate_aware_oof"][key] = bootstrap_probe_metric(
            candidate_pair_probe, key, args.seed + 300 + j, args.bootstrap_draws
        )
        probe_clustered["candidate_minus_state"][key] = paired_bootstrap_difference(
            state_pair_probe,
            candidate_pair_probe,
            key,
            args.seed + 400 + j,
            args.bootstrap_draws,
        )
        probe_clustered_large["learned_router_scores"][key] = bootstrap_probe_metric(
            learned_pair_probe_large, key, args.seed + 700 + j, args.bootstrap_draws
        )
        probe_clustered_large["state_only_oof"][key] = bootstrap_probe_metric(
            state_pair_probe_large, key, args.seed + 800 + j, args.bootstrap_draws
        )
        probe_clustered_large["candidate_aware_oof"][key] = bootstrap_probe_metric(
            candidate_pair_probe_large, key, args.seed + 900 + j, args.bootstrap_draws
        )
        probe_clustered_large["candidate_minus_state"][key] = paired_bootstrap_difference(
            state_pair_probe_large,
            candidate_pair_probe_large,
            key,
            args.seed + 1000 + j,
            args.bootstrap_draws,
        )

    descriptive_keys = (
        "feature_disagreement_vs_pressure_spearman",
        "velocity_disagreement_vs_pressure_spearman",
        "feature_top_bottom_pressure_difference",
        "velocity_top_bottom_pressure_difference",
        "feature_top_quartile_pressure_capture",
        "velocity_top_quartile_pressure_capture",
    )
    descriptive = {}
    for j, key in enumerate(descriptive_keys):
        descriptive[key] = cluster_bootstrap_mean(
            [r[key] for r in pair_rows],
            [r["slice_id"] for r in pair_rows],
            seed=args.seed + 500 + j,
            draws=args.bootstrap_draws,
        )

    large_pair_rows = [r for r in pair_rows if r["large_motion"]]
    descriptive_large = {}
    for j, key in enumerate(descriptive_keys):
        descriptive_large[key] = cluster_bootstrap_mean(
            [r[key] for r in large_pair_rows],
            [r["slice_id"] for r in large_pair_rows],
            seed=args.seed + 600 + j,
            draws=args.bootstrap_draws,
        )

    summary = {
        "version": VERSION,
        "checkpoint": checkpoint_contract,
        "learned_replay": {
            "status": "pass",
            "heart_dice": learned_mean,
            "large_motion_heart_dice": large_mean,
            "large_motion_pairs": len(large_ids),
            "large_motion_threshold_centroid_px": threshold,
            "max_correction_control_replay_abs_error": max_control_replay_error,
            "max_displacement_replay_abs_error": max_disp_replay_error,
        },
        "sample_contract": {
            "pairs": 171,
            "logical_slices": 19,
            "probe_active_body_cells": int(state.shape[0]),
            "probe_pairs_with_active_utility": int(np.unique(pair_ids).size),
            "probe_logical_slices_with_active_utility": int(np.unique(groups).size),
            "state_channels": int(state.shape[1]),
            "experts": int(expert_features.shape[1]),
            "expert_feature_channels": int(expert_features.shape[2]),
            "state_only_linear_coefficients_excluding_intercepts": STATE_ONLY_LINEAR_COEFFICIENTS,
            "candidate_shared_linear_coefficients_excluding_intercept": CANDIDATE_SHARED_LINEAR_COEFFICIENTS,
            "probe_target": "unit-normalized centered negative soft-Heart-Dice logit gradient",
            "pressure_target": "RMS centered soft-Heart-Dice logit gradient magnitude",
        },
        "descriptive_spatial": descriptive,
        "descriptive_spatial_large_motion": descriptive_large,
        "oof_probe_global_descriptive": {
            "learned_router_scores": learned_metrics,
            "state_only_oof": state_metrics,
            "candidate_aware_oof": candidate_metrics,
        },
        "oof_probe_clustered_pair_macro": probe_clustered,
        "oof_probe_clustered_pair_macro_large_motion": probe_clustered_large,
        "interpretation_contract": {
            "primary_read": (
                "Use candidate_minus_state clustered OOF utility-direction metrics. A robust positive "
                "gain means candidate proposals add held-out routing-utility observability beyond "
                "state-only context, supporting Candidate-Aware SharedScore Router V2.1."
            ),
            "state_only_strong_candidate_no_gain": (
                "If the privileged state-only OOF probe is already strong and candidate-aware adds "
                "little, objective alignment/optimization is a more likely bottleneck than missing "
                "candidate observability."
            ),
            "both_weak": (
                "If both OOF probes are weak, do not train V2.1 yet; candidate proposals as currently "
                "represented are not sufficient to recover anatomy-directed routing utility."
            ),
            "descriptive_warning": (
                "Disagreement-pressure correlation is supportive localization evidence only, because "
                "router-logit gradients mathematically depend on differences among expert outputs."
            ),
            "no_automatic_threshold": True,
        },
        "patient4_read": False,
    }

    (save / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_csv(save / "per_pair.csv", pair_rows)
    write_csv(save / "probe_per_pair_learned.csv", learned_pair_probe)
    write_csv(save / "probe_per_pair_state_only_oof.csv", state_pair_probe)
    write_csv(save / "probe_per_pair_candidate_aware_oof.csv", candidate_pair_probe)

    if args.save_feature_npz:
        np.savez_compressed(
            save / "diagnostic_features_oof.npz",
            state=state.astype(np.float32),
            expert_features=expert_features.astype(np.float32),
            privileged_utility_direction=target.astype(np.float32),
            learned_scores=learned_scores.astype(np.float32),
            state_only_oof=oof["state_only"].astype(np.float32),
            candidate_aware_oof=oof["candidate_aware"].astype(np.float32),
            logical_slice=groups.astype(np.int16),
            pair_id=pair_ids.astype(np.int16),
            cell_y=cell_y.astype(np.int16),
            cell_x=cell_x.astype(np.int16),
            feature_disagreement=fdis.astype(np.float32),
            velocity_disagreement_px=vdis.astype(np.float32),
            privileged_pressure=pressure.astype(np.float32),
            fixed_heart_occupancy=heart_occ.astype(np.float32),
        )

    print("[AUDIT PASS]")
    print(json.dumps({
        "learned_replay": summary["learned_replay"],
        "state_only_oof": state_metrics,
        "candidate_aware_oof": candidate_metrics,
        "candidate_minus_state_clustered": probe_clustered["candidate_minus_state"],
        "candidate_minus_state_large_motion": probe_clustered_large["candidate_minus_state"],
        "velocity_disagreement_vs_pressure": descriptive["velocity_disagreement_vs_pressure_spearman"],
        "output": str(save.resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
