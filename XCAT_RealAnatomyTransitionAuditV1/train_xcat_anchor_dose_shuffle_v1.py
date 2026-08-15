#!/usr/bin/env python3
"""Fair from-scratch training of correspondence-conditioned finest fusion."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data as Data

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from TransModels.LDMMorph import LDMMorph
from TransModels.XCATAnchorAblationLWCAV1 import (
    METHODS,
    CorrespondenceConditionedDiffeomorphic,
    CorrespondenceConditionedLDMMorph,
    parameter_count,
)
from TransModels.XCATGeometryDescriptorV1 import XCATGeometryDescriptorV1
from sey_allpairs_symmetric_common_v1 import field_rms_px, inverse_consistency
from train_xcat_phase_graph_registration_v1 import (
    append_csv,
    base_loss,
    freeze,
    masked_similarity,
    next_batch,
    oob_ratio,
    sampled_directed_pairs,
    summarize,
    summarize_by_phase,
)
from utils.utils import MSE, SpatialTransform
from xcat_anatomy_metrics_v1 import anatomy_metrics, warp_binary_mask
from xcat_cc_lwca_common_v1 import (
    VERSION,
    build_correspondence,
    candidate_validity,
    pack_raw_ldm_taps,
    resize_feature_offset,
    stable_seed,
)
from xcat_geometry_descriptor_common_v1 import (
    LOCKED_TEST_PATIENTS,
    TRAIN_PATIENTS,
    VAL_PATIENTS,
    assert_split,
    deterministic_noise_like,
    encode,
    extract_scores_from_latents,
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


EXPERIMENT_VERSION = "XCATAnchorDoseShuffleAblationV1.0"


def options():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--graph_mode", default="bidirectional_reference",
                        choices=("reference_only", "bidirectional_reference", "sparse_phase_graph"))
    parser.add_argument("--data_root", default="./xcat_data")
    parser.add_argument("--mask_root", default="./ldm/data/coronal_slice_npz")
    parser.add_argument("--ldm_config", required=True)
    parser.add_argument("--ldm_ckpt", required=True)
    parser.add_argument("--parent_descriptor_ckpt", required=True)
    parser.add_argument("--descriptor_kill_ckpt", required=True)
    parser.add_argument("--descriptor_audit_summary", required=True,
                        help="fixed-step descriptor kill audit summary.json")
    parser.add_argument("--initial_checkpoint", required=True)
    parser.add_argument("--descriptor_method", default="continued_control",
                        choices=("current_adapter", "continued_control", "equivariant_count"))
    parser.add_argument("--save_root", required=True)
    parser.add_argument("--max_steps", type=int, default=5000)
    parser.add_argument("--checkpoint_interval", type=int, default=500)
    parser.add_argument("--validation_interval", type=int, default=1000)
    parser.add_argument("--early_stop_patience", type=int, default=0,
                        help="0 disables stopping; fixed-step comparison is primary")
    parser.add_argument("--early_stop_min_delta", type=float, default=1e-4)
    parser.add_argument("--log_interval", type=int, default=25)
    parser.add_argument("--bs", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20260808)
    parser.add_argument("--data_seed", type=int, default=20260809)
    parser.add_argument("--t_enc", type=int, default=1)
    parser.add_argument("--candidate_chunk", type=int, default=16)
    parser.add_argument("--fg_thr", type=float, default=.05)
    parser.add_argument("--beta", type=float, default=.8)
    parser.add_argument("--smth_labda", type=float, default=.4)
    parser.add_argument("--inverse_w", type=float, default=.002)
    parser.add_argument("--closure_epsilon_px", type=float, default=.05)
    parser.add_argument("--integration_steps", type=int, default=6)
    parser.add_argument("--velocity_limit", type=float, default=.25)
    parser.add_argument("--grad_clip", type=float, default=5.)
    parser.add_argument("--loss_type", choices=("ncc", "mse"), default="ncc")
    parser.add_argument("--anchor_target_fraction", type=float, default=.10)
    parser.add_argument("--anchor_warmup_steps", type=int, default=500)
    parser.add_argument("--anchor_calibration_batches", type=int, default=32)
    parser.add_argument("--anchor1_calibration", required=True)
    parser.add_argument("--anchor1_checkpoint", required=True)
    parser.add_argument(
        "--anchor_ablation_mode", required=True, choices=("strong", "shuffle")
    )
    parser.add_argument("--anchor_weight_multiplier", type=float, required=True)
    parser.add_argument("--shuffle_shift_fraction", type=float, default=.25)
    return parser.parse_args()


def state_dict_sha256(state):
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name]
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def verify_anchor1_reference(opt):
    payload = torch.load(opt.anchor1_checkpoint, map_location="cpu")
    if payload.get("method") != "v2_swin_context_r1":
        raise RuntimeError("Anchor1 reference has the wrong method")
    if int(payload.get("step", -1)) != 5000:
        raise RuntimeError("Anchor1 reference must be the completed step-5000 checkpoint")
    expected_file_hash = sha256(opt.initial_checkpoint)
    if payload.get("initial_checkpoint_sha256") != expected_file_hash:
        raise RuntimeError("Anchor1/new-run shared step0 checkpoint mismatch")
    for field, expected in (
        ("ldm_sha256", sha256(opt.ldm_ckpt)),
        ("parent_descriptor_sha256", sha256(opt.parent_descriptor_ckpt)),
        ("descriptor_kill_sha256", sha256(opt.descriptor_kill_ckpt)),
    ):
        if payload.get(field) != expected:
            raise RuntimeError(f"Anchor1 reference {field} mismatch")
    reference = payload.get("options", {})
    locked = (
        "graph_mode", "max_steps", "validation_interval", "bs", "lr",
        "seed", "data_seed", "t_enc", "candidate_chunk", "fg_thr", "beta",
        "smth_labda", "inverse_w", "closure_epsilon_px", "integration_steps",
        "velocity_limit", "grad_clip", "loss_type", "anchor_target_fraction",
        "anchor_warmup_steps", "anchor_calibration_batches", "descriptor_method",
    )
    for field in locked:
        actual, wanted = getattr(opt, field), reference.get(field)
        if actual != wanted:
            raise RuntimeError(
                f"Anchor1 protocol mismatch for {field}: new={actual}, reference={wanted}"
            )
    return {
        "path": str(Path(opt.anchor1_checkpoint).resolve()),
        "sha256": sha256(opt.anchor1_checkpoint),
        "step": int(payload["step"]),
        "locked_fields": {field: reference.get(field) for field in locked},
    }


class FrozenDescriptorStack:
    def __init__(self, ldm, parent_path, kill_path, audit_summary_path,
                 method, device):
        descriptor_audit = json.loads(
            Path(audit_summary_path).read_text(encoding="utf-8")
        )
        if descriptor_audit.get("patient_4_read") is not False:
            raise RuntimeError("descriptor audit does not prove patient 4 remained locked")
        audited_path = Path(descriptor_audit.get("checkpoint", ""))
        if not audited_path.is_file():
            audited_path = (
                Path(audit_summary_path).resolve().parent.parent
                / "checkpoints" / audited_path.name
            )
        if not audited_path.is_file():
            raise RuntimeError("cannot resolve checkpoint recorded by fixed-step audit")
        if descriptor_audit.get("checkpoint_sha256") != sha256(audited_path):
            raise RuntimeError("fixed-step audited checkpoint file SHA256 mismatch")
        parent = torch.load(parent_path, map_location="cpu")
        kill = torch.load(kill_path, map_location="cpu")
        audited_kill = torch.load(audited_path, map_location="cpu")
        expected_hash = kill.get("parent_sha256")
        if expected_hash is not None and expected_hash != sha256(parent_path):
            raise RuntimeError("descriptor kill checkpoint does not descend from parent checkpoint")
        if kill["adapter_config"] != parent["adapter_config"]:
            raise RuntimeError("parent/kill descriptor architectures differ")
        if kill["timesteps"] != parent["timesteps"]:
            raise RuntimeError("parent/kill descriptor timestep contracts differ")
        states = {
            "current_adapter": parent["adapter"],
            "continued_control": kill["continued_control"],
            "equivariant_count": kill["equivariant_count"],
        }
        selected_key = {
            "current_adapter": "parent.adapter",
            "continued_control": "kill.continued_control",
            "equivariant_count": "kill.equivariant_count",
        }[method]
        selected_state = states[method]
        audited_states = {
            "current_adapter": parent["adapter"],
            "continued_control": audited_kill["continued_control"],
            "equivariant_count": audited_kill["equivariant_count"],
        }
        self.selected_state_key = selected_key
        self.selected_state_sha256 = state_dict_sha256(selected_state)
        self.audited_selected_state_sha256 = state_dict_sha256(
            audited_states[method]
        )
        if self.selected_state_sha256 != self.audited_selected_state_sha256:
            raise RuntimeError(
                "selected descriptor branch differs from the fixed-step audited state"
            )
        self.continued_control_sha256 = state_dict_sha256(kill["continued_control"])
        self.equivariant_count_sha256 = state_dict_sha256(kill["equivariant_count"])
        if self.continued_control_sha256 == self.equivariant_count_sha256:
            raise RuntimeError("continued-control and candidate descriptor states are identical")
        self.fixed_step_audit_sha256 = sha256(audit_summary_path)
        self.fixed_step_checkpoint_sha256 = sha256(kill_path)
        self.fixed_step_audited_file_sha256 = sha256(audited_path)
        self.checkpoint_file_exact_match = (
            self.fixed_step_checkpoint_sha256
            == self.fixed_step_audited_file_sha256
        )
        self.ldm = ldm
        self.timesteps = parent["timesteps"]
        self.fine_channels = int(parent["adapter_config"]["descriptor_channels"][0])
        self.descriptor = XCATGeometryDescriptorV1(**parent["adapter_config"]).to(device)
        self.descriptor.load_state_dict(selected_state, strict=True)
        if state_dict_sha256(self.descriptor.state_dict()) != self.selected_state_sha256:
            raise RuntimeError("loaded descriptor state differs from the selected branch")
        freeze(self.descriptor)

    @torch.no_grad()
    def raw_scores_and_semantics(self, source_latent, target_latent, t_enc, seed):
        timestep = torch.full(
            (source_latent.shape[0],), int(t_enc), device=source_latent.device,
            dtype=torch.long,
        )
        noise = deterministic_noise_like(source_latent, int(seed))
        moving_taps = self.ldm.apply_model(
            self.ldm.q_sample(source_latent, timestep, noise=noise), timestep,
            cond=None, return_ids=True,
        )[1][0]
        fixed_taps = self.ldm.apply_model(
            self.ldm.q_sample(target_latent, timestep, noise=noise), timestep,
            cond=None, return_ids=True,
        )[1][0]
        return pack_raw_ldm_taps(moving_taps, fixed_taps)

    @torch.no_grad()
    def scores_and_offset(self, source, target, method, t_enc, seed, candidate_chunk,
                          shuffle_seed=None):
        source_latent, target_latent = encode(self.ldm, source), encode(self.ldm, target)
        raw, raw_semantics = self.raw_scores_and_semantics(
            source_latent, target_latent, t_enc, seed
        )
        if method == "original_lgca":
            return raw, raw_semantics, None, {}
        descriptor_scores = extract_scores_from_latents(
            self.ldm, source_latent, target_latent, self.timesteps, seed + 100000,
        )
        adapted = self.descriptor(descriptor_scores)
        correspondence, audit = build_correspondence(
            adapted, method,
            seed + 200000 if shuffle_seed is None else int(shuffle_seed),
            candidate_chunk,
        )
        return raw, raw_semantics, correspondence, audit


def forward_pair(opt, model, stack, transform, source, target, noise_seed,
                 shuffle_seed=None, return_correspondence=False):
    scores, raw_semantics, correspondence, cost_audit = stack.scores_and_offset(
        source, target, opt.method, opt.t_enc, noise_seed, opt.candidate_chunk,
        shuffle_seed=shuffle_seed,
    )
    unified = opt.method != "original_lgca"
    output = model(
        source, target, *scores,
        correspondence=correspondence,
        moving_semantic=raw_semantics["moving"] if unified else None,
        fixed_semantic=raw_semantics["fixed"] if unified else None,
    )
    _, warped = transform(source, output["displacement"].permute(0, 2, 3, 1))
    attention_audit = model.backbone.finest_fusion.audit
    result = ({**output, "warped": warped}, cost_audit, attention_audit)
    return (*result, correspondence) if return_correspondence else result


def anchor_loss_native(displacement, correspondence, foreground,
                       target_mode="correct", shift_fraction=.25):
    """Detached Fixed-to-Moving correspondence EPE in native pixels."""
    if correspondence is None:
        raise ValueError("V2 Anchor requires correspondence")
    target = resize_feature_offset(
        correspondence["expected_offset"].detach(), displacement.shape[-2:]
    ).detach()
    prediction = displacement.clone()
    prediction[:, 0] *= max(displacement.shape[-2] - 1, 1) / 2.0
    prediction[:, 1] *= max(displacement.shape[-1] - 1, 1) / 2.0
    mask = foreground if foreground.ndim == 4 else foreground[:, None]
    candidate_valid = correspondence.get("candidate_valid")
    if candidate_valid is None:
        center = correspondence.get("center")
        lattice = correspondence.get("lattice")
        if center is None or lattice is None:
            raise ValueError(
                "correspondence must provide candidate_valid or center+lattice"
            )
        candidate_valid = candidate_validity(center.detach(), lattice.detach())
    if candidate_valid.ndim != 4:
        raise ValueError(
            "correspondence candidate_valid is malformed: "
            f"shape={tuple(candidate_valid.shape)}"
        )
    has_candidate = F.interpolate(
        candidate_valid.any(1, keepdim=True).float(),
        size=displacement.shape[-2:], mode="nearest",
    ).bool().squeeze(1)
    height, width = displacement.shape[-2:]
    shift_y = max(int(round(height * shift_fraction)), 1)
    shift_x = max(int(round(width * shift_fraction)), 1)
    if target_mode == "spatial_shift":
        target = torch.roll(target, shifts=(shift_y, shift_x), dims=(-2, -1))
        has_candidate = torch.roll(
            has_candidate, shifts=(shift_y, shift_x), dims=(-2, -1)
        )
    elif target_mode != "correct":
        raise ValueError(f"unknown Anchor target mode: {target_mode}")
    yy, xx = torch.meshgrid(
        torch.arange(height, device=target.device, dtype=target.dtype),
        torch.arange(width, device=target.device, dtype=target.dtype), indexing="ij",
    )
    endpoint_valid = ((yy[None] + target[:, 0] >= 0) &
                      (yy[None] + target[:, 0] <= height - 1) &
                      (xx[None] + target[:, 1] >= 0) &
                      (xx[None] + target[:, 1] <= width - 1))
    valid_bool = mask.bool().squeeze(1) & has_candidate & endpoint_valid
    if not bool(valid_bool.any()):
        raise ValueError("Anchor has no valid foreground correspondence")
    valid = valid_bool.to(displacement.dtype)
    epe = (prediction - target).square().sum(1).clamp_min(1e-12).sqrt()
    loss = (epe * valid).sum() / valid.sum()
    target_magnitude = (
        target.square().sum(1).clamp_min(1e-12).sqrt() * valid
    ).sum() / valid.sum()
    prediction_magnitude = (
        prediction.square().sum(1).clamp_min(1e-12).sqrt() * valid
    ).sum() / valid.sum()
    foreground_count = mask.bool().sum().clamp_min(1)
    return {
        "loss": loss,
        "target_magnitude": target_magnitude,
        "prediction_magnitude": prediction_magnitude,
        "valid_fraction_image": valid.mean(),
        "valid_fraction_foreground": valid.sum() / foreground_count,
        "shuffle_shift_y_px": target.new_tensor(
            float(shift_y if target_mode == "spatial_shift" else 0)
        ),
        "shuffle_shift_x_px": target.new_tensor(
            float(shift_x if target_mode == "spatial_shift" else 0)
        ),
    }


@torch.no_grad()
def calibrate_anchor_weight(opt, model, stack, transform, ldm, latent_mse,
                            train_loader):
    """Freeze lambda from a deterministic multi-batch no-update preflight."""
    model.train()
    iterator = iter(train_loader)
    rng = random.Random(opt.data_seed)
    rows = []
    for calibration_index in range(opt.anchor_calibration_batches):
        step = calibration_index + 1
        batch, iterator = next_batch(iterator, train_loader)
        images = batch[0].cuda().float()
        patient, slice_id = int(batch[1][0]), int(batch[2][0])
        pairs = sampled_directed_pairs(opt.graph_mode, rng)
        losses, outputs, source_masks, target_masks, anchors = [], [], [], [], []
        for pair_index, (source_phase, target_phase) in enumerate(pairs):
            source, target = images[:, source_phase], images[:, target_phase]
            foreground = body_mask(target, opt.fg_thr)
            output, _, _, correspondence = forward_pair(
                opt, model, stack, transform, source, target,
                stable_seed(
                    "train_noise", opt.seed, step, patient, slice_id,
                    source_phase, target_phase, pair_index,
                ),
                stable_seed(
                    "train_shuffle", opt.seed, step, patient, slice_id,
                    source_phase, target_phase, pair_index,
                ), return_correspondence=True,
            )
            target_latent = ldm.get_first_stage_encoding(
                ldm.encode_first_stage(target)
            ).detach()
            loss, _ = base_loss(
                opt, output, target, foreground, ldm, target_latent, latent_mse
            )
            losses.append(loss)
            outputs.append(output)
            source_masks.append(body_mask(source, opt.fg_thr))
            target_masks.append(foreground)
            anchors.append(anchor_loss_native(
                output["displacement"], correspondence, foreground
            )["loss"])
        inverse = losses[0].new_zeros(())
        if opt.graph_mode != "reference_only":
            terms = []
            for index in (0, 2):
                term, _, _, _, _ = inverse_consistency(
                    outputs[index]["displacement"],
                    outputs[index + 1]["displacement"],
                    source_masks[index], target_masks[index],
                    opt.closure_epsilon_px,
                    overlap_aware=True, return_validity=True,
                )
                terms.append(term)
            inverse = torch.stack(terms).mean()
        old_total = torch.stack(losses).mean()
        if opt.graph_mode != "reference_only":
            old_total = old_total + opt.inverse_w * inverse
        anchor = torch.stack(anchors).mean()
        ratio = (
            opt.anchor_target_fraction * old_total.abs()
            / anchor.clamp_min(1e-8)
        )
        rows.append({
            "calibration_index": calibration_index,
            "patient": patient,
            "slice_id": slice_id,
            "edges": str(pairs),
            "old_total_loss": float(old_total),
            "anchor_loss_native_px": float(anchor),
            "lambda_candidate": float(ratio),
        })
    candidates = np.asarray([row["lambda_candidate"] for row in rows], dtype=np.float64)
    weight = float(np.median(candidates))
    if not np.isfinite(weight) or weight <= 0:
        raise RuntimeError(f"invalid calibrated anchor weight: {weight}")
    return weight, {
        "version": "XCATV2AnchorFromScratchCalibrationV1.0",
        "batches": opt.anchor_calibration_batches,
        "target_fraction": opt.anchor_target_fraction,
        "aggregation": "median of per-batch target_fraction*abs(old_loss)/anchor_epe",
        "anchor_weight_max": weight,
        "candidate_min": float(candidates.min()),
        "candidate_q25": float(np.quantile(candidates, .25)),
        "candidate_median": float(np.median(candidates)),
        "candidate_q75": float(np.quantile(candidates, .75)),
        "candidate_max": float(candidates.max()),
        "rows": rows,
    }


@torch.no_grad()
def validate(opt, model, stack, transform, loader, step):
    model.eval()
    rows = []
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
                output, cost_audit, encoder_audit, correspondence = forward_pair(
                    opt, model, stack, transform, moving, fixed, seed, shuffle_seed,
                    return_correspondence=True,
                )
                reverse, _, _ = forward_pair(
                    opt, model, stack, transform, fixed, moving,
                    stable_seed("validation_noise", opt.seed, patient, slice_id, 0, phase),
                    stable_seed("validation_shuffle", opt.seed, patient, slice_id, 0, phase),
                )
                displacement, warped = output["displacement"], output["warped"]
                source_mask, target_mask = body_mask(moving, opt.fg_thr), body_mask(fixed, opt.fg_thr)
                _, source_closure, target_closure, source_valid, target_valid = inverse_consistency(
                    displacement, reverse["displacement"], source_mask, target_mask,
                    opt.closure_epsilon_px, overlap_aware=True, return_validity=True,
                )
                inverse_rms = .5 * (
                    field_rms_px(source_closure, mask=source_valid)
                    + field_rms_px(target_closure, mask=target_valid)
                )
                foreground = body_mask(fixed, opt.fg_thr)
                anchor_audit = anchor_loss_native(
                    displacement, correspondence, foreground
                )
                negative, folds, minimum = jacobian_values(displacement)[0]
                row = {
                    "patient": patient, "slice_id": slice_id, "phase": phase,
                    "foreground_ncc": float(1 - ncc_loss(fixed, warped, mask=foreground).item()),
                    "foreground_mse": float(masked_mse(warped, fixed, foreground).item()),
                    "foreground_ncc_before": float(1 - ncc_loss(fixed, moving, mask=foreground).item()),
                    "foreground_mse_before": float(masked_mse(moving, fixed, foreground).item()),
                    "inverse_rms_px": inverse_rms, "neg_ratio": negative, "folds": folds,
                    "min_jac": minimum, "oob_ratio": oob_ratio(displacement),
                    "correspondence_message_norm": float(encoder_audit["message_norm"]),
                    "cc_message_norm": float(encoder_audit["message_norm"]),
                    "cc_global_skip_norm": float(encoder_audit["global_skip_norm"]),
                    "cc_latent_skip_norm": float(encoder_audit["latent_skip_norm"]),
                    "old_lwca_called": float(encoder_audit["old_lwca_called"]),
                    "semantic_logit_std": float(encoder_audit["semantic_logit_std"]),
                    "geometry_logit_std": float(encoder_audit["geometry_logit_std"]),
                    "geometry_to_semantic_std_ratio": float(
                        encoder_audit["geometry_to_semantic_std_ratio"]
                    ),
                    "fixed_query_norm": float(encoder_audit["fixed_query_norm"]),
                    "context_query_norm": float(encoder_audit["context_query_norm"]),
                    "context_to_fixed_query_ratio": float(encoder_audit["context_to_fixed_query_ratio"]),
                    "attention_entropy": float(encoder_audit["attention_entropy"]),
                    "attention_valid_fraction": float(encoder_audit["valid_fraction"]),
                    "attention_valid_candidates_per_pixel": float(
                        encoder_audit["valid_candidates_per_pixel"]
                    ),
                    "attention_no_valid_pixel_fraction": float(
                        encoder_audit["no_valid_pixel_fraction"]
                    ),
                    "anchor_epe_px": float(anchor_audit["loss"]),
                    "anchor_target_magnitude_px": float(
                        anchor_audit["target_magnitude"]
                    ),
                    "anchor_prediction_magnitude_px": float(
                        anchor_audit["prediction_magnitude"]
                    ),
                    "anchor_valid_fraction_image": float(
                        anchor_audit["valid_fraction_image"]
                    ),
                    "anchor_valid_fraction_foreground": float(
                        anchor_audit["valid_fraction_foreground"]
                    ),
                }
                if cost_audit:
                    for key in (
                        "anchor_scale", "anchor_radius", "refine_scale",
                        "refine_radius", "fine_scale", "fine_radius",
                        "anchor_entropy", "refine_entropy", "fine_entropy",
                        "anchor_magnitude_scale2_px",
                        "refine_center_magnitude_scale1_px",
                        "refine_residual_magnitude_scale1_px",
                        "refine_final_magnitude_scale1_px",
                    ):
                        row[key] = float(cost_audit[key])
                    for key in (
                        "correct_valid_fraction", "applied_valid_fraction",
                        "correct_valid_candidates_per_pixel",
                        "applied_valid_candidates_per_pixel",
                        "correct_no_valid_pixel_fraction",
                        "applied_no_valid_pixel_fraction", "validity_match_abs_error",
                        "valid_count_exact_match_fraction", "shuffle_changed_fraction",
                        "shuffle_near_center_fraction", "shuffle_center_distance_mean",
                        "shuffle_singleton_fraction", "shuffle_minimum_center_distance",
                    ):
                        output_key = key if key.startswith("shuffle_") else f"shuffle_{key}"
                        row[output_key] = float(cost_audit[key])
                for organ in ("heart", "liver"):
                    moving_mask = load_mask(opt.mask_root, patient, phase, slice_id, organ, shape)
                    warped_mask = warp_binary_mask(moving_mask, displacement, transform)
                    metrics = anatomy_metrics(warped_mask, fixed_masks[organ])
                    before = anatomy_metrics(moving_mask, fixed_masks[organ])
                    row.update({f"{organ}_{key}": value for key, value in metrics.items()})
                    row.update({f"{organ}_{key}_before": value for key, value in before.items()})
                    ncc, mse = masked_similarity(fixed, warped, fixed_masks[organ])
                    ncc0, mse0 = masked_similarity(fixed, moving, fixed_masks[organ])
                    row.update({
                        f"{organ}_ncc": ncc, f"{organ}_mse": mse,
                        f"{organ}_ncc_before": ncc0, f"{organ}_mse_before": mse0,
                        f"{organ}_dice_gain": metrics["dice"] - before["dice"],
                        f"{organ}_assd_gain_px": before["assd_px"] - metrics["assd_px"],
                        f"{organ}_hd95_gain_px": before["hd95_px"] - metrics["hd95_px"],
                    })
                row["foreground_ncc_gain"] = row["foreground_ncc"] - row["foreground_ncc_before"]
                row["foreground_mse_gain"] = row["foreground_mse_before"] - row["foreground_mse"]
                rows.append(row)
    overall = summarize(rows)
    motion_threshold = float(np.quantile(
        [row["heart_centroid_px_before"] for row in rows], .75
    ))
    large_rows = [
        row for row in rows if row["heart_centroid_px_before"] >= motion_threshold
    ]
    large_summary = summarize(large_rows)
    for key, value in large_summary.items():
        overall[f"large_motion_{key}"] = value
    overall["large_motion_definition"] = "top quartile of unregistered heart centroid distance"
    overall["large_motion_threshold_centroid_px"] = motion_threshold
    overall.update({"step": step, "method": opt.method, "graph_mode": opt.graph_mode})
    model.train()
    return overall, rows


def checkpoint_payload(opt, model, optimizer, step, validation, best, stale):
    return {
        "version": EXPERIMENT_VERSION, "method": opt.method, "graph_mode": opt.graph_mode,
        "step": step, "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(), "validation": validation,
        "best_heart_dice": best, "stale_validations": stale,
        "ldm_sha256": sha256(opt.ldm_ckpt),
        "parent_descriptor_sha256": sha256(opt.parent_descriptor_ckpt),
        "descriptor_kill_sha256": sha256(opt.descriptor_kill_ckpt),
        "initial_checkpoint_sha256": sha256(opt.initial_checkpoint),
        "split": {key: list(value) for key, value in SPLITS.items()},
        "options": vars(opt),
    }


def main():
    opt = options()
    anchor1_reference = verify_anchor1_reference(opt)
    assert_split(TRAIN_PATIENTS, "train")
    assert_split(VAL_PATIENTS, "val")
    if tuple(LOCKED_TEST_PATIENTS) != (4,):
        raise RuntimeError("the locked XCAT test-patient contract changed")
    if opt.bs != 1:
        raise ValueError("bs must be 1: shuffle identity and validity matching are per pair")
    seed_everything(opt.seed)
    rng = random.Random(opt.data_seed)
    save = Path(opt.save_root) / opt.method
    if save.exists() and any(save.glob("step_*.pth")):
        raise RuntimeError(
            f"from-scratch V2 refuses an existing trained directory: {save}"
        )
    save.mkdir(parents=True, exist_ok=True)
    train_loader = Data.DataLoader(
        XCATGraphSequenceDataset(opt.data_root, "train", flip=True), batch_size=opt.bs,
        shuffle=True, num_workers=opt.num_workers, collate_fn=collate_sequences,
        generator=torch.Generator().manual_seed(opt.data_seed),
    )
    val_loader = Data.DataLoader(
        XCATGraphSequenceDataset(opt.data_root, "val", flip=False), batch_size=1,
        shuffle=False, num_workers=opt.num_workers, collate_fn=collate_sequences,
    )
    iterator = iter(train_loader)
    ldm = load_ldm(opt.ldm_config, opt.ldm_ckpt)
    freeze(ldm)
    stack = FrozenDescriptorStack(
        ldm, opt.parent_descriptor_ckpt, opt.descriptor_kill_ckpt,
        opt.descriptor_audit_summary,
        opt.descriptor_method, torch.device("cuda"),
    )
    base = LDMMorph(256, 384, 640, 896, use_ldm=True, use_motion_film=False)
    backbone = CorrespondenceConditionedLDMMorph(
        base, opt.method, pair_score_channels=256
    )
    model = CorrespondenceConditionedDiffeomorphic(
        backbone, opt.integration_steps, opt.velocity_limit
    ).cuda()
    initial = torch.load(opt.initial_checkpoint, map_location="cpu")
    expected = {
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
    for key, value in expected.items():
        if initial.get(key) != value:
            raise RuntimeError(f"initial checkpoint {key} mismatch: {initial.get(key)} != {value}")
    model.load_state_dict(initial["model_state_dict"], strict=True)
    transform = SpatialTransform().cuda().eval()
    freeze(transform)
    latent_mse = MSE().loss
    start_step, best, stale = 1, -float("inf"), 0

    if opt.method != "v2_swin_context_r1":
        raise ValueError("from-scratch Anchor is frozen to v2_swin_context_r1")
    if not (0 < opt.anchor_target_fraction < .5):
        raise ValueError("anchor_target_fraction must be in (0, .5)")
    if opt.anchor_warmup_steps < 1 or opt.anchor_calibration_batches < 4:
        raise ValueError("warmup must be positive and calibration needs at least 4 batches")

    computed_anchor1_weight, computed_calibration = calibrate_anchor_weight(
        opt, model, stack, transform, ldm, latent_mse, train_loader
    )
    anchor1_calibration = json.loads(
        Path(opt.anchor1_calibration).read_text(encoding="utf-8")
    )
    baseline_anchor_weight = float(anchor1_calibration["anchor_weight_max"])
    relative_calibration_error = abs(
        computed_anchor1_weight - baseline_anchor_weight
    ) / max(abs(baseline_anchor_weight), 1e-12)
    if relative_calibration_error > 1e-5:
        raise RuntimeError(
            "Anchor1 calibration did not reproduce: "
            f"computed={computed_anchor1_weight}, stored={baseline_anchor_weight}, "
            f"relative_error={relative_calibration_error}"
        )
    expected_multiplier = 2.0 if opt.anchor_ablation_mode == "strong" else 1.0
    if abs(opt.anchor_weight_multiplier - expected_multiplier) > 1e-12:
        raise RuntimeError(
            f"{opt.anchor_ablation_mode} requires multiplier={expected_multiplier}, "
            f"got {opt.anchor_weight_multiplier}"
        )
    anchor_weight_max = baseline_anchor_weight * opt.anchor_weight_multiplier
    calibration = {
        "version": "XCATAnchorDoseShuffleAblationCalibrationV1.0",
        "anchor_ablation_mode": opt.anchor_ablation_mode,
        "anchor1_calibration_path": str(Path(opt.anchor1_calibration).resolve()),
        "anchor1_calibration_sha256": sha256(opt.anchor1_calibration),
        "stored_anchor1_weight": baseline_anchor_weight,
        "recomputed_anchor1_weight": computed_anchor1_weight,
        "relative_reproduction_error": relative_calibration_error,
        "weight_multiplier": opt.anchor_weight_multiplier,
        "anchor_weight_max": anchor_weight_max,
        "computed_calibration_audit": computed_calibration,
    }
    (save / "anchor_weight_calibration.json").write_text(
        json.dumps(calibration, indent=2), encoding="utf-8"
    )

    # Run the exact full validation path before spending any training budget.
    # The formal model, RNG, loader, and optimizer are rebuilt below.
    preflight_validation, preflight_rows = validate(
        opt, model, stack, transform, val_loader, step=0
    )
    expected_validation_pairs = 19 * 9
    if len(preflight_rows) != expected_validation_pairs:
        raise RuntimeError(
            "validation preflight pair-count mismatch: "
            f"{len(preflight_rows)} != {expected_validation_pairs}"
        )
    required_validation_metrics = (
        "heart_dice", "heart_assd_px", "heart_hd95_px",
        "large_motion_heart_dice", "large_motion_heart_assd_px",
        "large_motion_heart_hd95_px", "neg_ratio", "min_jac",
    )
    for key in required_validation_metrics:
        value = float(preflight_validation[key])
        if not np.isfinite(value):
            raise RuntimeError(
                f"validation preflight produced non-finite {key}: {value}"
            )
    preflight_payload = {
        "status": "pass",
        "purpose": "full validation-path preflight before formal step 1",
        "formal_training_state_reset_afterwards": True,
        "summary": preflight_validation,
        "by_phase": summarize_by_phase(preflight_rows),
        "per_pair": preflight_rows,
    }
    (save / "validation_preflight_step0.json").write_text(
        json.dumps(preflight_payload, indent=2), encoding="utf-8"
    )
    print("[Validation preflight PASS]", {
        "pairs": len(preflight_rows),
        **{key: preflight_validation[key] for key in required_validation_metrics},
    })

    # Calibration must not alter the formal run's state or sample order.
    model.load_state_dict(initial["model_state_dict"], strict=True)
    seed_everything(opt.seed)
    rng = random.Random(opt.data_seed)
    train_loader = Data.DataLoader(
        XCATGraphSequenceDataset(opt.data_root, "train", flip=True), batch_size=opt.bs,
        shuffle=True, num_workers=opt.num_workers, collate_fn=collate_sequences,
        generator=torch.Generator().manual_seed(opt.data_seed),
    )
    iterator = iter(train_loader)
    optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr)

    protocol = {
        "version": EXPERIMENT_VERSION, "method": opt.method, "graph_mode": opt.graph_mode,
        "graph": graph_audit()[opt.graph_mode],
        "split": {key: list(value) for key, value in SPLITS.items()},
        "test_patient_4_locked": True,
        "descriptor_method": opt.descriptor_method,
        "architecture_change": "replace only lwca1: Fixed-raw-LDM plus zero-init pair-Swin Query, correspondence-sampled Moving-raw-LDM K/V",
        "training_origin": "random_step0_no_registration_continuation",
        "v1_5000_checkpoint_loaded": False,
        "unchanged_components": [
            "frozen PET-LDM", "frozen geometry descriptor", "LWSA/Swin structure",
            "lwca2/3/4", "decoder", "SVF head",
            "base image/latent/smooth/inverse registration losses",
        ],
        "intended_loss_change": (
            "correct Dense Anchor EPE weight doubled relative to Anchor1"
            if opt.anchor_ablation_mode == "strong"
            else "Anchor1-weight EPE target replaced by structured wrong correspondence"
        ),
        "primary_comparison": "same fixed step; large-motion Heart Dice/ASSD then overall Heart Dice",
        "checkpoint_selection_metric_secondary": "validation patient-2 mean heart Dice",
        "pairs_per_step": 4, "smth_labda": opt.smth_labda,
        "inverse_w": opt.inverse_w, "model_seed": opt.seed, "data_seed": opt.data_seed,
        "trainable_parameters": parameter_count(model),
        "cc_lwca_trainable_parameters": parameter_count(backbone.finest_fusion)
        - parameter_count(backbone.finest_fusion.base_lwca),
        "ldm_sha256": sha256(opt.ldm_ckpt),
        "parent_descriptor_sha256": sha256(opt.parent_descriptor_ckpt),
        "descriptor_kill_sha256": sha256(opt.descriptor_kill_ckpt),
        "descriptor_fixed_step_audit_sha256": stack.fixed_step_audit_sha256,
        "descriptor_selected_state_key": stack.selected_state_key,
        "descriptor_selected_state_sha256": stack.selected_state_sha256,
        "descriptor_audited_selected_state_sha256": stack.audited_selected_state_sha256,
        "descriptor_selected_state_exact_match": True,
        "descriptor_checkpoint_file_exact_match": stack.checkpoint_file_exact_match,
        "descriptor_continued_control_sha256": stack.continued_control_sha256,
        "descriptor_equivariant_count_sha256": stack.equivariant_count_sha256,
        "initial_checkpoint_sha256": sha256(opt.initial_checkpoint),
        "bit_exact_shared_initialization": True,
        "explicit_raw_tap_extraction": True,
        "finest_pair_ldm_bypass_removed": True,
        "anchor_weight_max": anchor_weight_max,
        "anchor_weight_calibration": calibration,
        "anchor_ablation_mode": opt.anchor_ablation_mode,
        "anchor1_calibration_sha256": sha256(opt.anchor1_calibration),
        "anchor_weight_multiplier": opt.anchor_weight_multiplier,
        "anchor1_reference": anchor1_reference,
        "anchor_target_mode": (
            "spatial_shift" if opt.anchor_ablation_mode == "shuffle" else "correct"
        ),
        "shuffle_definition": (
            "circular spatial shift of descriptor target and valid mask by one quarter image"
            if opt.anchor_ablation_mode == "shuffle" else "none"
        ),
        "anchor_target_detached": True,
        "anchor_units": "native pixels [dy, dx]",
        "anchor_warmup_steps": opt.anchor_warmup_steps,
        "full_validation_preflight_before_step1": True,
        "validation_preflight_pairs": 171,
        "validation_preflight_artifact": "validation_preflight_step0.json",
        "post_calibration_state_reset": True,
    }
    (save / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    stop_reason = "maximum_steps"
    for step in range(start_step, opt.max_steps + 1):
        batch, iterator = next_batch(iterator, train_loader)
        images = batch[0].cuda().float()
        patient, slice_id = int(batch[1][0]), int(batch[2][0])
        pairs = sampled_directed_pairs(opt.graph_mode, rng)
        optimizer.zero_grad(set_to_none=True)
        losses, metrics, outputs, source_masks, target_masks = [], [], [], [], []
        cost_audits, encoder_audits, anchor_audits = [], [], []
        correct_anchor_audits = []
        for pair_index, (source_phase, target_phase) in enumerate(pairs):
            source, target = images[:, source_phase], images[:, target_phase]
            foreground = body_mask(target, opt.fg_thr)
            output, cost_audit, encoder_audit, correspondence = forward_pair(
                opt, model, stack, transform, source, target,
                stable_seed(
                    "train_noise", opt.seed, step, patient, slice_id,
                    source_phase, target_phase, pair_index,
                ),
                stable_seed(
                    "train_shuffle", opt.seed, step, patient, slice_id,
                    source_phase, target_phase, pair_index,
                ), return_correspondence=True,
            )
            target_latent = ldm.get_first_stage_encoding(ldm.encode_first_stage(target)).detach()
            loss, values = base_loss(
                opt, output, target, foreground, ldm, target_latent, latent_mse
            )
            losses.append(loss)
            metrics.append(values)
            outputs.append(output)
            source_masks.append(body_mask(source, opt.fg_thr))
            target_masks.append(foreground)
            cost_audits.append(cost_audit)
            encoder_audits.append(encoder_audit)
            anchor_audits.append(anchor_loss_native(
                output["displacement"], correspondence, foreground,
                target_mode=(
                    "spatial_shift"
                    if opt.anchor_ablation_mode == "shuffle" else "correct"
                ),
                shift_fraction=opt.shuffle_shift_fraction,
            ))
            correct_anchor_audits.append(anchor_loss_native(
                output["displacement"], correspondence, foreground,
                target_mode="correct",
                shift_fraction=opt.shuffle_shift_fraction,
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
                rms_values.append(.5 * (field_rms_px(sc, mask=sv) + field_rms_px(tc, mask=tv)))
            inverse = torch.stack(terms).mean()
            inverse_rms = float(np.mean(rms_values))
        total = torch.stack(losses).mean()
        if opt.graph_mode != "reference_only":
            total = total + opt.inverse_w * inverse
        anchor_mean = torch.stack([item["loss"] for item in anchor_audits]).mean()
        anchor_weight = anchor_weight_max * min(
            float(step) / float(opt.anchor_warmup_steps), 1.0
        )
        total = total + anchor_weight * anchor_mean
        total.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), opt.grad_clip)
        if not torch.isfinite(gradient):
            raise FloatingPointError(f"nonfinite gradient at step {step}")
        optimizer.step()

        if step == 1 or step % opt.log_interval == 0:
            present_cost = [item for item in cost_audits if item]
            record = {
                "step": step, "method": opt.method, "loss": float(total.detach()),
                "old_loss_before_anchor": float(
                    (total - anchor_weight * anchor_mean).detach()
                ),
                "anchor_weight": anchor_weight,
                "anchor_weight_max": anchor_weight_max,
                "anchor_warmup_fraction": min(
                    float(step) / float(opt.anchor_warmup_steps), 1.0
                ),
                "anchor_loss_unweighted_px": float(anchor_mean.detach()),
                "anchor_loss_correct_target_px": float(torch.stack([
                    item["loss"] for item in correct_anchor_audits
                ]).mean().detach()),
                "anchor_target_mode": (
                    "spatial_shift"
                    if opt.anchor_ablation_mode == "shuffle" else "correct"
                ),
                "anchor_loss_weighted": float((anchor_weight * anchor_mean).detach()),
                "anchor_target_magnitude_px": float(torch.stack([
                    item["target_magnitude"] for item in anchor_audits
                ]).mean()),
                "anchor_prediction_magnitude_px": float(torch.stack([
                    item["prediction_magnitude"] for item in anchor_audits
                ]).mean()),
                "anchor_valid_fraction_image": float(torch.stack([
                    item["valid_fraction_image"] for item in anchor_audits
                ]).mean()),
                "anchor_valid_fraction_foreground": float(torch.stack([
                    item["valid_fraction_foreground"] for item in anchor_audits
                ]).mean()),
                "anchor_shuffle_shift_y_px": float(torch.stack([
                    item["shuffle_shift_y_px"] for item in anchor_audits
                ]).mean()),
                "anchor_shuffle_shift_x_px": float(torch.stack([
                    item["shuffle_shift_x_px"] for item in anchor_audits
                ]).mean()),
                "image_loss": float(torch.stack([item["image"] for item in metrics]).mean()),
                "latent_loss": float(torch.stack([item["latent"] for item in metrics]).mean()),
                "velocity_smooth": float(torch.stack([item["smooth"] for item in metrics]).mean()),
                "inverse_loss": float(inverse.detach()), "inverse_rms_px": inverse_rms,
                "cc_message_norm": float(torch.stack([
                    item["message_norm"] for item in encoder_audits
                ]).mean()),
                "cc_global_skip_norm": float(torch.stack([
                    item["global_skip_norm"] for item in encoder_audits
                ]).mean()),
                "cc_latent_skip_norm": float(torch.stack([
                    item["latent_skip_norm"] for item in encoder_audits
                ]).mean()),
                "old_lwca_called": float(torch.stack([
                    item["old_lwca_called"] for item in encoder_audits
                ]).mean()),
                "posterior_bias_scale": float(torch.stack([
                    item["posterior_scale"] for item in encoder_audits
                ]).mean()),
                "semantic_logit_std": float(torch.stack([
                    item["semantic_logit_std"] for item in encoder_audits
                ]).mean()),
                "geometry_logit_std": float(torch.stack([
                    item["geometry_logit_std"] for item in encoder_audits
                ]).mean()),
                "geometry_to_semantic_std_ratio": float(torch.stack([
                    item["geometry_to_semantic_std_ratio"] for item in encoder_audits
                ]).mean()),
                "fixed_query_norm": float(torch.stack([
                    item["fixed_query_norm"] for item in encoder_audits
                ]).mean()),
                "context_query_norm": float(torch.stack([
                    item["context_query_norm"] for item in encoder_audits
                ]).mean()),
                "context_to_fixed_query_ratio": float(torch.stack([
                    item["context_to_fixed_query_ratio"] for item in encoder_audits
                ]).mean()),
                "attention_entropy": float(torch.stack([
                    item["attention_entropy"] for item in encoder_audits
                ]).mean()),
                "attention_valid_fraction": float(torch.stack([
                    item["valid_fraction"] for item in encoder_audits
                ]).mean()),
                "attention_valid_candidates_per_pixel": float(torch.stack([
                    item["valid_candidates_per_pixel"] for item in encoder_audits
                ]).mean()),
                "attention_no_valid_pixel_fraction": float(torch.stack([
                    item["no_valid_pixel_fraction"] for item in encoder_audits
                ]).mean()),
                "center_magnitude_feature_px": 0.0 if not present_cost else float(torch.stack([
                    item["center_magnitude"] for item in present_cost
                ]).mean()),
                "residual_magnitude_feature_px": 0.0 if not present_cost else float(torch.stack([
                    item["residual_magnitude"] for item in present_cost
                ]).mean()),
                "anchor_scale": 0.0 if not present_cost else float(present_cost[0]["anchor_scale"]),
                "anchor_radius": 0.0 if not present_cost else float(present_cost[0]["anchor_radius"]),
                "refine_scale": 0.0 if not present_cost else float(present_cost[0]["refine_scale"]),
                "refine_radius": 0.0 if not present_cost else float(present_cost[0]["refine_radius"]),
                "fine_scale": 0.0 if not present_cost else float(present_cost[0]["fine_scale"]),
                "fine_radius": 0.0 if not present_cost else float(present_cost[0]["fine_radius"]),
                "anchor_entropy": 0.0 if not present_cost else float(torch.stack([
                    item["anchor_entropy"] for item in present_cost
                ]).mean()),
                "refine_entropy": 0.0 if not present_cost else float(torch.stack([
                    item["refine_entropy"] for item in present_cost
                ]).mean()),
                "fine_entropy": 0.0 if not present_cost else float(torch.stack([
                    item["fine_entropy"] for item in present_cost
                ]).mean()),
                "shuffle_correct_valid_fraction": 1.0 if not present_cost else float(torch.stack([
                    item["correct_valid_fraction"] for item in present_cost
                ]).mean()),
                "shuffle_applied_valid_fraction": 1.0 if not present_cost else float(torch.stack([
                    item["applied_valid_fraction"] for item in present_cost
                ]).mean()),
                "shuffle_correct_valid_candidates_per_pixel": 0.0 if not present_cost else float(torch.stack([
                    item["correct_valid_candidates_per_pixel"] for item in present_cost
                ]).mean()),
                "shuffle_applied_valid_candidates_per_pixel": 0.0 if not present_cost else float(torch.stack([
                    item["applied_valid_candidates_per_pixel"] for item in present_cost
                ]).mean()),
                "shuffle_validity_match_abs_error": 0.0 if not present_cost else float(torch.stack([
                    item["validity_match_abs_error"] for item in present_cost
                ]).mean()),
                "shuffle_valid_count_exact_match_fraction": 1.0 if not present_cost else float(torch.stack([
                    item["valid_count_exact_match_fraction"] for item in present_cost
                ]).mean()),
                "shuffle_changed_fraction": 0.0 if not present_cost else float(torch.stack([
                    item["shuffle_changed_fraction"] for item in present_cost
                ]).mean()),
                "shuffle_near_center_fraction": 0.0 if not present_cost else float(torch.stack([
                    item["shuffle_near_center_fraction"] for item in present_cost
                ]).mean()),
                "shuffle_center_distance_mean": 0.0 if not present_cost else float(torch.stack([
                    item["shuffle_center_distance_mean"] for item in present_cost
                ]).mean()),
                "shuffle_singleton_fraction": 0.0 if not present_cost else float(torch.stack([
                    item["shuffle_singleton_fraction"] for item in present_cost
                ]).mean()),
                "gradient_norm": float(gradient), "edges": str(pairs),
            }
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
            validation.update({
                "selection_score": score, "best_selection_score": best,
                "stale_validations": stale, "selection_improved": improved,
            })
            append_csv(save / "validation_log.csv", validation)
            (save / f"validation_step_{step:06d}.json").write_text(json.dumps({
                "summary": validation, "by_phase": summarize_by_phase(rows), "per_pair": rows,
            }, indent=2), encoding="utf-8")
            print("[Validation]", validation)
            if improved:
                torch.save(
                    checkpoint_payload(opt, model, optimizer, step, validation, best, stale),
                    save / "best_val_heart.pth",
                )
        if step % opt.checkpoint_interval == 0 or step == opt.max_steps:
            torch.save(
                checkpoint_payload(opt, model, optimizer, step, validation, best, stale),
                save / f"step_{step:06d}.pth",
            )
        if (validation is not None and opt.early_stop_patience > 0
                and stale >= opt.early_stop_patience):
            stop_reason = f"no_heart_dice_improvement_{stale}_validations"
            break
    (save / "training_complete.json").write_text(json.dumps({
        "method": opt.method, "stopped_step": step, "stop_reason": stop_reason,
        "best_heart_dice": best, "primary_checkpoint": "best_val_heart.pth",
    }, indent=2), encoding="utf-8")
    print("[Done]", save)


if __name__ == "__main__":
    main()
