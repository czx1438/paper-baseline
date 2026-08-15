#!/usr/bin/env python3
"""Patient2 descriptor-to-registration Heart-boundary transition audit."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data as Data
from scipy import ndimage, stats

from TransModels.XCATAnchorAblationLWCAV1 import (
    CorrespondenceConditionedDiffeomorphic,
    CorrespondenceConditionedLDMMorph,
)
from TransModels.LDMMorph import LDMMorph
from train_xcat_anchor_dose_shuffle_v1 import FrozenDescriptorStack
from train_xcat_phase_graph_registration_v1 import freeze
from utils.utils import SpatialTransform
from xcat_anatomy_metrics_v1 import anatomy_metrics, warp_binary_mask
from xcat_cc_lwca_common_v1 import candidate_validity, resize_feature_offset, stable_seed
from xcat_phase_graph_common_v1 import (
    XCATGraphSequenceDataset,
    collate_sequences,
    load_mask,
)
from xcat_registration_runtime_v1 import load_ldm, seed_everything


VERSION = "XCATRealDescriptorRegistrationAnatomyTransitionAuditV1.1"
PATIENT = 2
PAIRS = 171
THRESHOLD_PX = 2.0
LARGE_MOTION_THRESHOLD_PX = 21.540577046975454
MODELS = ("v2", "anchor1", "strong")


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--v2_checkpoint", required=True)
    p.add_argument("--anchor1_checkpoint", required=True)
    p.add_argument("--strong_checkpoint", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--mask_root", required=True)
    p.add_argument("--ldm_config", required=True)
    p.add_argument("--ldm_ckpt", required=True)
    p.add_argument("--parent_descriptor_ckpt", required=True)
    p.add_argument("--descriptor_kill_ckpt", required=True)
    p.add_argument("--descriptor_audit_summary", required=True)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--step", type=int, default=5000)
    p.add_argument("--seed", type=int, default=20260808)
    p.add_argument("--bootstrap_samples", type=int, default=2000)
    p.add_argument("--num_workers", type=int, default=0)
    return p.parse_args()


def surface(mask):
    mask = np.asarray(mask, bool)
    return mask & ~ndimage.binary_erosion(mask)


def displacement_to_pixels(displacement):
    value = displacement.detach().clone()
    value[:, 0] *= max(value.shape[-2] - 1, 1) / 2.0
    value[:, 1] *= max(value.shape[-1] - 1, 1) / 2.0
    return value


def boundary_error_map(moving_mask, offset_px):
    field = offset_px[0].detach().cpu().numpy()
    height, width = field.shape[-2:]
    yy, xx = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    raw_y, raw_x = yy + field[0], xx + field[1]
    clipped_y = np.clip(raw_y, 0.0, height - 1.0)
    clipped_x = np.clip(raw_x, 0.0, width - 1.0)
    valid = (
        (raw_y >= 0.0) & (raw_y <= height - 1.0)
        & (raw_x >= 0.0) & (raw_x <= width - 1.0)
    )
    moving_boundary = surface(moving_mask)
    if not moving_boundary.any():
        raise RuntimeError("Moving Heart boundary is empty")
    distance = ndimage.distance_transform_edt(~moving_boundary)
    inside = ndimage.map_coordinates(
        distance, [clipped_y, clipped_x], order=1, mode="nearest"
    )
    outside = np.hypot(raw_y - clipped_y, raw_x - clipped_x)
    return (inside + outside).astype(np.float32), valid


def endpoint_coordinates(offset_px):
    field = offset_px[0].detach().cpu().numpy()
    height, width = field.shape[-2:]
    yy, xx = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    return (yy + field[0]).astype(np.float32), (xx + field[1]).astype(np.float32)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def model_from_checkpoint(path, expected_step):
    payload = torch.load(path, map_location="cpu")
    if str(payload.get("method")) != "v2_swin_context_r1":
        raise RuntimeError(f"Unexpected method in {path}: {payload.get('method')}")
    if int(payload.get("step", -1)) != expected_step:
        raise RuntimeError(
            f"Checkpoint step mismatch in {path}: {payload.get('step')} != {expected_step}"
        )
    saved = payload.get("options", {})
    base = LDMMorph(256, 384, 640, 896, use_ldm=True, use_motion_film=False)
    backbone = CorrespondenceConditionedLDMMorph(
        base, "v2_swin_context_r1", pair_score_channels=256
    )
    model = CorrespondenceConditionedDiffeomorphic(
        backbone,
        int(saved.get("integration_steps", 6)),
        float(saved.get("velocity_limit", .25)),
    ).cuda().eval()
    model.load_state_dict(payload["model_state_dict"], strict=True)
    freeze(model)
    return model, payload


def model_forward(model, moving, fixed, scores, semantics, correspondence):
    output = model(
        moving, fixed, *scores, correspondence=correspondence,
        moving_semantic=semantics["moving"], fixed_semantic=semantics["fixed"],
    )
    return displacement_to_pixels(output["displacement"])


def checkpoint_fairness(payloads, opt):
    fields = (
        "seed", "data_seed", "graph_mode", "bs", "lr", "t_enc",
        "candidate_chunk", "fg_thr", "beta", "smth_labda", "inverse_w",
        "closure_epsilon_px", "integration_steps", "velocity_limit",
        "grad_clip", "loss_type", "max_steps", "validation_interval",
        "early_stop_patience", "early_stop_min_delta", "descriptor_method",
    )
    mismatches = []
    for field in fields:
        values = {
            name: payload.get("options", {}).get(field, payload.get(field))
            for name, payload in payloads.items()
        }
        if len({json.dumps(value, sort_keys=True) for value in values.values()}) != 1:
            mismatches.append({"field": field, "values": values})
    provenance = {}
    for field in (
        "initial_checkpoint_sha256", "ldm_sha256",
        "parent_descriptor_sha256", "descriptor_kill_sha256",
    ):
        values = {name: payload.get(field) for name, payload in payloads.items()}
        present = [value for value in values.values() if value is not None]
        provenance[field] = values
        if len(present) != len(payloads) or len(set(present)) != 1:
            mismatches.append({"field": field, "values": values})
    runtime_files = {
        "ldm_sha256": opt.ldm_ckpt,
        "parent_descriptor_sha256": opt.parent_descriptor_ckpt,
        "descriptor_kill_sha256": opt.descriptor_kill_ckpt,
    }
    runtime_hashes = {name: file_sha256(path) for name, path in runtime_files.items()}
    for field, actual in runtime_hashes.items():
        recorded = {name: payload.get(field) for name, payload in payloads.items()}
        if any(value != actual for value in recorded.values()):
            mismatches.append({
                "field": f"runtime_{field}", "actual": actual, "recorded": recorded,
            })
    strong_options = payloads["strong"].get("options", {})
    if strong_options.get("anchor_ablation_mode") != "strong" or float(
        strong_options.get("anchor_weight_multiplier", -1)
    ) != 2.0:
        mismatches.append({"field": "strong_ablation_contract", "values": strong_options})
    if mismatches:
        raise RuntimeError(f"Checkpoint fairness/provenance mismatch: {mismatches}")
    return {
        "status": "pass", "locked_fields": list(fields),
        "checkpoint_provenance": provenance, "runtime_file_sha256": runtime_hashes,
    }


def transition_metrics(descriptor_error, registration_error):
    descriptor_compatible = descriptor_error < THRESHOLD_PX
    registration_compatible = registration_error < THRESHOLD_PX
    compatible_points = int(descriptor_compatible.sum())
    incompatible_points = int((~descriptor_compatible).sum())
    total = max(descriptor_error.size, 1)
    categories = {
        "preserved_anatomy_compatibility": descriptor_compatible & registration_compatible,
        "lost_anatomy_compatibility": descriptor_compatible & ~registration_compatible,
        "recovered_anatomy_compatibility": ~descriptor_compatible & registration_compatible,
        "unresolved_anatomy_incompatibility": ~descriptor_compatible & ~registration_compatible,
    }
    compatible_rate = lambda key: (
        float(categories[key].sum() / compatible_points)
        if compatible_points else float("nan")
    )
    incompatible_rate = lambda key: (
        float(categories[key].sum() / incompatible_points)
        if incompatible_points else float("nan")
    )
    return {
        "points": int(descriptor_error.size),
        "descriptor_anatomy_compatible_points": compatible_points,
        "descriptor_anatomy_incompatible_points": incompatible_points,
        **{f"{name}_points": int(mask.sum()) for name, mask in categories.items()},
        "preserved_rate_given_descriptor_compatible": compatible_rate(
            "preserved_anatomy_compatibility"
        ),
        "lost_rate_given_descriptor_compatible": compatible_rate(
            "lost_anatomy_compatibility"
        ),
        "recovered_rate_given_descriptor_incompatible": incompatible_rate(
            "recovered_anatomy_compatibility"
        ),
        "unresolved_rate_given_descriptor_incompatible": incompatible_rate(
            "unresolved_anatomy_incompatibility"
        ),
        **{f"all_point_fraction_{name}": float(mask.sum() / total)
           for name, mask in categories.items()},
        "descriptor_boundary_error_mean_px": float(descriptor_error.mean()),
        "registration_boundary_error_mean_px": float(registration_error.mean()),
        "mean_anatomy_gain_px": float((descriptor_error - registration_error).mean()),
        "median_anatomy_gain_px": float(np.median(descriptor_error - registration_error)),
        "registration_improved_fraction": float(np.mean(registration_error < descriptor_error)),
        "registration_worsened_fraction": float(np.mean(registration_error > descriptor_error)),
    }


def weighted_aggregate(rows, model, subset):
    selected = [row for row in rows if subset(row)]
    if not selected:
        raise RuntimeError("Empty aggregate subset")
    compatible = sum(
        row[f"{model}_descriptor_anatomy_compatible_points"] for row in selected
    )
    incompatible = sum(
        row[f"{model}_descriptor_anatomy_incompatible_points"] for row in selected
    )
    points = sum(row[f"{model}_points"] for row in selected)

    def weighted(key, denominator_key):
        valid = [row for row in selected if np.isfinite(row[f"{model}_{key}"])]
        denominator = sum(row[f"{model}_{denominator_key}"] for row in valid)
        if denominator == 0:
            return float("nan")
        numerator = sum(
            row[f"{model}_{key}"] * row[f"{model}_{denominator_key}"] for row in valid
        )
        return float(numerator / denominator)

    point_keys = (
        "descriptor_boundary_error_mean_px", "registration_boundary_error_mean_px",
        "mean_anatomy_gain_px", "registration_improved_fraction",
        "registration_worsened_fraction",
        "all_point_fraction_preserved_anatomy_compatibility",
        "all_point_fraction_lost_anatomy_compatibility",
        "all_point_fraction_recovered_anatomy_compatibility",
        "all_point_fraction_unresolved_anatomy_incompatibility",
    )
    return {
        "pairs": len(selected), "points": points,
        "descriptor_anatomy_compatible_points": compatible,
        "descriptor_anatomy_incompatible_points": incompatible,
        "preserved_rate_given_descriptor_compatible": weighted(
            "preserved_rate_given_descriptor_compatible",
            "descriptor_anatomy_compatible_points"
        ),
        "lost_rate_given_descriptor_compatible": weighted(
            "lost_rate_given_descriptor_compatible",
            "descriptor_anatomy_compatible_points"
        ),
        "recovered_rate_given_descriptor_incompatible": weighted(
            "recovered_rate_given_descriptor_incompatible",
            "descriptor_anatomy_incompatible_points"
        ),
        "unresolved_rate_given_descriptor_incompatible": weighted(
            "unresolved_rate_given_descriptor_incompatible",
            "descriptor_anatomy_incompatible_points"
        ),
        **{key: weighted(key, "points") for key in point_keys},
        "heart_dice_macro": float(np.mean([row[f"{model}_heart_dice"] for row in selected])),
        "heart_assd_px_macro": float(np.mean([row[f"{model}_heart_assd_px"] for row in selected])),
        "heart_hd95_px_macro": float(np.mean([row[f"{model}_heart_hd95_px"] for row in selected])),
        "heart_centroid_px_macro": float(np.mean([row[f"{model}_heart_centroid_px"] for row in selected])),
        "heart_dice_gain_vs_descriptor_macro": float(np.mean([
            row[f"{model}_heart_dice_gain_vs_descriptor"] for row in selected
        ])),
    }


def spearman(x, y):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    if finite.sum() < 3:
        return float("nan")
    result = stats.spearmanr(x[finite], y[finite])
    value = getattr(result, "statistic", getattr(result, "correlation", result[0]))
    return float(value) if np.isfinite(value) else float("nan")


def clustered_spearman(rows, model, predictor, outcome, samples, seed):
    valid_pairs = sum(
        np.isfinite(row[f"{model}_{predictor}"])
        and np.isfinite(row[f"{model}_{outcome}"])
        for row in rows
    )
    observed = spearman(
        [row[f"{model}_{predictor}"] for row in rows],
        [row[f"{model}_{outcome}"] for row in rows],
    )
    slices = sorted({int(row["slice_id"]) for row in rows})
    grouped = {slice_id: [row for row in rows if int(row["slice_id"]) == slice_id]
               for slice_id in slices}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(samples):
        sampled = rng.choice(slices, len(slices), replace=True)
        selected = [row for slice_id in sampled for row in grouped[int(slice_id)]]
        value = spearman(
            [row[f"{model}_{predictor}"] for row in selected],
            [row[f"{model}_{outcome}"] for row in selected],
        )
        if np.isfinite(value):
            draws.append(value)
    if not draws:
        raise RuntimeError(f"No finite bootstrap correlation for {model}/{predictor}")
    return {
        "estimand": "pooled 171-pair Spearman with logical-slice cluster bootstrap",
        "estimate": observed,
        "ci95_low": float(np.quantile(draws, .025)),
        "ci95_high": float(np.quantile(draws, .975)),
        "logical_slices": len(slices), "bootstrap_samples": len(draws),
        "valid_pairs": int(valid_pairs),
    }


def clustered_model_delta(rows, candidate, reference, metric, samples, seed):
    slices = sorted({int(row["slice_id"]) for row in rows})
    values = {}
    for slice_id in slices:
        selected = [row for row in rows if int(row["slice_id"]) == slice_id]
        values[slice_id] = float(np.mean([
            row[f"{candidate}_{metric}"] - row[f"{reference}_{metric}"]
            for row in selected
        ]))
    observed = float(np.mean(list(values.values())))
    rng = np.random.default_rng(seed)
    draws = [float(np.mean([values[int(item)] for item in rng.choice(
        slices, len(slices), replace=True
    )])) for _ in range(samples)]
    return {
        "estimand": f"macro logical-slice mean {candidate}-{reference}",
        "estimate": observed,
        "ci95_low": float(np.quantile(draws, .025)),
        "ci95_high": float(np.quantile(draws, .975)),
    }


def dose_relationship(rows, metric, expected_direction, samples, seed):
    valid_rows = [row for row in rows if all(np.isfinite(row[f"{model}_{metric}"])
                                             for model in MODELS)]
    if not valid_rows:
        raise RuntimeError(f"No finite rows for dose relationship: {metric}")
    values = np.asarray([
        [row[f"{model}_{metric}"] for model in MODELS] for row in valid_rows
    ], np.float64)
    increasing = (values[:, 0] <= values[:, 1]) & (values[:, 1] <= values[:, 2])
    decreasing = (values[:, 0] >= values[:, 1]) & (values[:, 1] >= values[:, 2])
    slopes = .5 * (values[:, 2] - values[:, 0])
    slices = sorted({int(row["slice_id"]) for row in valid_rows})
    slice_slopes = {
        slice_id: float(np.mean([
            .5 * (row[f"strong_{metric}"] - row[f"v2_{metric}"])
            for row in valid_rows if int(row["slice_id"]) == slice_id
        ])) for slice_id in slices
    }
    rng = np.random.default_rng(seed)
    draws = [float(np.mean([slice_slopes[int(item)] for item in rng.choice(
        slices, len(slices), replace=True
    )])) for _ in range(samples)]
    return {
        "dose_order": list(MODELS), "expected_direction": expected_direction,
        "valid_pairs": len(valid_rows),
        "fraction_monotonic_increasing": float(increasing.mean()),
        "fraction_monotonic_decreasing": float(decreasing.mean()),
        "mean_linear_dose_slope_per_level": float(slopes.mean()),
        "clustered_slope_ci95_low": float(np.quantile(draws, .025)),
        "clustered_slope_ci95_high": float(np.quantile(draws, .975)),
    }


def write_csv(path, rows):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


@torch.no_grad()
def main():
    opt = options(); seed_everything(opt.seed)
    save = Path(opt.save_dir); save.mkdir(parents=True, exist_ok=True)
    ldm = load_ldm(opt.ldm_config, opt.ldm_ckpt); freeze(ldm)
    stack = FrozenDescriptorStack(
        ldm, opt.parent_descriptor_ckpt, opt.descriptor_kill_ckpt,
        opt.descriptor_audit_summary, "continued_control", torch.device("cuda"),
    )
    transform = SpatialTransform().cuda().eval(); freeze(transform)

    checkpoint_paths = {
        "v2": opt.v2_checkpoint,
        "anchor1": opt.anchor1_checkpoint,
        "strong": opt.strong_checkpoint,
    }
    models, payloads = {}, {}
    for name, path in checkpoint_paths.items():
        models[name], payloads[name] = model_from_checkpoint(path, opt.step)
    fairness = checkpoint_fairness(payloads, opt)

    loader = Data.DataLoader(
        XCATGraphSequenceDataset(opt.data_root, "val", flip=False),
        batch_size=1, shuffle=False, num_workers=opt.num_workers,
        collate_fn=collate_sequences,
    )
    rows = []
    point_payload = {
        "descriptor_anatomy_error_px": [], "slice_id": [], "phase": [],
        "query_y": [], "query_x": [],
        "descriptor_endpoint_y": [], "descriptor_endpoint_x": [],
    }
    for model in MODELS:
        point_payload[f"{model}_registration_anatomy_error_px"] = []
        point_payload[f"{model}_endpoint_y"] = []
        point_payload[f"{model}_endpoint_x"] = []

    for images, patients, slices in loader:
        images = images.cuda().float()
        for item in range(images.shape[0]):
            patient, slice_id = int(patients[item]), int(slices[item])
            if patient != PATIENT:
                raise RuntimeError(f"Development audit leaked patient {patient}")
            fixed = images[item:item + 1, 0]
            shape = fixed.shape[-2:]
            fixed_mask = load_mask(opt.mask_root, patient, 0, slice_id, "heart", shape)
            fixed_boundary = surface(fixed_mask)
            for phase in range(1, 10):
                moving = images[item:item + 1, phase]
                moving_mask = load_mask(opt.mask_root, patient, phase, slice_id, "heart", shape)
                seed = stable_seed("validation_noise", opt.seed, patient, slice_id, phase, 0)
                scores, semantics, correspondence, _ = stack.scores_and_offset(
                    moving, fixed, "v2_swin_context_r1", 1, seed, 16,
                    shuffle_seed=stable_seed(
                        "validation_shuffle", opt.seed, patient, slice_id, phase, 0
                    ),
                )
                if correspondence is None:
                    raise RuntimeError("Missing V2 correspondence payload")
                descriptor_field = resize_feature_offset(
                    correspondence["expected_offset"], shape
                )
                candidate_valid = correspondence.get("candidate_valid")
                if candidate_valid is None:
                    candidate_valid = candidate_validity(
                        correspondence["center"], correspondence["lattice"]
                    )
                descriptor_support = F.interpolate(
                    candidate_valid.any(1, keepdim=True).float(),
                    size=shape, mode="nearest",
                )[0, 0].bool().cpu().numpy()
                query = fixed_boundary & descriptor_support
                if not query.any():
                    raise RuntimeError(f"Empty boundary support slice={slice_id} phase={phase}")
                descriptor_error, descriptor_endpoint_valid = boundary_error_map(
                    moving_mask, descriptor_field
                )
                model_fields = {
                    name: model_forward(
                        models[name], moving, fixed, scores, semantics, correspondence
                    ) for name in MODELS
                }
                baseline = anatomy_metrics(moving_mask, fixed_mask)
                row = {
                    "patient": patient, "slice_id": slice_id, "phase": phase,
                    "large_motion": baseline["centroid_px"] >= LARGE_MOTION_THRESHOLD_PX,
                    "baseline_heart_dice": baseline["dice"],
                    "baseline_heart_centroid_px": baseline["centroid_px"],
                    "fixed_boundary_points": int(fixed_boundary.sum()),
                    "audited_boundary_points": int(query.sum()),
                    "descriptor_support_fraction": float(query.sum() / fixed_boundary.sum()),
                    "descriptor_endpoint_valid_fraction": float(
                        descriptor_endpoint_valid[query].mean()
                    ),
                }
                descriptor_norm = descriptor_field / torch.tensor(
                    [max(shape[0] - 1, 1) / 2.0, max(shape[1] - 1, 1) / 2.0],
                    device=descriptor_field.device,
                ).view(1, 2, 1, 1)
                descriptor_warped = warp_binary_mask(moving_mask, descriptor_norm, transform)
                descriptor_anatomy = anatomy_metrics(descriptor_warped, fixed_mask)
                for metric, value in descriptor_anatomy.items():
                    row[f"descriptor_heart_{metric}"] = value

                descriptor_values = descriptor_error[query]
                row["descriptor_boundary_error_mean_px"] = float(descriptor_values.mean())
                query_y, query_x = np.nonzero(query)
                descriptor_endpoint_y, descriptor_endpoint_x = endpoint_coordinates(
                    descriptor_field
                )
                point_payload["descriptor_anatomy_error_px"].append(descriptor_values)
                point_payload["slice_id"].append(np.full(query.sum(), slice_id, np.int16))
                point_payload["phase"].append(np.full(query.sum(), phase, np.int8))
                point_payload["query_y"].append(query_y.astype(np.int16))
                point_payload["query_x"].append(query_x.astype(np.int16))
                point_payload["descriptor_endpoint_y"].append(descriptor_endpoint_y[query])
                point_payload["descriptor_endpoint_x"].append(descriptor_endpoint_x[query])
                for name, field in model_fields.items():
                    registration_error, registration_valid = boundary_error_map(moving_mask, field)
                    metrics = transition_metrics(descriptor_values, registration_error[query])
                    for key, value in metrics.items():
                        row[f"{name}_{key}"] = value
                    row[f"{name}_endpoint_valid_fraction"] = float(
                        registration_valid[query].mean()
                    )
                    normalized = field / torch.tensor(
                        [max(shape[0] - 1, 1) / 2.0, max(shape[1] - 1, 1) / 2.0],
                        device=field.device,
                    ).view(1, 2, 1, 1)
                    warped = warp_binary_mask(moving_mask, normalized, transform)
                    anatomy = anatomy_metrics(warped, fixed_mask)
                    for metric, value in anatomy.items():
                        row[f"{name}_heart_{metric}"] = value
                    row[f"{name}_heart_dice_gain_vs_descriptor"] = float(
                        anatomy["dice"] - descriptor_anatomy["dice"]
                    )
                    model_endpoint_y, model_endpoint_x = endpoint_coordinates(field)
                    point_payload[f"{name}_registration_anatomy_error_px"].append(
                        registration_error[query]
                    )
                    point_payload[f"{name}_endpoint_y"].append(model_endpoint_y[query])
                    point_payload[f"{name}_endpoint_x"].append(model_endpoint_x[query])
                rows.append(row)
                print(
                    f"[Real transition] {len(rows)}/{PAIRS} slice={slice_id} phase={phase}",
                    flush=True,
                )

    if len(rows) != PAIRS:
        raise RuntimeError(f"Expected {PAIRS} pairs, got {len(rows)}")
    computed = float(np.quantile([row["baseline_heart_centroid_px"] for row in rows], .75))
    if abs(computed - LARGE_MOTION_THRESHOLD_PX) > 1e-6:
        raise RuntimeError(
            f"Large-motion cohort drift: {computed} != {LARGE_MOTION_THRESHOLD_PX}"
        )

    summaries = {
        model: {
            "overall": weighted_aggregate(rows, model, lambda _: True),
            "large_motion_q4": weighted_aggregate(rows, model, lambda row: row["large_motion"]),
        } for model in MODELS
    }
    relationships = {}
    relation_index = 0
    for model in MODELS:
        relationships[model] = {}
        for predictor in (
            "lost_rate_given_descriptor_compatible",
            "recovered_rate_given_descriptor_incompatible",
            "mean_anatomy_gain_px",
            "registration_boundary_error_mean_px",
        ):
            relationships[model][
                f"{predictor}_vs_heart_dice_gain_vs_descriptor"
            ] = clustered_spearman(
                rows, model, predictor, "heart_dice_gain_vs_descriptor",
                opt.bootstrap_samples,
                opt.seed + relation_index * 101,
            )
            relation_index += 1
        relationships[model]["secondary_absolute_boundary_error_vs_heart_dice"] = (
            clustered_spearman(
                rows, model, "registration_boundary_error_mean_px", "heart_dice",
                opt.bootstrap_samples, opt.seed + 4000 + relation_index * 101,
            )
        )
    relationships["descriptor"] = {
        "boundary_error_mean_vs_descriptor_heart_dice": clustered_spearman(
            rows, "descriptor", "boundary_error_mean_px", "heart_dice",
            opt.bootstrap_samples, opt.seed + 4901,
        )
    }

    contrasts = {}
    contrast_index = 0
    for candidate, reference in (("anchor1", "v2"), ("strong", "anchor1")):
        contrasts[f"{candidate}_vs_{reference}"] = {}
        for metric in (
            "lost_rate_given_descriptor_compatible",
            "recovered_rate_given_descriptor_incompatible",
            "mean_anatomy_gain_px", "heart_dice", "heart_dice_gain_vs_descriptor",
        ):
            contrasts[f"{candidate}_vs_{reference}"][metric] = clustered_model_delta(
                rows, candidate, reference, metric, opt.bootstrap_samples,
                opt.seed + 5000 + contrast_index * 101,
            )
            contrast_index += 1

    dose = {
        "lost_anatomy_compatibility": dose_relationship(
            rows, "lost_rate_given_descriptor_compatible", "decreasing",
            opt.bootstrap_samples, opt.seed + 8101,
        ),
        "recovered_anatomy_compatibility": dose_relationship(
            rows, "recovered_rate_given_descriptor_incompatible", "reported_not_assumed",
            opt.bootstrap_samples, opt.seed + 8201,
        ),
        "heart_dice_gain_vs_descriptor": dose_relationship(
            rows, "heart_dice_gain_vs_descriptor", "increasing",
            opt.bootstrap_samples, opt.seed + 8301,
        ),
    }

    write_csv(save / "real_anatomy_transition_per_pair.csv", rows)
    np.savez_compressed(
        save / "real_anatomy_transition_boundary_points.npz",
        **{key: np.concatenate(values) for key, values in point_payload.items()},
    )
    report = {
        "version": VERSION,
        "step": opt.step,
        "patient": PATIENT, "pairs": len(rows), "logical_slices": 19,
        "real_xcat_pointwise_dvf_gt_used": False,
        "heart_masks_role": "privileged anatomy judge only",
        "descriptor_mode": "expected_offset used by Anchor1/Strong",
        "threshold_px": THRESHOLD_PX,
        "large_motion_threshold_centroid_px": LARGE_MOTION_THRESHOLD_PX,
        "oob_policy": "clipped boundary distance plus Euclidean outside-image penalty",
        "fairness_preflight": fairness,
        "summaries": summaries,
        "case_level_clustered_relationships": relationships,
        "paired_model_contrasts": contrasts,
        "v2_anchor1_strong_dose_relationship": dose,
        "interpretation": {
            "positive_mean_anatomy_gain_px": "registration endpoint is closer than descriptor endpoint",
            "preserved_anatomy_compatibility": "descriptor and registration endpoint boundary distance are both <2 px",
            "lost_anatomy_compatibility": "descriptor endpoint distance <2 px but registration endpoint distance >=2 px",
            "recovered_anatomy_compatibility": "descriptor endpoint distance >=2 px but registration endpoint distance <2 px",
            "unresolved_anatomy_incompatibility": "both endpoint boundary distances are >=2 px",
            "primary_case_outcome": "registration Heart Dice minus descriptor-only Heart Dice",
            "causal_limit": "mask boundary proximity judges anatomy but is not point correspondence GT",
        },
    }
    (save / "real_anatomy_transition_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
