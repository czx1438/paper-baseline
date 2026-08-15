#!/usr/bin/env python3
"""Audit whether V2 and V2+Anchor preserve good descriptor correspondences."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data as Data
from scipy import ndimage

from TransModels.LDMMorph import LDMMorph
from TransModels.XCATCorrespondenceConditionedLWCAV1 import (
    CorrespondenceConditionedDiffeomorphic,
    CorrespondenceConditionedLDMMorph,
)
from train_xcat_cc_lwca_v1 import FrozenDescriptorStack
from train_xcat_phase_graph_registration_v1 import freeze
from utils.utils import SpatialTransform
from xcat_anatomy_metrics_v1 import anatomy_metrics, warp_binary_mask
from xcat_cc_lwca_common_v1 import resize_feature_offset, stable_seed
from xcat_geometry_descriptor_common_v1 import sha256
from xcat_phase_graph_common_v1 import (
    XCATGraphSequenceDataset,
    collate_sequences,
    load_mask,
)
from xcat_registration_runtime_v1 import load_ldm, seed_everything


VERSION = "XCATGoodCorrespondenceRetentionAuditV1.0"
PATIENT = 2
PAIRS = 171
LARGE_MOTION_THRESHOLD_PX = 21.540577046975454
GOOD_THRESHOLD_PX = 2.0
BAD_THRESHOLD_PX = 8.0
MODES = ("expected", "map")
MODELS = ("v2", "v2_anchor")


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--v2_checkpoint", required=True)
    p.add_argument("--anchor_checkpoint", required=True)
    p.add_argument("--data_root", default="./xcat_data")
    p.add_argument("--mask_root", default="./ldm/data/coronal_slice_npz")
    p.add_argument("--ldm_config", required=True)
    p.add_argument("--ldm_ckpt", required=True)
    p.add_argument("--parent_descriptor_ckpt", required=True)
    p.add_argument("--descriptor_kill_ckpt", required=True)
    p.add_argument("--descriptor_audit_summary", required=True)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--step", type=int, default=2500)
    p.add_argument("--seed", type=int, default=20260808)
    p.add_argument("--bootstrap_samples", type=int, default=5000)
    p.add_argument("--num_workers", type=int, default=0)
    return p.parse_args()


def map_offset(payload):
    probability, lattice = payload["probability"], payload["lattice"]
    index = probability.argmax(1)
    residual = lattice[index.reshape(-1)].reshape(
        index.shape[0], index.shape[1], index.shape[2], 2
    ).permute(0, 3, 1, 2)
    return payload["center"] + residual


def displacement_to_pixels(displacement):
    value = displacement.detach().clone()
    value[:, 0] *= max(value.shape[-2] - 1, 1) / 2.0
    value[:, 1] *= max(value.shape[-1] - 1, 1) / 2.0
    return value


def surface(mask):
    value = np.asarray(mask, bool)
    return value & ~ndimage.binary_erosion(value)


def boundary_error_map(moving_mask, offset_px):
    """Boundary distance with an explicit Euclidean penalty for OOB endpoints."""
    field = offset_px[0].detach().cpu().numpy()
    h, w = field.shape[-2:]
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    raw_y, raw_x = yy + field[0], xx + field[1]
    clipped_y = np.clip(raw_y, 0.0, h - 1.0)
    clipped_x = np.clip(raw_x, 0.0, w - 1.0)
    valid = (
        (raw_y >= 0.0) & (raw_y <= h - 1.0)
        & (raw_x >= 0.0) & (raw_x <= w - 1.0)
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


def model_from_checkpoint(path, expected_step):
    payload = torch.load(path, map_location="cpu")
    method = str(payload.get("method"))
    if method != "v2_swin_context_r1":
        raise RuntimeError(f"Unexpected method in {path}: {method}")
    if int(payload.get("step", -1)) != expected_step:
        raise RuntimeError(
            f"Checkpoint step mismatch in {path}: {payload.get('step')} != {expected_step}"
        )
    saved = payload.get("options", {})
    base = LDMMorph(256, 384, 640, 896, use_ldm=True, use_motion_film=False)
    backbone = CorrespondenceConditionedLDMMorph(
        base, method, pair_score_channels=256
    )
    model = CorrespondenceConditionedDiffeomorphic(
        backbone,
        int(saved.get("integration_steps", 6)),
        float(saved.get("velocity_limit", .25)),
    ).cuda().eval()
    model.load_state_dict(payload["model_state_dict"], strict=True)
    freeze(model)
    return model, payload


def model_forward(model, source, target, scores, raw_semantics, correspondence):
    output = model(
        source,
        target,
        *scores,
        correspondence=correspondence,
        moving_semantic=raw_semantics["moving"],
        fixed_semantic=raw_semantics["fixed"],
    )
    return output["displacement"]


def finite_mean(values):
    value = np.asarray(values, np.float64)
    value = value[np.isfinite(value)]
    return float(value.mean()) if value.size else float("nan")


def group_metrics(descriptor_error, model_error, query, threshold_kind):
    d = descriptor_error[query]
    m = model_error[query]
    if d.size == 0:
        return {
            "points": 0, "descriptor_error_px": float("nan"),
            "model_error_px": float("nan"), "model_minus_descriptor_px": float("nan"),
            "improved_fraction": float("nan"), "preserved_or_rescued_fraction": float("nan"),
        }
    result = {
        "points": int(d.size),
        "descriptor_error_px": float(d.mean()),
        "model_error_px": float(m.mean()),
        "model_minus_descriptor_px": float((m - d).mean()),
        "improved_fraction": float(np.mean(m < d)),
    }
    if threshold_kind == "good":
        result["preserved_or_rescued_fraction"] = float(np.mean(m < GOOD_THRESHOLD_PX))
        result["worsened_beyond_bad_fraction"] = float(np.mean(m > BAD_THRESHOLD_PX))
    else:
        result["preserved_or_rescued_fraction"] = float(np.mean(m < BAD_THRESHOLD_PX))
        result["rescued_to_good_fraction"] = float(np.mean(m < GOOD_THRESHOLD_PX))
    return result


def flatten_group(prefix, metrics, row):
    for key, value in metrics.items():
        row[f"{prefix}_{key}"] = value


def aggregate(rows, subset, mode, model):
    selected = [row for row in rows if subset(row)]
    output = {"pairs": len(selected)}
    for kind in ("good", "bad"):
        point_key = f"{mode}_{kind}_points"
        total = sum(int(row[point_key]) for row in selected)
        output[f"{mode}_{kind}_points"] = total
        for metric in (
            "descriptor_error_px", "model_error_px", "model_minus_descriptor_px",
            "improved_fraction", "preserved_or_rescued_fraction",
            "worsened_beyond_bad_fraction", "rescued_to_good_fraction",
        ):
            key = f"{mode}_{model}_{kind}_{metric}"
            available = [row for row in selected if key in row and np.isfinite(row[key])]
            if available:
                weights = np.asarray([row[point_key] for row in available], np.float64)
                values = np.asarray([row[key] for row in available], np.float64)
                output[key] = float(np.average(values, weights=weights))
    for method in ("descriptor", model):
        for metric in ("heart_dice", "heart_assd_px", "heart_hd95_px", "heart_centroid_px"):
            key = f"{mode}_{method}_{metric}"
            output[key] = finite_mean([row[key] for row in selected])
    return output


def cluster_bootstrap(rows, mode, model, kind, metric, samples, seed, large_only):
    selected = [
        row for row in rows
        if (not large_only or row["large_motion"])
        and int(row[f"{mode}_{kind}_points"]) > 0
    ]
    slices = sorted({int(row["slice_id"]) for row in selected})
    grouped = {s: [row for row in selected if int(row["slice_id"]) == s] for s in slices}
    value_key = f"{mode}_{model}_{kind}_{metric}"
    point_key = f"{mode}_{kind}_points"

    def estimate(sample):
        weights = np.asarray([r[point_key] for r in sample], np.float64)
        values = np.asarray([r[value_key] for r in sample], np.float64)
        return float(np.average(values, weights=weights))

    observed = estimate(selected)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(samples):
        picked = rng.choice(slices, size=len(slices), replace=True)
        sample = [row for s in picked for row in grouped[int(s)]]
        draws.append(estimate(sample))
    return {
        "estimate": observed,
        "ci95_low": float(np.quantile(draws, .025)),
        "ci95_high": float(np.quantile(draws, .975)),
        "clusters": len(slices),
        "pairs": len(selected),
    }


def write_csv(path, rows):
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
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
    models, payloads = {}, {}
    for name, path in (("v2", opt.v2_checkpoint), ("v2_anchor", opt.anchor_checkpoint)):
        models[name], payloads[name] = model_from_checkpoint(path, opt.step)
    for field in ("seed", "graph_mode"):
        left = payloads["v2"].get("options", {}).get(field, payloads["v2"].get(field))
        right = payloads["v2_anchor"].get("options", {}).get(field, payloads["v2_anchor"].get(field))
        if left != right:
            raise RuntimeError(f"V2/Anchor protocol mismatch for {field}: {left} vs {right}")
    initial_hashes = {
        name: payload.get("initial_checkpoint_sha256")
        for name, payload in payloads.items()
    }
    if all(initial_hashes.values()) and len(set(initial_hashes.values())) != 1:
        raise RuntimeError(f"V2/Anchor shared-step0 mismatch: {initial_hashes}")

    loader = Data.DataLoader(
        XCATGraphSequenceDataset(opt.data_root, "val", flip=False),
        batch_size=1, shuffle=False, num_workers=opt.num_workers,
        collate_fn=collate_sequences,
    )
    rows = []
    for images, patients, slices in loader:
        images = images.cuda().float()
        for item in range(images.shape[0]):
            patient, slice_id = int(patients[item]), int(slices[item])
            if patient != PATIENT:
                raise RuntimeError(f"Development audit leaked patient {patient}")
            fixed = images[item:item + 1, 0]
            shape = fixed.shape[-2:]
            fixed_mask = load_mask(opt.mask_root, patient, 0, slice_id, "heart", shape)
            for phase in range(1, 10):
                moving = images[item:item + 1, phase]
                moving_mask = load_mask(
                    opt.mask_root, patient, phase, slice_id, "heart", shape
                )
                seed = stable_seed("validation_noise", opt.seed, patient, slice_id, phase, 0)
                scores, raw_semantics, correspondence, _ = stack.scores_and_offset(
                    moving, fixed, "v2_swin_context_r1", 1, seed, 16,
                    shuffle_seed=stable_seed(
                        "validation_shuffle", opt.seed, patient, slice_id, phase, 0
                    ),
                )
                if correspondence is None:
                    raise RuntimeError("Missing V2 correspondence payload")
                descriptor_fields = {
                    "expected": resize_feature_offset(
                        correspondence["expected_offset"], shape
                    ),
                    "map": resize_feature_offset(map_offset(correspondence), shape),
                }
                model_fields = {
                    name: displacement_to_pixels(model_forward(
                        model, moving, fixed, scores, raw_semantics, correspondence
                    )) for name, model in models.items()
                }
                fixed_boundary = surface(fixed_mask)
                candidate_valid = correspondence.get("candidate_valid")
                if candidate_valid is None:
                    candidate_valid = correspondence["probability"] > 0
                descriptor_support = F.interpolate(
                    candidate_valid.any(1, keepdim=True).float(),
                    size=shape,
                    mode="nearest",
                )[0, 0].bool().cpu().numpy()
                boundary_support = fixed_boundary & descriptor_support
                baseline = anatomy_metrics(moving_mask, fixed_mask)
                row = {
                    "patient": patient, "slice_id": slice_id, "phase": phase,
                    "baseline_heart_dice": baseline["dice"],
                    "baseline_heart_centroid_px": baseline["centroid_px"],
                    "large_motion": baseline["centroid_px"] >= LARGE_MOTION_THRESHOLD_PX,
                    "fixed_boundary_points": int(fixed_boundary.sum()),
                    "descriptor_supported_boundary_points": int(boundary_support.sum()),
                    "descriptor_boundary_support_fraction": float(
                        boundary_support.sum() / max(int(fixed_boundary.sum()), 1)
                    ),
                }
                model_errors = {}
                for name, field in model_fields.items():
                    model_errors[name], valid = boundary_error_map(moving_mask, field)
                    row[f"{name}_boundary_endpoint_valid_fraction"] = float(
                        valid[fixed_boundary].mean()
                    )
                    warped = warp_binary_mask(moving_mask, field / torch.tensor(
                        [max(shape[0] - 1, 1) / 2.0, max(shape[1] - 1, 1) / 2.0],
                        device=field.device,
                    ).view(1, 2, 1, 1), transform)
                    anatomy = anatomy_metrics(warped, fixed_mask)
                    for metric, value in anatomy.items():
                        row[f"{name}_{metric}"] = value
                for mode, descriptor_field in descriptor_fields.items():
                    descriptor_error, descriptor_valid = boundary_error_map(
                        moving_mask, descriptor_field
                    )
                    row[f"{mode}_descriptor_boundary_endpoint_valid_fraction"] = float(
                        descriptor_valid[fixed_boundary].mean()
                    )
                    descriptor_warped = warp_binary_mask(
                        moving_mask,
                        descriptor_field / torch.tensor(
                            [max(shape[0] - 1, 1) / 2.0, max(shape[1] - 1, 1) / 2.0],
                            device=descriptor_field.device,
                        ).view(1, 2, 1, 1),
                        transform,
                    )
                    descriptor_anatomy = anatomy_metrics(descriptor_warped, fixed_mask)
                    for metric, value in descriptor_anatomy.items():
                        row[f"{mode}_descriptor_heart_{metric}"] = value
                    good = boundary_support & (descriptor_error < GOOD_THRESHOLD_PX)
                    bad = boundary_support & (descriptor_error > BAD_THRESHOLD_PX)
                    row[f"{mode}_good_points"] = int(good.sum())
                    row[f"{mode}_bad_points"] = int(bad.sum())
                    for name in MODELS:
                        flatten_group(
                            f"{mode}_{name}_good",
                            group_metrics(descriptor_error, model_errors[name], good, "good"),
                            row,
                        )
                        flatten_group(
                            f"{mode}_{name}_bad",
                            group_metrics(descriptor_error, model_errors[name], bad, "bad"),
                            row,
                        )
                        for metric in ("dice", "assd_px", "hd95_px", "centroid_px"):
                            row[f"{mode}_{name}_heart_{metric}"] = row[f"{name}_{metric}"]
                rows.append(row)
                print(
                    f"[Retention] {len(rows)}/{PAIRS} slice={slice_id} phase={phase}",
                    flush=True,
                )
    if len(rows) != PAIRS:
        raise RuntimeError(f"Expected {PAIRS} pairs, got {len(rows)}")
    computed = float(np.quantile([r["baseline_heart_centroid_px"] for r in rows], .75))
    if abs(computed - LARGE_MOTION_THRESHOLD_PX) > 1e-6:
        raise RuntimeError(
            f"Large-motion cohort drift: {computed} != {LARGE_MOTION_THRESHOLD_PX}"
        )

    summaries = {}
    for mode in MODES:
        summaries[mode] = {}
        for model in MODELS:
            summaries[mode][model] = {
                "overall": aggregate(rows, lambda _: True, mode, model),
                "large_motion_q4": aggregate(rows, lambda r: r["large_motion"], mode, model),
            }
    inference = {}
    counter = 0
    for mode in MODES:
        for model in MODELS:
            for kind in ("good", "bad"):
                metrics = (
                    ("model_minus_descriptor_px", "retention_delta"),
                    ("improved_fraction", "improved_fraction"),
                    ("preserved_or_rescued_fraction", "preserved_or_rescued_fraction"),
                )
                for metric, label in metrics:
                    for large in (False, True):
                        key = f"{mode}_{model}_{kind}_{label}_{'large' if large else 'overall'}"
                        inference[key] = cluster_bootstrap(
                            rows, mode, model, kind, metric, opt.bootstrap_samples,
                            opt.seed + counter, large,
                        )
                        counter += 1
    report = {
        "version": VERSION,
        "patient": PATIENT,
        "patient4_read": False,
        "pairs": len(rows),
        "checkpoint_step": opt.step,
        "thresholds_px": {"good_lt": GOOD_THRESHOLD_PX, "bad_gt": BAD_THRESHOLD_PX},
        "large_motion_threshold_centroid_px": LARGE_MOTION_THRESHOLD_PX,
        "primary_descriptor": "expected (the detached Dense Anchor1 target)",
        "secondary_descriptor": "MAP (descriptor-only anatomy upper-bound reference)",
        "checkpoints": {
            "v2": {"path": opt.v2_checkpoint, "sha256": sha256(opt.v2_checkpoint)},
            "v2_anchor": {
                "path": opt.anchor_checkpoint, "sha256": sha256(opt.anchor_checkpoint)
            },
        },
        "shared_step0_sha256": initial_hashes,
        "summaries": summaries,
        "logical_slice_cluster_bootstrap": inference,
        "contracts": {
            "heart_mask_role": "judge-only; never enters descriptor or registration inference",
            "group_definition": "descriptor boundary error alone defines fixed good/bad points",
            "same_points_compared": True,
            "same_descriptor_payload_for_both_models": True,
            "oob_policy": "boundary distance at clipped endpoint plus Euclidean outside-image distance",
            "direction": "Fixed phase0 query to Moving phase-p sampling coordinates",
            "units": "native pixels",
        },
    }
    write_csv(save / "retention_per_pair.csv", rows)
    (save / "retention_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
