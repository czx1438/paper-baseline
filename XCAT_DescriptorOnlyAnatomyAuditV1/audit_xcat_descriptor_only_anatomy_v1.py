#!/usr/bin/env python3
"""Organ-level anatomy audit of frozen V2 descriptor correspondence."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from train_xcat_cc_lwca_v1 import FrozenDescriptorStack
from train_xcat_phase_graph_registration_v1 import freeze
from utils.utils import SpatialTransform
from xcat_anatomy_metrics_v1 import anatomy_metrics
from xcat_cc_lwca_common_v1 import resize_feature_offset, stable_seed
from xcat_phase_graph_common_v1 import SLICES, load_image, load_mask
from xcat_registration_runtime_v1 import load_ldm, seed_everything

VERSION = "XCATDescriptorOnlyAnatomyAuditV1.0"


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="./xcat_data")
    p.add_argument("--mask_root", default="./ldm/data/coronal_slice_npz")
    p.add_argument("--ldm_config", required=True)
    p.add_argument("--ldm_ckpt", required=True)
    p.add_argument("--parent_descriptor_ckpt", required=True)
    p.add_argument("--descriptor_kill_ckpt", required=True)
    p.add_argument("--descriptor_audit_summary", required=True)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--patient", type=int, default=2)
    p.add_argument("--seed", type=int, default=20260808)
    p.add_argument("--t_enc", type=int, default=1)
    p.add_argument("--candidate_chunk", type=int, default=16)
    p.add_argument("--area_ratio_threshold", type=float, default=.25)
    p.add_argument("--bootstrap_samples", type=int, default=10000)
    return p.parse_args()


def map_offset(payload):
    probability = payload["probability"]
    lattice = payload["lattice"]
    center = payload["center"]
    index = probability.argmax(1)
    residual = lattice[index.reshape(-1)].reshape(
        index.shape[0], index.shape[1], index.shape[2], 2
    ).permute(0, 3, 1, 2)
    return center + residual


def native_offset(offset, shape):
    return resize_feature_offset(offset, shape)


def normalized_offset(offset_px):
    value = offset_px.clone()
    value[:, 0] *= 2.0 / max(value.shape[-2] - 1, 1)
    value[:, 1] *= 2.0 / max(value.shape[-1] - 1, 1)
    return value


def warp_mask(mask, offset_px, transform):
    source = torch.from_numpy(np.asarray(mask, np.float32))[None, None].cuda()
    displacement = normalized_offset(offset_px)
    _, warped = transform(source, displacement.permute(0, 2, 3, 1))
    soft = warped[0, 0].detach().cpu().numpy()
    return soft, soft >= .5


def endpoints(offset_px):
    value = offset_px[0].detach().cpu().numpy()
    h, w = value.shape[-2:]
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    y, x = yy + value[0], xx + value[1]
    valid = (y >= 0) & (y <= h - 1) & (x >= 0) & (x <= w - 1)
    return y, x, valid


def endpoint_hit(fixed_mask, moving_mask, offset_px):
    y, x, valid = endpoints(offset_px)
    sampled = ndimage.map_coordinates(
        moving_mask.astype(np.float32), [y, x], order=1, mode="constant", cval=0.0
    )
    query = np.asarray(fixed_mask, bool)
    total = max(int(query.sum()), 1)
    valid_query = query & valid
    hits = query & (sampled >= .5)
    return {
        "hit_rate_all": float(hits.sum() / total),
        "hit_rate_valid_only": float(hits.sum() / max(int(valid_query.sum()), 1)),
        "endpoint_valid_fraction": float(valid_query.sum() / total),
    }


def surface(mask):
    mask = np.asarray(mask, bool)
    return mask & ~ndimage.binary_erosion(mask)


def boundary_endpoint(fixed_mask, moving_mask, offset_px):
    fixed_boundary, moving_boundary = surface(fixed_mask), surface(moving_mask)
    y, x, valid = endpoints(offset_px)
    query = fixed_boundary & valid
    if not query.any() or not moving_boundary.any():
        return {"mean_px": float("nan"), "median_px": float("nan"),
                "p95_px": float("nan"), "valid_fraction": 0.0}
    distance = ndimage.distance_transform_edt(~moving_boundary)
    sampled = ndimage.map_coordinates(distance, [y[query], x[query]], order=1)
    return {
        "mean_px": float(np.mean(sampled)),
        "median_px": float(np.median(sampled)),
        "p95_px": float(np.quantile(sampled, .95)),
        "valid_fraction": float(query.sum() / max(int(fixed_boundary.sum()), 1)),
    }


def direct_metrics(fixed_mask, moving_mask, offset_px, transform):
    _, warped = warp_mask(moving_mask, offset_px, transform)
    return anatomy_metrics(warped, fixed_mask)


def evaluate_direction(stack, transform, moving, fixed, moving_mask, fixed_mask,
                       patient, slice_id, source_phase, target_phase, opt):
    seed = stable_seed(
        "descriptor_anatomy", opt.seed, patient, slice_id, source_phase, target_phase
    )
    _, _, payload, cost = stack.scores_and_offset(
        moving, fixed, "v2_swin_context_r1", opt.t_enc, seed, opt.candidate_chunk
    )
    if payload is None:
        raise RuntimeError("V2 correspondence payload is missing")
    offsets = {
        "expected": native_offset(payload["expected_offset"], fixed.shape[-2:]),
        "map": native_offset(map_offset(payload), fixed.shape[-2:]),
    }
    output = {}
    for name, offset in offsets.items():
        output[name] = {
            "direct": direct_metrics(fixed_mask, moving_mask, offset, transform),
            "hit": endpoint_hit(fixed_mask, moving_mask, offset),
            "boundary": boundary_endpoint(fixed_mask, moving_mask, offset),
            "offset_magnitude_px": float(
                offset.square().sum(1).sqrt().mean().detach().cpu()
            ),
        }
    output["cost"] = {
        key: float(value) for key, value in cost.items()
        if torch.is_tensor(value) and value.numel() == 1
    }
    return output


def flatten_pair(patient, slice_id, phase, area_ratio, area_ratio_threshold,
                 baseline, forward, reverse):
    row = {
        "patient": patient, "slice_id": slice_id, "phase": phase,
        "heart_area_ratio_small_over_large": area_ratio,
        "through_plane_extreme": area_ratio < area_ratio_threshold,
        **{f"baseline_{key}": value for key, value in baseline.items()},
    }
    for mode in ("expected", "map"):
        for direction, data in (("fwd", forward[mode]), ("rev", reverse[mode])):
            for key, value in data["direct"].items():
                row[f"{mode}_{direction}_{key}"] = value
            for key, value in data["hit"].items():
                row[f"{mode}_{direction}_heart_{key}"] = value
            for key, value in data["boundary"].items():
                row[f"{mode}_{direction}_boundary_{key}"] = value
            row[f"{mode}_{direction}_offset_magnitude_px"] = data["offset_magnitude_px"]
        for metric in ("dice", "assd_px", "hd95_px", "centroid_px"):
            row[f"{mode}_symmetric_{metric}"] = .5 * (
                row[f"{mode}_fwd_{metric}"] + row[f"{mode}_rev_{metric}"]
            )
        for metric in ("hit_rate_all", "hit_rate_valid_only", "endpoint_valid_fraction"):
            row[f"{mode}_symmetric_heart_{metric}"] = .5 * (
                row[f"{mode}_fwd_heart_{metric}"] + row[f"{mode}_rev_heart_{metric}"]
            )
        for metric in ("mean_px", "median_px", "p95_px", "valid_fraction"):
            row[f"{mode}_symmetric_boundary_{metric}"] = .5 * (
                row[f"{mode}_fwd_boundary_{metric}"] + row[f"{mode}_rev_boundary_{metric}"]
            )
    return row


def summarize(rows):
    keys = [key for key, value in rows[0].items()
            if isinstance(value, (int, float)) and key not in ("patient", "slice_id", "phase")]
    return {"pairs": len(rows), **{
        key: float(np.nanmean([float(row[key]) for row in rows])) for key in keys
    }}


def bootstrap(rows, metric, samples, seed):
    slices = sorted({row["slice_id"] for row in rows})
    grouped = {item: [row for row in rows if row["slice_id"] == item] for item in slices}
    rng = np.random.default_rng(seed); values = []
    for _ in range(samples):
        picked = rng.choice(slices, size=len(slices), replace=True)
        sample = [row for item in picked for row in grouped[int(item)]]
        values.append(float(np.mean([row[metric] for row in sample])))
    return {"mean": float(np.mean([row[metric] for row in rows])),
            "ci95_low": float(np.quantile(values, .025)),
            "ci95_high": float(np.quantile(values, .975)),
            "clusters": len(slices)}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


@torch.no_grad()
def main():
    opt = options(); seed_everything(opt.seed)
    if opt.patient == 4:
        raise ValueError("locked test patient 4 must not be used in development audit")
    save = Path(opt.save_dir); save.mkdir(parents=True, exist_ok=True)
    ldm = load_ldm(opt.ldm_config, opt.ldm_ckpt); freeze(ldm)
    stack = FrozenDescriptorStack(
        ldm, opt.parent_descriptor_ckpt, opt.descriptor_kill_ckpt,
        opt.descriptor_audit_summary, "continued_control", torch.device("cuda")
    )
    transform = SpatialTransform().cuda().eval(); freeze(transform)
    rows = []
    for slice_id in range(SLICES):
        fixed_np = load_image(opt.data_root, opt.patient, 0, slice_id)
        intensity_min, intensity_max = float(fixed_np.min()), float(fixed_np.max())
        intensity_scale = max(intensity_max - intensity_min, 1e-6)
        fixed_normalized = (fixed_np - intensity_min) / intensity_scale
        fixed = torch.from_numpy(fixed_normalized)[None, None].cuda().float()
        fixed_mask = load_mask(
            opt.mask_root, opt.patient, 0, slice_id, "heart", fixed_np.shape
        )
        for phase in range(1, 10):
            moving_np = load_image(opt.data_root, opt.patient, phase, slice_id)
            moving_normalized = (moving_np - intensity_min) / intensity_scale
            moving = torch.from_numpy(moving_normalized)[None, None].cuda().float()
            moving_mask = load_mask(
                opt.mask_root, opt.patient, phase, slice_id, "heart", moving_np.shape
            )
            baseline = anatomy_metrics(moving_mask, fixed_mask)
            forward = evaluate_direction(
                stack, transform, moving, fixed, moving_mask, fixed_mask,
                opt.patient, slice_id, phase, 0, opt,
            )
            reverse = evaluate_direction(
                stack, transform, fixed, moving, fixed_mask, moving_mask,
                opt.patient, slice_id, 0, phase, opt,
            )
            area_ratio = min(moving_mask.sum(), fixed_mask.sum()) / max(
                int(moving_mask.sum()), int(fixed_mask.sum()), 1
            )
            rows.append(flatten_pair(
                opt.patient, slice_id, phase, float(area_ratio),
                opt.area_ratio_threshold,
                baseline, forward, reverse,
            ))
            print(f"[Descriptor anatomy] {len(rows)}/171 slice={slice_id} phase={phase}", flush=True)

    threshold = float(np.quantile([row["baseline_centroid_px"] for row in rows], .75))
    groups = {
        "all": rows,
        "large_motion_q4": [r for r in rows if r["baseline_centroid_px"] >= threshold],
        "2d_feasible": [r for r in rows if not r["through_plane_extreme"]],
        "through_plane_extreme": [r for r in rows if r["through_plane_extreme"]],
    }
    report = {
        "version": VERSION, "patient": opt.patient,
        "test_patient_4_read": False,
        "large_motion_threshold_centroid_px": threshold,
        "area_ratio_threshold": opt.area_ratio_threshold,
        "groups": {name: summarize(group) if group else {"pairs": 0}
                   for name, group in groups.items()},
        "cluster_bootstrap_all": {},
        "interpretation_limit": "organ membership and boundary plausibility, not internal pointwise ground truth",
    }
    metrics = (
        "expected_symmetric_dice", "map_symmetric_dice",
        "expected_symmetric_boundary_mean_px", "map_symmetric_boundary_mean_px",
        "expected_symmetric_boundary_p95_px", "map_symmetric_boundary_p95_px",
        "expected_symmetric_heart_hit_rate_all", "map_symmetric_heart_hit_rate_all",
    )
    for index, metric in enumerate(metrics):
        report["cluster_bootstrap_all"][metric] = bootstrap(
            rows, metric, opt.bootstrap_samples, opt.seed + index
        )
    write_csv(save / "per_pair.csv", rows)
    (save / "per_pair.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (save / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
