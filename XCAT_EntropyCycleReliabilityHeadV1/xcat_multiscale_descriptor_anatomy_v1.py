#!/usr/bin/env python3
"""Frozen anatomy audit at every stage of the V2 correspondence hierarchy."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from train_xcat_cc_lwca_v1 import FrozenDescriptorStack
from train_xcat_phase_graph_registration_v1 import freeze
from xcat_geometry_descriptor_common_v1 import encode, extract_scores_from_latents
from xcat_anatomy_metrics_v1 import anatomy_metrics
from xcat_cc_lwca_common_v1 import centered_local_cost, resize_feature_offset, stable_seed
from xcat_descriptor_anatomy_metrics_v1 import (
    boundary_endpoint, direct_metrics, endpoint_hit, map_offset,
)
from xcat_phase_graph_common_v1 import SLICES, load_image, load_mask
from xcat_registration_runtime_v1 import load_ldm, seed_everything
from utils.utils import SpatialTransform

VERSION = "XCATMultiScaleDescriptorAnatomyAuditV1.0"
STAGES = ("scale2_anchor", "scale2_to_scale1", "scale2_to_scale1_to_scale0")
MODES = ("expected", "map")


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


@torch.no_grad()
def adapted_descriptors(stack, moving, fixed, seed):
    moving_latent, fixed_latent = encode(stack.ldm, moving), encode(stack.ldm, fixed)
    scores = extract_scores_from_latents(
        stack.ldm, moving_latent, fixed_latent, stack.timesteps, seed + 100000,
    )
    return stack.descriptor(scores)


def staged_correspondence(adapted, candidate_chunk):
    outputs = {}
    moving2, fixed2 = adapted[2]["moving_fused"], adapted[2]["fixed_fused"]
    zero = fixed2.new_zeros((fixed2.shape[0], 2, *fixed2.shape[-2:]))
    scale2 = centered_local_cost(moving2, fixed2, zero, 3,
                                 candidate_chunk=candidate_chunk)
    outputs[STAGES[0]] = scale2

    moving1, fixed1 = adapted[1]["moving_fused"], adapted[1]["fixed_fused"]
    center1 = resize_feature_offset(scale2["offset"], fixed1.shape[-2:])
    scale1 = centered_local_cost(moving1, fixed1, center1, 1,
                                 candidate_chunk=candidate_chunk)
    outputs[STAGES[1]] = scale1

    moving0, fixed0 = adapted[0]["moving_fused"], adapted[0]["fixed_fused"]
    center0 = resize_feature_offset(scale1["offset"], fixed0.shape[-2:])
    scale0 = centered_local_cost(moving0, fixed0, center0, 1,
                                 candidate_chunk=candidate_chunk)
    outputs[STAGES[2]] = scale0
    return outputs


def stage_offsets(stage, native_shape):
    payload = {
        "probability": stage["probability"], "lattice": stage["lattice"],
        "center": stage["offset"] - stage["residual"],
    }
    return {
        "expected": resize_feature_offset(stage["offset"], native_shape),
        "map": resize_feature_offset(map_offset(payload), native_shape),
    }


def evaluate_direction(stack, transform, moving, fixed, moving_mask, fixed_mask,
                       patient, slice_id, source_phase, target_phase, opt):
    seed = stable_seed("multiscale_anatomy", opt.seed, patient, slice_id,
                       source_phase, target_phase)
    stages = staged_correspondence(
        adapted_descriptors(stack, moving, fixed, seed), opt.candidate_chunk
    )
    result = {}
    for stage_name, stage in stages.items():
        result[stage_name] = {}
        for mode, offset in stage_offsets(stage, fixed.shape[-2:]).items():
            result[stage_name][mode] = {
                "direct": direct_metrics(fixed_mask, moving_mask, offset, transform),
                "hit": endpoint_hit(fixed_mask, moving_mask, offset),
                "boundary": boundary_endpoint(fixed_mask, moving_mask, offset),
                "offset_magnitude_px": float(offset.square().sum(1).sqrt().mean()),
                "cost_entropy": float(stage["entropy"].mean()),
                "cost_peak": float(stage["peak"].mean()),
                "cost_margin": float(stage["margin"].mean()),
                "candidate_valid_fraction": float(stage["valid"].float().mean()),
            }
    return result


def flatten(patient, slice_id, phase, ratio, threshold, baseline, forward, reverse):
    row = {"patient": patient, "slice_id": slice_id, "phase": phase,
           "heart_area_ratio_small_over_large": ratio,
           "through_plane_extreme": ratio < threshold,
           **{f"baseline_{k}": v for k, v in baseline.items()}}
    for stage in STAGES:
        for mode in MODES:
            for direction, source in (("fwd", forward), ("rev", reverse)):
                data = source[stage][mode]
                prefix = f"{stage}_{mode}_{direction}"
                for k, v in data["direct"].items(): row[f"{prefix}_{k}"] = v
                for k, v in data["hit"].items(): row[f"{prefix}_heart_{k}"] = v
                for k, v in data["boundary"].items(): row[f"{prefix}_boundary_{k}"] = v
                for k in ("offset_magnitude_px", "cost_entropy", "cost_peak",
                          "cost_margin", "candidate_valid_fraction"):
                    row[f"{prefix}_{k}"] = data[k]
            for metric in ("dice", "assd_px", "hd95_px", "centroid_px"):
                row[f"{stage}_{mode}_symmetric_{metric}"] = .5 * (
                    row[f"{stage}_{mode}_fwd_{metric}"] + row[f"{stage}_{mode}_rev_{metric}"])
            for metric in ("hit_rate_all", "hit_rate_valid_only", "endpoint_valid_fraction"):
                row[f"{stage}_{mode}_symmetric_heart_{metric}"] = .5 * (
                    row[f"{stage}_{mode}_fwd_heart_{metric}"]
                    + row[f"{stage}_{mode}_rev_heart_{metric}"])
            for metric in ("mean_px", "median_px", "p95_px", "valid_fraction"):
                row[f"{stage}_{mode}_symmetric_boundary_{metric}"] = .5 * (
                    row[f"{stage}_{mode}_fwd_boundary_{metric}"]
                    + row[f"{stage}_{mode}_rev_boundary_{metric}"])
    return row


def summarize(rows):
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float))
            and k not in ("patient", "slice_id", "phase")]
    return {"pairs": len(rows), **{k: float(np.nanmean([float(r[k]) for r in rows]))
                                    for k in keys}}


def paired_bootstrap(rows, newer, older, metric, higher_better, samples, seed):
    clusters = sorted({int(r["slice_id"]) for r in rows})
    by_cluster = {c: [r for r in rows if int(r["slice_id"]) == c] for c in clusters}
    sign = 1.0 if higher_better else -1.0
    values_by_cluster = {
        c: np.asarray([sign * (r[f"{newer}_{metric}"] - r[f"{older}_{metric}"])
                       for r in by_cluster[c]], np.float64) for c in clusters
    }
    observed = np.concatenate(list(values_by_cluster.values()))
    rng = np.random.default_rng(seed); draws = []
    for _ in range(samples):
        picked = rng.choice(clusters, len(clusters), replace=True)
        draws.append(float(np.mean(np.concatenate([values_by_cluster[int(c)] for c in picked]))))
    cluster_means = np.asarray([v.mean() for v in values_by_cluster.values()])
    return {"benefit_positive_is_better": float(observed.mean()),
            "ci95_low": float(np.quantile(draws, .025)),
            "ci95_high": float(np.quantile(draws, .975)),
            "positive_cluster_fraction": float(np.mean(cluster_means > 0)),
            "clusters": len(clusters)}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


@torch.no_grad()
def main():
    opt = options(); seed_everything(opt.seed)
    if opt.patient == 4: raise ValueError("locked test patient 4 is forbidden")
    save = Path(opt.save_dir); save.mkdir(parents=True, exist_ok=True)
    ldm = load_ldm(opt.ldm_config, opt.ldm_ckpt); freeze(ldm)
    stack = FrozenDescriptorStack(ldm, opt.parent_descriptor_ckpt,
                                  opt.descriptor_kill_ckpt,
                                  opt.descriptor_audit_summary,
                                  "continued_control", torch.device("cuda"))
    transform = SpatialTransform().cuda().eval(); freeze(transform)
    rows = []
    for slice_id in range(SLICES):
        fixed_np = load_image(opt.data_root, opt.patient, 0, slice_id)
        low, high = float(fixed_np.min()), float(fixed_np.max())
        fixed = torch.from_numpy((fixed_np - low) / max(high - low, 1e-6))[None, None].cuda().float()
        fixed_mask = load_mask(opt.mask_root, opt.patient, 0, slice_id, "heart", fixed_np.shape)
        for phase in range(1, 10):
            moving_np = load_image(opt.data_root, opt.patient, phase, slice_id)
            moving = torch.from_numpy((moving_np - low) / max(high - low, 1e-6))[None, None].cuda().float()
            moving_mask = load_mask(opt.mask_root, opt.patient, phase, slice_id,
                                    "heart", moving_np.shape)
            forward = evaluate_direction(stack, transform, moving, fixed, moving_mask,
                                         fixed_mask, opt.patient, slice_id, phase, 0, opt)
            reverse = evaluate_direction(stack, transform, fixed, moving, fixed_mask,
                                         moving_mask, opt.patient, slice_id, 0, phase, opt)
            ratio = float(min(moving_mask.sum(), fixed_mask.sum()) /
                          max(int(moving_mask.sum()), int(fixed_mask.sum()), 1))
            rows.append(flatten(opt.patient, slice_id, phase, ratio,
                                opt.area_ratio_threshold,
                                anatomy_metrics(moving_mask, fixed_mask), forward, reverse))
            print(f"[Multiscale anatomy] {len(rows)}/171 slice={slice_id} phase={phase}", flush=True)

    q4 = float(np.quantile([r["baseline_centroid_px"] for r in rows], .75))
    groups = {"all": rows,
              "large_motion_q4": [r for r in rows if r["baseline_centroid_px"] >= q4],
              "2d_feasible": [r for r in rows if not r["through_plane_extreme"]],
              "through_plane_extreme": [r for r in rows if r["through_plane_extreme"]]}
    report = {"version": VERSION, "patient": opt.patient, "test_patient_4_read": False,
              "large_motion_threshold_centroid_px": q4,
              "groups": {k: summarize(v) if v else {"pairs": 0} for k, v in groups.items()},
              "paired_stage_bootstrap": {},
              "interpretation_contract": {
                  "purpose": "select a coarse anatomy anchor; not a deployable deformation field",
                  "expected_and_map_both_reported": True,
                  "all_offsets_converted_to_native_pixels": True,
                  "organ_metrics_limit": "no internal pointwise anatomy ground truth"}}
    comparisons = ((STAGES[1], STAGES[0]), (STAGES[2], STAGES[1]))
    metric_specs = (("symmetric_dice", True), ("symmetric_assd_px", False),
                    ("symmetric_hd95_px", False), ("symmetric_centroid_px", False),
                    ("symmetric_boundary_p95_px", False),
                    ("symmetric_heart_hit_rate_all", True))
    index = 0
    for group_name in ("all", "large_motion_q4", "2d_feasible"):
        for mode in MODES:
            for newer, older in comparisons:
                for metric, higher in metric_specs:
                    key = f"{group_name}:{mode}:{newer}_vs_{older}:{metric}"
                    report["paired_stage_bootstrap"][key] = paired_bootstrap(
                        groups[group_name], f"{newer}_{mode}", f"{older}_{mode}",
                        metric, higher, opt.bootstrap_samples, opt.seed + index)
                    index += 1
    write_csv(save / "per_pair.csv", rows)
    (save / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
