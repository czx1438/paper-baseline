"""Fair kill test for count-robust, deformation-equivariant XCAT LDM descriptors."""
from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from xcat_geometry_descriptor_common_v1 import (
    LOCKED_TEST_PATIENTS,
    RADII,
    TRAIN_PATIENTS,
    VAL_PATIENTS,
    assert_split,
    descriptor_metrics,
    extract_scores,
    local_cost,
    region_weights,
    target_at_scale,
    tensor_image,
    weighted_correspondence_loss,
)
from xcat_heart_motion_synthesis_common_v1 import (
    foreground_from_dark_range,
    load_image,
    load_mask,
    normalize_sequence,
    normalized_to_pixel,
    synthesize_sequence,
    warp,
)

VERSION = "XCATEquivariantCountDescriptorKillTestV1.0"
NOISE_LEVELS = (0, 1, 2, 3)


def seed_all(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def empirical_pet_view(image, seed: int, severity: int):
    """Empirical reconstructed-PET perturbation; not claimed to be raw Poisson physics."""
    severity = int(severity)
    if severity not in NOISE_LEVELS:
        raise ValueError(f"severity must be one of {NOISE_LEVELS}")
    rng = np.random.default_rng(int(seed))
    x = np.asarray(image, np.float32)
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    z = np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    strength = (0.45, 0.85, 1.25, 1.70)[severity]
    z = np.power(z, float(rng.uniform(1.0 - .07 * strength, 1.0 + .07 * strength)))
    z *= float(rng.uniform(1.0 - .05 * strength, 1.0 + .05 * strength))
    yy, xx = np.mgrid[-1:1:complex(z.shape[0]), -1:1:complex(z.shape[1])]
    z *= 1.0 + float(rng.uniform(-.035, .035)) * strength * yy
    z *= 1.0 + float(rng.uniform(-.025, .025)) * strength * xx
    blur_hi = (.30, .55, .85, 1.15)[severity]
    z = gaussian_filter(z, float(rng.uniform(0.0, blur_hi)))
    # Heteroscedastic empirical image-domain noise.  Independent views receive
    # independent draws while preserving the same geometric ground truth.
    sigma = (.0035 + .0080 * np.sqrt(np.clip(z, 0, 1))) * strength
    z += rng.normal(0.0, 1.0, z.shape).astype(np.float32) * sigma
    return np.clip(z, 0.0, 1.0).astype(np.float32)


def carrier(xcat_root, mask_root, patient: int, slice_id: int):
    images = normalize_sequence([load_image(xcat_root, patient, phase, slice_id) for phase in range(10)])
    fixed = images[0]
    heart = load_mask(mask_root, patient, 0, slice_id, "heart", fixed.shape)
    liver = load_mask(mask_root, patient, 0, slice_id, "liver", fixed.shape)
    foreground, _ = foreground_from_dark_range(fixed)
    weights, regions = region_weights(heart, liver, foreground)
    return fixed, heart, liver, foreground, weights, regions


def geometry_case(opt, donors, role: str, geometry_index: int, severity: int, device):
    patients = TRAIN_PATIENTS if role == "train" else VAL_PATIENTS
    assert_split(patients, role)
    patient = int(patients[int(geometry_index) % len(patients)])
    slice_id = int((int(geometry_index) * 7 + 3) % 19) if role == "train" else int(geometry_index % 19)
    replica = int(geometry_index // (len(patients) * 19 if role == "train" else 19))
    phase = int((int(geometry_index) * 5 + replica * 2) % 9 + 1) if role == "train" else int(replica % 9 + 1)
    fixed, heart, liver, foreground, weights, regions = carrier(
        opt.xcat_root, opt.mask_root, patient, slice_id
    )
    donor_index = int((int(geometry_index) * 11 + replica * 17 + 5) % len(donors))
    geometry_seed = int(opt.seed) + (1000003 if role == "train" else 7000001) + int(geometry_index) * 7919
    records, _ = synthesize_sequence(
        fixed, heart, liver, geometry_seed, device="cpu", donor_trajectory=donors[donor_index]
    )
    record = records[phase - 1]
    base = int(opt.seed) + int(geometry_index) * 104729 + int(severity) * 1009 + (0 if role == "train" else 90000001)
    fixed_a = empirical_pet_view(fixed, base + 1, severity)
    moving_a = empirical_pet_view(record["moving"], base + 2, severity)
    fixed_b = empirical_pet_view(fixed, base + 3, severity)
    moving_b = empirical_pet_view(record["moving"], base + 4, severity)
    forward = torch.from_numpy(record["forward"])[None].to(device)
    native = normalized_to_pixel(forward).square().sum(1).sqrt()[0].cpu().numpy()
    heart_region = regions["heart_boundary"] | regions["heart_core"]
    values = native[heart_region]
    noise_rmse = .5 * (
        float(np.sqrt(np.mean((fixed_a - fixed_b) ** 2)))
        + float(np.sqrt(np.mean((moving_a - moving_b) ** 2)))
    )
    return {
        "fixed_a": tensor_image(fixed_a, device),
        "moving_a": tensor_image(moving_a, device),
        "fixed_b": tensor_image(fixed_b, device),
        "moving_b": tensor_image(moving_b, device),
        "forward": forward,
        "weight": tensor_image(weights, device),
        "regions": regions,
        "patient": patient,
        "slice": slice_id,
        "phase": phase,
        "geometry_id": int(geometry_index),
        "severity": int(severity),
        "noise_view_rmse": noise_rmse,
        "motion_mean_px": float(values.mean()),
        "motion_p95_px": float(np.quantile(values, .95)),
        "donor_index": donor_index,
    }


def split_views(output):
    """Split adapter output with batch order [view A, view B]."""
    result = []
    for item in output:
        if item["moving_fused"].shape[0] != 2:
            raise ValueError("kill-test adapter expects exactly two appearance views")
        result.append({
            key: (value[:1], value[1:]) if torch.is_tensor(value) and value.ndim >= 4 else value
            for key, value in item.items()
        })
    return result


def weighted_mean(value, weight):
    w = weight[:, 0]
    return (value * w).sum() / w.sum().clamp_min(1e-6)


def cosine_loss(first, second, weight):
    return weighted_mean(1.0 - (first * second).sum(1), weight)


def scaled_normalized_field(forward, size):
    # Forward fields in this repository store normalized displacements.  Their
    # vector values therefore remain normalized when only the grid is resized.
    return F.interpolate(forward, size=size, mode="bilinear", align_corners=True)


def aligned_equivariance_loss(moving_descriptor, fixed_descriptor, forward, weight):
    field = scaled_normalized_field(forward, fixed_descriptor.shape[-2:])
    aligned = warp(moving_descriptor, field, padding="zeros")
    support = warp(torch.ones_like(weight), field, padding="zeros")
    valid_weight = weight * (support > .999).to(weight.dtype)
    return cosine_loss(aligned, fixed_descriptor, valid_weight)


def descriptor_training_loss(model, scores, forward, weight, equivariance_weight=0.0,
                             count_weight=0.0, preservation_weight=.03):
    views = split_views(model(scores))
    total = forward.sum() * 0.0
    corr_total = total.clone(); eq_total = total.clone(); count_total = total.clone(); preserve_total = total.clone()
    valid_pixels = 0
    for scale, item in enumerate(views):
        size = item["moving_fused"][0].shape[-2:]
        target = target_at_scale(forward, size)
        local_weight = F.interpolate(weight, size=size, mode="nearest")
        for view in (0, 1):
            moving = item["moving_fused"][view]
            fixed = item["fixed_fused"][view]
            cost = local_cost(moving, fixed, RADII[scale])
            loss, meta = weighted_correspondence_loss(cost, target, local_weight, RADII[scale])
            corr_total = corr_total + .5 * loss / float(scale + 1)
            valid_pixels += int(meta.get("valid", 0))
            eq_total = eq_total + .5 * aligned_equivariance_loss(
                moving, fixed, forward, local_weight
            ) / float(scale + 1)
            base_m = item["moving_base"][view]
            base_f = item["fixed_base"][view]
            single_m = item["moving_single"][view]
            single_f = item["fixed_single"][view]
            preserve_total = preserve_total + .5 * (
                (single_m - base_m).square().mean() + (single_f - base_f).square().mean()
            ) / float(scale + 1)
        count_total = count_total + .5 * (
            cosine_loss(item["moving_fused"][0], item["moving_fused"][1], local_weight)
            + cosine_loss(item["fixed_fused"][0], item["fixed_fused"][1], local_weight)
        ) / float(scale + 1)
    total = corr_total + float(equivariance_weight) * eq_total + float(count_weight) * count_total + float(preservation_weight) * preserve_total
    return total, {
        "correspondence": corr_total,
        "equivariance": eq_total,
        "count_consistency": count_total,
        "preservation": preserve_total,
        "valid_pixels": valid_pixels,
    }


@torch.no_grad()
def output_metrics(method, output, forward, regions, scale=0):
    size = output["moving_fused"][0].shape[-2:]
    target = target_at_scale(forward, size)
    cost = local_cost(output["moving_fused"][0], output["fixed_fused"][0], RADII[scale])
    rows = []
    for region_name, region in regions.items():
        valid = F.interpolate(tensor_image(region.astype(np.float32), forward.device), size=size, mode="nearest")
        metric = descriptor_metrics(cost["offset"], target, valid)
        if not metric.get("pixels", 0):
            continue
        v = valid[:, 0] > 0
        consistency = .5 * (
            cosine_loss(output["moving_fused"][0], output["moving_fused"][1], valid)
            + cosine_loss(output["fixed_fused"][0], output["fixed_fused"][1], valid)
        )
        equivariance = aligned_equivariance_loss(
            output["moving_fused"][0], output["fixed_fused"][0], forward, valid
        )
        rows.append({
            "method": method,
            "scale": int(scale),
            "region": region_name,
            **metric,
            "entropy": float(cost["entropy"][v].mean()),
            "margin": float(cost["margin"][v].mean()),
            "peak": float(cost["peak"][v].mean()),
            "count_consistency_loss": float(consistency),
            "aligned_equivariance_loss": float(equivariance),
        })
    return rows


@torch.no_grad()
def method_metrics(method, model, scores, forward, regions, scale=0):
    output = split_views(model(scores))[scale]
    return output_metrics(method, output, forward, regions, scale)


@torch.no_grad()
def projected_metrics(method, model, scores, forward, regions, scale=0):
    """Evaluate the fixed projection in the parent adapter without its learned delta."""
    output = split_views(model(scores))[scale]
    projected = dict(output)
    projected["moving_fused"] = output["moving_base"]
    projected["fixed_fused"] = output["fixed_base"]
    return output_metrics(method, projected, forward, regions, scale)


@torch.no_grad()
def identity_metrics(method, model, scores, regions, scale=0):
    output = split_views(model(scores))[scale]
    size = output["moving_fused"][0].shape[-2:]
    zero = output["moving_fused"][0].new_zeros((1, 2, *size))
    cost = local_cost(output["moving_fused"][0], output["fixed_fused"][0], RADII[scale])
    rows = []
    for region_name, region in regions.items():
        valid = F.interpolate(
            tensor_image(region.astype(np.float32), zero.device), size=size, mode="nearest"
        )
        metric = descriptor_metrics(cost["offset"], zero, valid)
        if metric.get("pixels", 0):
            rows.append({"method": method, "scale": int(scale), "region": region_name, **metric})
    return rows


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def aggregate_rows(rows, motion_threshold):
    groups = defaultdict(list)
    for row in rows:
        large = float(row["motion_p95_px"]) >= float(motion_threshold)
        high_noise = int(row["severity"]) >= 2
        subsets = ["overall"]
        if large: subsets.append("large_motion_q4")
        if high_noise: subsets.append("high_noise")
        if large and high_noise: subsets.append("large_motion_high_noise")
        for subset in subsets:
            groups[(row["method"], row["region"], subset)].append(row)
    summary = []
    metric_names = (
        "epe_mean", "epe_median", "epe_p95", "pck1", "pck2", "pck4",
        "entropy", "margin", "peak", "count_consistency_loss", "aligned_equivariance_loss",
    )
    for (method, region, subset), values in groups.items():
        item = {"method": method, "region": region, "subset": subset, "pairs": len(values)}
        for metric in metric_names:
            present = [float(row[metric]) for row in values if metric in row and row[metric] not in (None, "")]
            if present: item[metric] = float(np.mean(present))
        summary.append(item)
    return summary


def cluster_bootstrap(rows, reference, candidate, region, subset, motion_threshold,
                      repetitions=2000, seed=20260809):
    selected = []
    for row in rows:
        if row["region"] != region or row["method"] not in (reference, candidate): continue
        large = float(row["motion_p95_px"]) >= float(motion_threshold)
        high = int(row["severity"]) >= 2
        include = subset == "overall" or (subset == "large_motion_q4" and large) or \
            (subset == "high_noise" and high) or (subset == "large_motion_high_noise" and large and high)
        if include: selected.append(row)
    by_key = defaultdict(dict)
    for row in selected:
        key = (int(row["slice"]), int(row["geometry_id"]), int(row["severity"]))
        by_key[key][row["method"]] = row
    pairs = [value for value in by_key.values() if reference in value and candidate in value]
    clusters = sorted({int(value[reference]["slice"]) for value in pairs})
    if not pairs or not clusters:
        raise RuntimeError(f"empty paired bootstrap for {reference} vs {candidate} {subset}")
    metrics = {"epe_mean": "lower", "epe_p95": "lower", "pck1": "higher", "pck2": "higher",
               "count_consistency_loss": "lower", "aligned_equivariance_loss": "lower"}
    rng = np.random.default_rng(int(seed)); output = []
    for metric, direction in metrics.items():
        cluster_values = {}
        for cluster in clusters:
            values = []
            for pair in pairs:
                if int(pair[reference]["slice"]) != cluster: continue
                ref = float(pair[reference][metric]); cand = float(pair[candidate][metric])
                values.append((ref - cand) if direction == "lower" else (cand - ref))
            cluster_values[cluster] = float(np.mean(values))
        observed = float(np.mean(list(cluster_values.values())))
        draws = []
        for _ in range(int(repetitions)):
            sampled = rng.choice(clusters, size=len(clusters), replace=True)
            draws.append(float(np.mean([cluster_values[int(item)] for item in sampled])))
        output.append({
            "reference": reference, "candidate": candidate, "region": region, "subset": subset,
            "metric": metric, "positive_means_candidate_better": True, "clusters": len(clusters),
            "mean_benefit": observed, "ci95_low": float(np.quantile(draws, .025)),
            "ci95_high": float(np.quantile(draws, .975)),
            "positive_cluster_fraction": float(np.mean([value > 0 for value in cluster_values.values()])),
        })
    return output
