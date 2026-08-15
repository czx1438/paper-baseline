#!/usr/bin/env python3
"""Can mask-free evidence predict whether V2 correction beats the descriptor?"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import spearmanr

from TransModels.LDMMorph import LDMMorph
from TransModels.XCATCorrespondenceConditionedLWCAV1 import (
    CorrespondenceConditionedDiffeomorphic,
    CorrespondenceConditionedLDMMorph,
)
from train_xcat_cc_lwca_v1 import FrozenDescriptorStack
from train_xcat_phase_graph_registration_v1 import freeze
from utils.utils import SpatialTransform
from xcat_anatomy_metrics_v1 import anatomy_metrics, warp_binary_mask
from xcat_cc_lwca_common_v1 import (
    build_correspondence, centered_local_cost, resize_feature_offset, stable_seed,
)
from xcat_geometry_descriptor_common_v1 import encode, extract_scores_from_latents, sha256
from xcat_phase_graph_common_v1 import SLICES, load_image, load_mask
from xcat_registration_runtime_v1 import load_ldm, seed_everything


VERSION = "XCATPreserveVsCorrectUtilityAuditV1.1"
GOOD_PX, BAD_PX = 2.0, 8.0
UTILITY_MARGIN_PX = 1.0
LARGE_MOTION_THRESHOLD_PX = 21.540577046975454
BASE_FEATURES = (
    "posterior_entropy",
    "margin_uncertainty",
    "peak_uncertainty",
    "expected_map_disagreement_px",
    "cross_scale_disagreement_px",
    "cycle_error_px",
    "local_inconsistency_r5_px",
    "local_inconsistency_r9_px",
    "ldm_match_uncertainty",
    "pet_local_ncc_uncertainty",
    "endpoint_oob",
    "invalid_candidate_count",
)
FIXED_COMBINATIONS = {
    "posterior_rank_mean": (
        "posterior_entropy", "margin_uncertainty", "peak_uncertainty"
    ),
    "geometry_rank_mean": (
        "expected_map_disagreement_px", "cross_scale_disagreement_px",
        "cycle_error_px", "local_inconsistency_r5_px",
    ),
    "appearance_rank_mean": (
        "ldm_match_uncertainty", "pet_local_ncc_uncertainty"
    ),
    "all_evidence_rank_mean": BASE_FEATURES,
}


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="./xcat_data")
    p.add_argument("--mask_root", default="./ldm/data/coronal_slice_npz")
    p.add_argument("--ldm_config", required=True)
    p.add_argument("--ldm_ckpt", required=True)
    p.add_argument("--parent_descriptor_ckpt", required=True)
    p.add_argument("--descriptor_kill_ckpt", required=True)
    p.add_argument("--descriptor_audit_summary", required=True)
    p.add_argument("--v2_checkpoint", required=True)
    p.add_argument("--anchor2_checkpoint", required=True)
    p.add_argument("--previous_badness_summary", required=True)
    p.add_argument("--checkpoint_step", type=int, default=5000)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--patient", type=int, default=2)
    p.add_argument("--seed", type=int, default=20260808)
    p.add_argument("--candidate_chunk", type=int, default=16)
    p.add_argument("--bootstrap_samples", type=int, default=1000)
    return p.parse_args()


def surface(mask):
    value = np.asarray(mask, bool)
    return value & ~ndimage.binary_erosion(value)


def map_offset(stage):
    probability, lattice = stage["probability"], stage["lattice"]
    index = probability.argmax(1)
    residual = lattice[index.reshape(-1)].reshape(
        index.shape[0], index.shape[1], index.shape[2], 2
    ).permute(0, 3, 1, 2)
    return stage["offset"] - stage["residual"] + residual


@torch.no_grad()
def correspondence_fields(stack, moving, fixed, seed, chunk):
    moving_latent, fixed_latent = encode(stack.ldm, moving), encode(stack.ldm, fixed)
    scores = extract_scores_from_latents(
        stack.ldm, moving_latent, fixed_latent, stack.timesteps, seed + 100000
    )
    adapted = stack.descriptor(scores)
    outputs = []
    moving2, fixed2 = adapted[2]["moving_fused"], adapted[2]["fixed_fused"]
    zero = fixed2.new_zeros((fixed2.shape[0], 2, *fixed2.shape[-2:]))
    outputs.append(centered_local_cost(moving2, fixed2, zero, 3, candidate_chunk=chunk))
    moving1, fixed1 = adapted[1]["moving_fused"], adapted[1]["fixed_fused"]
    center1 = resize_feature_offset(outputs[-1]["offset"], fixed1.shape[-2:])
    outputs.append(centered_local_cost(moving1, fixed1, center1, 1, candidate_chunk=chunk))
    moving0, fixed0 = adapted[0]["moving_fused"], adapted[0]["fixed_fused"]
    center0 = resize_feature_offset(outputs[-1]["offset"], fixed0.shape[-2:])
    outputs.append(centered_local_cost(moving0, fixed0, center0, 1, candidate_chunk=chunk))
    production, _ = build_correspondence(
        adapted, "v2_swin_context_r1", seed + 200000, chunk
    )
    if not torch.allclose(
        production["expected_offset"], outputs[-1]["offset"], atol=1e-6, rtol=0.0
    ):
        difference = float(
            (production["expected_offset"] - outputs[-1]["offset"]).abs().max()
        )
        raise RuntimeError(f"manual hierarchy differs from production V2: {difference}")
    native_shape = fixed.shape[-2:]
    final, coarse = outputs[-1], outputs[-2]
    raw_scores, raw_semantics = stack.raw_scores_and_semantics(
        moving_latent, fixed_latent, 1, seed
    )
    return {
        "expected": resize_feature_offset(final["offset"], native_shape)[0].cpu().numpy(),
        "map": resize_feature_offset(map_offset(final), native_shape)[0].cpu().numpy(),
        "coarse_expected": resize_feature_offset(coarse["offset"], native_shape)[0].cpu().numpy(),
        "entropy": resize_scalar(final["entropy"], native_shape),
        "margin": resize_scalar(final["margin"], native_shape),
        "peak": resize_scalar(final["peak"], native_shape),
        "valid_count": F.interpolate(
            final["valid"].sum(1, keepdim=True).float(), size=native_shape, mode="nearest"
        )[0, 0].cpu().numpy(),
        "moving_descriptor": moving0,
        "fixed_descriptor": fixed0,
        "expected_scale0": final["offset"],
        "raw_scores": raw_scores,
        "raw_semantics": raw_semantics,
        "production_correspondence": production,
    }


def displacement_to_pixels(displacement):
    value = displacement.detach().clone()
    value[:, 0] *= max(value.shape[-2] - 1, 1) / 2.0
    value[:, 1] *= max(value.shape[-1] - 1, 1) / 2.0
    return value


def load_registration_model(path, expected_step):
    payload = torch.load(path, map_location="cpu")
    if payload.get("method") != "v2_swin_context_r1":
        raise RuntimeError(f"unexpected method in {path}: {payload.get('method')}")
    if int(payload.get("step", -1)) != expected_step:
        raise RuntimeError(
            f"checkpoint step mismatch: {payload.get('step')} != {expected_step}"
        )
    saved = payload.get("options", {})
    base = LDMMorph(256, 384, 640, 896, use_ldm=True, use_motion_film=False)
    backbone = CorrespondenceConditionedLDMMorph(
        base, "v2_swin_context_r1", pair_score_channels=256
    )
    model = CorrespondenceConditionedDiffeomorphic(
        backbone, int(saved.get("integration_steps", 6)),
        float(saved.get("velocity_limit", .25)),
    ).cuda().eval()
    model.load_state_dict(payload["model_state_dict"], strict=True)
    freeze(model)
    return model, payload


def registration_field(model, source, target, fields):
    output = model(
        source, target, *fields["raw_scores"],
        correspondence=fields["production_correspondence"],
        moving_semantic=fields["raw_semantics"]["moving"],
        fixed_semantic=fields["raw_semantics"]["fixed"],
    )
    return displacement_to_pixels(output["displacement"])


def resize_scalar(value, shape):
    return F.interpolate(
        value[:, None], size=shape, mode="bilinear", align_corners=True
    )[0, 0].cpu().numpy()


def endpoint_coordinates(field):
    h, w = field.shape[-2:]
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    y, x = yy + field[0], xx + field[1]
    valid = (y >= 0) & (y <= h - 1) & (x >= 0) & (x <= w - 1)
    return y, x, valid


def sample_scalar(value, y, x, order=1):
    h, w = value.shape[-2:]
    return ndimage.map_coordinates(
        np.asarray(value, np.float32),
        [np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)],
        order=order, mode="nearest",
    )


def boundary_error(moving_mask, field):
    y, x, valid = endpoint_coordinates(field)
    h, w = moving_mask.shape
    cy, cx = np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)
    distance = ndimage.distance_transform_edt(~surface(moving_mask))
    inside = sample_scalar(distance, y, x)
    outside = np.hypot(y - cy, x - cx)
    return inside + outside, valid


def local_inconsistency(field, size):
    median = np.stack([
        ndimage.median_filter(field[c], size=size, mode="nearest") for c in range(2)
    ])
    return np.sqrt(np.sum((field - median) ** 2, axis=0))


def descriptor_match_uncertainty(fields):
    moving = F.normalize(fields["moving_descriptor"], dim=1)
    fixed = F.normalize(fields["fixed_descriptor"], dim=1)
    offset = fields["expected_scale0"]
    b, _, h, w = offset.shape
    yy, xx = torch.meshgrid(
        torch.arange(h, device=offset.device, dtype=offset.dtype),
        torch.arange(w, device=offset.device, dtype=offset.dtype), indexing="ij"
    )
    grid = torch.stack((xx[None] + offset[:, 1], yy[None] + offset[:, 0]), dim=-1)
    grid[..., 0] = 2.0 * grid[..., 0] / max(w - 1, 1) - 1.0
    grid[..., 1] = 2.0 * grid[..., 1] / max(h - 1, 1) - 1.0
    sampled = F.grid_sample(
        moving, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )
    similarity = (sampled * fixed).sum(1).clamp(-1, 1)
    return resize_scalar(1.0 - similarity, fields["expected"].shape[-2:])


def pet_local_ncc_uncertainty(fixed, moving, field, window=9):
    y, x, _ = endpoint_coordinates(field)
    warped = sample_scalar(moving, y, x)
    f, m = np.asarray(fixed, np.float32), np.asarray(warped, np.float32)
    mean_f = ndimage.uniform_filter(f, window, mode="nearest")
    mean_m = ndimage.uniform_filter(m, window, mode="nearest")
    cov = ndimage.uniform_filter(f * m, window, mode="nearest") - mean_f * mean_m
    var_f = ndimage.uniform_filter(f * f, window, mode="nearest") - mean_f ** 2
    var_m = ndimage.uniform_filter(m * m, window, mode="nearest") - mean_m ** 2
    ncc = cov / np.sqrt(np.maximum(var_f * var_m, 1e-8))
    return 1.0 - np.clip(ncc, -1.0, 1.0)


def cycle_error(forward, reverse):
    y, x, _ = endpoint_coordinates(forward)
    ry = sample_scalar(reverse[0], y, x)
    rx = sample_scalar(reverse[1], y, x)
    return np.sqrt((forward[0] + ry) ** 2 + (forward[1] + rx) ** 2)


def rank_percentile(values):
    values = np.asarray(values, np.float64)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    result = np.empty(len(values), np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        result[order[start:end]] = (start + end) / (2.0 * max(len(values), 1))
        start = end
    return result


def auroc(score, label):
    score, label = np.asarray(score), np.asarray(label, bool)
    p, n = int(label.sum()), int((~label).sum())
    if not p or not n:
        return float("nan")
    ranks = rank_percentile(score) * len(score) - .5
    return float((ranks[label].sum() - p * (p - 1) / 2) / (p * n))


def average_precision(score, label):
    score, label = np.asarray(score), np.asarray(label, bool)
    p = int(label.sum())
    if not p:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    score, label = score[order], label[order]
    ends = np.r_[np.flatnonzero(score[1:] != score[:-1]) + 1, len(score)]
    tp = np.cumsum(label)[ends - 1].astype(float)
    recall, precision = tp / p, tp / ends
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def metric(score, label):
    return {
        "points": len(score), "positive_prevalence": float(np.mean(label)),
        "auroc": auroc(score, label), "auprc": average_precision(score, label),
    }


def macro_slice_bootstrap(rows, score_key, label_key, samples, seed):
    slices = sorted({int(row["slice_id"]) for row in rows})
    per_slice = []
    for item in slices:
        selected = [row for row in rows if int(row["slice_id"]) == item]
        per_slice.append(metric(
            [row[score_key] for row in selected], [row[label_key] for row in selected]
        ))
    matrix = np.asarray([[m["auroc"], m["auprc"]] for m in per_slice])
    rng = np.random.default_rng(seed); draws = []
    for _ in range(samples):
        picked = rng.integers(0, len(slices), size=len(slices))
        draws.append(np.nanmean(matrix[picked], axis=0))
    draws = np.asarray(draws)
    return {
        name: {
            "macro_slice_mean": float(np.nanmean(matrix[:, index])),
            "ci95_low": float(np.nanquantile(draws[:, index], .025)),
            "ci95_high": float(np.nanquantile(draws[:, index], .975)),
            "clusters": len(slices),
        } for index, name in enumerate(("auroc", "auprc"))
    }


def mask_free_rank_combinations(maps, domain):
    """Rank over PET foreground/support before Heart judge points are selected."""
    ranks = {}
    for feature in BASE_FEATURES:
        value = np.asarray(maps[feature], np.float64)
        valid = np.asarray(domain, bool) & np.isfinite(value)
        ranked = np.full(value.shape, np.nan, np.float64)
        ranked[valid] = rank_percentile(value[valid])
        ranks[feature] = ranked
    output = {}
    for name, features in FIXED_COMBINATIONS.items():
        stacked = np.stack([ranks[key] for key in features])
        count = np.isfinite(stacked).sum(0)
        output[name] = np.divide(
            np.nansum(stacked, axis=0), count,
            out=np.full(count.shape, np.nan, np.float64), where=count > 0,
        )
    return output


def grouped_oof_logistic(rows, label_key, output_key):
    features = list(BASE_FEATURES)
    x = np.asarray([[row[key] for key in features] for row in rows], np.float64)
    y = np.asarray([row[label_key] for row in rows], np.int64)
    groups = np.asarray([int(row["slice_id"]) % 5 for row in rows])
    output = np.full(len(rows), np.nan)
    coefficients = []
    for fold in range(5):
        train, test = groups != fold, groups == fold
        mean, std = x[train].mean(0), x[train].std(0)
        std[std < 1e-8] = 1.0
        train_x, test_x = (x[train] - mean) / std, (x[test] - mean) / std
        train_y = y[train].astype(np.float64)
        positives = max(float(train_y.sum()), 1.0)
        negatives = max(float(len(train_y) - train_y.sum()), 1.0)
        sample_weight = np.where(
            train_y > .5, len(train_y) / (2.0 * positives),
            len(train_y) / (2.0 * negatives),
        )
        ridge = 1e-3

        def objective(theta):
            weights, intercept = theta[:-1], theta[-1]
            logits = train_x @ weights + intercept
            losses = np.logaddexp(0.0, logits) - train_y * logits
            probability = expit(logits)
            residual = sample_weight * (probability - train_y)
            value = float(np.mean(sample_weight * losses) + .5 * ridge * np.dot(weights, weights))
            gradient = np.r_[
                train_x.T @ residual / len(train_y) + ridge * weights,
                residual.mean(),
            ]
            return value, gradient

        fitted = minimize(
            objective, np.zeros(train_x.shape[1] + 1, np.float64), jac=True,
            method="L-BFGS-B", options={"maxiter": 300, "ftol": 1e-10},
        )
        if not fitted.success:
            raise RuntimeError(f"OOF logistic fold {fold} failed: {fitted.message}")
        weights, intercept = fitted.x[:-1], float(fitted.x[-1])
        output[test] = expit(test_x @ weights + intercept)
        coefficients.append({
            "fold": fold,
            "test_slices": sorted({int(rows[i]["slice_id"]) for i in np.flatnonzero(test)}),
            "standardized_coefficients": dict(zip(features, weights.tolist())),
            "intercept": intercept,
            "optimizer_iterations": int(fitted.nit),
            "optimizer_final_objective": float(fitted.fun),
        })
    if not np.isfinite(output).all():
        raise RuntimeError("OOF logistic predictions are incomplete")
    for row, value in zip(rows, output):
        row[output_key] = float(value)
    return coefficients


def write_csv(path, rows):
    keys = []
    for row in rows:
        for key in row:
            if key not in keys: keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader(); writer.writerows(rows)


def utility_contingency(rows, mode, large_only=False):
    selected = [r for r in rows if not large_only or r["large_motion"]]
    output = {}
    for quality in ("good", "mid", "bad"):
        subset = [r for r in selected if r[f"{mode}_quality"] == quality]
        counts = {
            label: sum(r[f"{mode}_utility_class"] == label for r in subset)
            for label in ("preserve", "correct", "ambiguous")
        }
        total = max(len(subset), 1)
        output[quality] = {
            "points": len(subset),
            **{f"{key}_points": int(value) for key, value in counts.items()},
            **{f"{key}_fraction": float(value / total) for key, value in counts.items()},
        }
    return output


def pair_correlation_bootstrap(pair_rows, x_key, y_key, samples, seed, large_only):
    selected = [
        r for r in pair_rows
        if (not large_only or r["large_motion"])
        and np.isfinite(r[x_key]) and np.isfinite(r[y_key])
    ]
    observed = float(spearmanr(
        [r[x_key] for r in selected], [r[y_key] for r in selected]
    ).statistic)
    slices = sorted({int(r["slice_id"]) for r in selected})
    grouped = {s: [r for r in selected if int(r["slice_id"]) == s] for s in slices}
    rng = np.random.default_rng(seed); draws = []
    for _ in range(samples):
        picked = rng.choice(slices, len(slices), replace=True)
        sample = [r for s in picked for r in grouped[int(s)]]
        draws.append(float(spearmanr(
            [r[x_key] for r in sample], [r[y_key] for r in sample]
        ).statistic))
    return {
        "spearman": observed,
        "ci95_low": float(np.nanquantile(draws, .025)),
        "ci95_high": float(np.nanquantile(draws, .975)),
        "clusters": len(slices), "pairs": len(selected),
    }


@torch.no_grad()
def main():
    opt = options(); seed_everything(opt.seed)
    if opt.patient == 4: raise ValueError("patient4 is locked")
    save = Path(opt.save_dir); save.mkdir(parents=True, exist_ok=True)
    ldm = load_ldm(opt.ldm_config, opt.ldm_ckpt); freeze(ldm)
    stack = FrozenDescriptorStack(
        ldm, opt.parent_descriptor_ckpt, opt.descriptor_kill_ckpt,
        opt.descriptor_audit_summary, "continued_control", torch.device("cuda")
    )
    v2, v2_payload = load_registration_model(opt.v2_checkpoint, opt.checkpoint_step)
    anchor2, anchor2_payload = load_registration_model(
        opt.anchor2_checkpoint, opt.checkpoint_step
    )
    for field in ("seed", "data_seed", "graph_mode", "smth_labda", "inverse_w", "lr"):
        left = v2_payload.get("options", {}).get(field, v2_payload.get(field))
        right = anchor2_payload.get("options", {}).get(field, anchor2_payload.get(field))
        if left != right:
            raise RuntimeError(f"V2/Anchor2 protocol mismatch for {field}: {left} != {right}")
    if not v2_payload.get("initial_checkpoint_sha256"):
        raise RuntimeError("V2 checkpoint lacks shared-step0 provenance")
    if v2_payload.get("initial_checkpoint_sha256") != anchor2_payload.get("initial_checkpoint_sha256"):
        raise RuntimeError("V2/Anchor2 shared step0 mismatch")
    for field in ("ldm_sha256", "parent_descriptor_sha256", "descriptor_kill_sha256"):
        left, right = v2_payload.get(field), anchor2_payload.get(field)
        if not left or left != right:
            raise RuntimeError(f"V2/Anchor2 {field} mismatch: {left} != {right}")
    if anchor2_payload.get("options", {}).get("anchor_mode") != "entropy_aware":
        raise RuntimeError("anchor2 checkpoint is not entropy_aware")
    transform = SpatialTransform().cuda().eval(); freeze(transform)
    rows, pair_rows = [], []
    for slice_id in range(SLICES):
        fixed_np = load_image(opt.data_root, opt.patient, 0, slice_id)
        lo, hi = float(fixed_np.min()), float(fixed_np.max())
        normalize = lambda value: (value - lo) / max(hi - lo, 1e-6)
        fixed = torch.from_numpy(normalize(fixed_np))[None, None].cuda().float()
        fixed_mask = load_mask(opt.mask_root, opt.patient, 0, slice_id, "heart", fixed_np.shape)
        fixed_boundary = surface(fixed_mask)
        for phase in range(1, 10):
            moving_np = load_image(opt.data_root, opt.patient, phase, slice_id)
            moving = torch.from_numpy(normalize(moving_np))[None, None].cuda().float()
            moving_mask = load_mask(opt.mask_root, opt.patient, phase, slice_id, "heart", moving_np.shape)
            seed_f = stable_seed("validation_noise", opt.seed, opt.patient, slice_id, phase, 0)
            seed_r = stable_seed("validation_noise", opt.seed, opt.patient, slice_id, 0, phase)
            fields = correspondence_fields(stack, moving, fixed, seed_f, opt.candidate_chunk)
            reverse = correspondence_fields(stack, fixed, moving, seed_r, opt.candidate_chunk)
            v2_field_tensor = registration_field(v2, moving, fixed, fields)
            anchor2_field_tensor = registration_field(anchor2, moving, fixed, fields)
            v2_field = v2_field_tensor[0].cpu().numpy()
            anchor2_field = anchor2_field_tensor[0].cpu().numpy()
            v2_error, _ = boundary_error(moving_mask, v2_field)
            _, _, endpoint_valid = endpoint_coordinates(fields["expected"])
            support = fields["valid_count"] > 0
            query = fixed_boundary & support
            c0, cp = np.argwhere(fixed_mask).mean(0), np.argwhere(moving_mask).mean(0)
            centroid = float(np.linalg.norm(c0 - cp))
            maps = {
                "posterior_entropy": fields["entropy"],
                "margin_uncertainty": 1.0 - fields["margin"],
                "peak_uncertainty": 1.0 - fields["peak"],
                "expected_map_disagreement_px": np.linalg.norm(
                    fields["expected"] - fields["map"], axis=0
                ),
                "cross_scale_disagreement_px": np.linalg.norm(
                    fields["expected"] - fields["coarse_expected"], axis=0
                ),
                "cycle_error_px": cycle_error(fields["expected"], reverse["expected"]),
                "local_inconsistency_r5_px": local_inconsistency(fields["expected"], 5),
                "local_inconsistency_r9_px": local_inconsistency(fields["expected"], 9),
                "ldm_match_uncertainty": descriptor_match_uncertainty(fields),
                "pet_local_ncc_uncertainty": pet_local_ncc_uncertainty(
                    normalize(fixed_np), normalize(moving_np), fields["expected"]
                ),
                "endpoint_oob": (~endpoint_valid).astype(np.float32),
                "invalid_candidate_count": 9.0 - fields["valid_count"],
            }
            rank_domain = support
            maps.update(mask_free_rank_combinations(maps, rank_domain))
            normalizer = torch.tensor(
                [max(fixed_np.shape[0] - 1, 1) / 2.0,
                 max(fixed_np.shape[1] - 1, 1) / 2.0],
                device=v2_field_tensor.device,
            ).view(1, 2, 1, 1)
            v2_warped = warp_binary_mask(
                moving_mask, v2_field_tensor / normalizer, transform
            )
            anchor2_warped = warp_binary_mask(
                moving_mask, anchor2_field_tensor / normalizer, transform
            )
            v2_dice = anatomy_metrics(v2_warped, fixed_mask)["dice"]
            anchor2_dice = anatomy_metrics(anchor2_warped, fixed_mask)["dice"]
            descriptor_errors = {
                mode: boundary_error(moving_mask, fields[mode])[0]
                for mode in ("expected", "map")
            }
            pair_point_rows = []
            yy, xx = np.nonzero(query)
            for y, x in zip(yy, xx):
                row = {
                    "patient": opt.patient, "slice_id": slice_id, "phase": phase,
                    "y": int(y), "x": int(x),
                    "v2_boundary_error_px": float(v2_error[y, x]),
                    "large_motion": int(centroid >= LARGE_MOTION_THRESHOLD_PX),
                    "baseline_centroid_px": centroid,
                }
                for mode in ("expected", "map"):
                    descriptor_error = float(descriptor_errors[mode][y, x])
                    delta = descriptor_error - float(v2_error[y, x])
                    quality = (
                        "good" if descriptor_error < GOOD_PX else
                        "bad" if descriptor_error > BAD_PX else "mid"
                    )
                    utility = (
                        "correct" if delta >= UTILITY_MARGIN_PX else
                        "preserve" if delta <= -UTILITY_MARGIN_PX else "ambiguous"
                    )
                    row.update({
                        f"{mode}_descriptor_error_px": descriptor_error,
                        f"{mode}_utility_delta_px": delta,
                        f"{mode}_quality": quality,
                        f"{mode}_utility_class": utility,
                        f"{mode}_utility_classified": int(utility != "ambiguous"),
                        f"{mode}_correct": int(utility == "correct"),
                        f"{mode}_badness_classified": int(quality in ("good", "bad")),
                        f"{mode}_bad": int(quality == "bad"),
                    })
                row.update({
                    key: float(maps[key][y, x])
                    for key in tuple(BASE_FEATURES) + tuple(FIXED_COMBINATIONS)
                })
                rows.append(row)
                pair_point_rows.append(row)
            utility_rows = [r for r in pair_point_rows if r["expected_utility_classified"]]
            pair_rows.append({
                "patient": opt.patient, "slice_id": slice_id, "phase": phase,
                "large_motion": int(centroid >= LARGE_MOTION_THRESHOLD_PX),
                "baseline_centroid_px": centroid,
                "expected_preserve_fraction": float(np.mean([
                    r["expected_utility_class"] == "preserve" for r in utility_rows
                ])) if utility_rows else float("nan"),
                "expected_correct_fraction": float(np.mean([
                    r["expected_utility_class"] == "correct" for r in utility_rows
                ])) if utility_rows else float("nan"),
                "v2_heart_dice": float(v2_dice),
                "anchor2_heart_dice": float(anchor2_dice),
                "anchor2_minus_v2_heart_dice": float(anchor2_dice - v2_dice),
            })
            print(f"[Preserve/Correct] slice={slice_id} phase={phase} rows={len(rows)}", flush=True)
    if not rows: raise RuntimeError("No boundary points were collected")
    computed = float(np.quantile([r["baseline_centroid_px"] for r in pair_rows], .75))
    if abs(computed - LARGE_MOTION_THRESHOLD_PX) > 1e-6:
        raise RuntimeError(f"large-motion cohort drift: {computed}")

    # Persist expensive GPU inference before any downstream statistical fitting.
    write_csv(save / "utility_per_point.csv", rows)
    write_csv(save / "utility_per_pair.csv", pair_rows)
    (save / "inference_complete.json").write_text(json.dumps({
        "version": VERSION, "status": "complete", "pairs": len(pair_rows),
        "boundary_points": len(rows), "patient": opt.patient,
        "checkpoint_step": opt.checkpoint_step,
    }, indent=2), encoding="utf-8")
    print("[Preserve/Correct] inference cached; starting statistics", flush=True)

    predictors = list(BASE_FEATURES) + list(FIXED_COMBINATIONS)
    results, bootstrap, logistic_reports = {}, {}, {}
    for mode_index, mode in enumerate(("expected", "map")):
        utility_rows = [r for r in rows if r[f"{mode}_utility_classified"]]
        badness_rows = [r for r in rows if r[f"{mode}_badness_classified"]]
        logistic_reports[mode] = {
            "utility": grouped_oof_logistic(
                utility_rows, f"{mode}_correct", f"{mode}_utility_oof_upper_bound"
            ),
            "badness": grouped_oof_logistic(
                badness_rows, f"{mode}_bad", f"{mode}_badness_oof_upper_bound"
            ),
        }
        mode_predictors = predictors + [
            f"{mode}_utility_oof_upper_bound", f"{mode}_badness_oof_upper_bound"
        ]
        results[mode] = {}
        for group_name, large_only in (("overall", False), ("large_motion_q4", True)):
            utility_group = [r for r in utility_rows if not large_only or r["large_motion"]]
            badness_group = [r for r in badness_rows if not large_only or r["large_motion"]]
            results[mode][group_name] = {}
            for index, predictor in enumerate(mode_predictors):
                entry = {}
                is_base = predictor in predictors
                is_utility_oof = predictor == f"{mode}_utility_oof_upper_bound"
                is_badness_oof = predictor == f"{mode}_badness_oof_upper_bound"
                if is_base or is_utility_oof:
                    entry["utility"] = metric(
                        [r[predictor] for r in utility_group],
                        [r[f"{mode}_correct"] for r in utility_group],
                    )
                    bootstrap[f"{mode}:{group_name}:{predictor}:utility"] = macro_slice_bootstrap(
                        utility_group, predictor, f"{mode}_correct", opt.bootstrap_samples,
                        opt.seed + mode_index * 1000 + index,
                    )
                if is_base or is_badness_oof:
                    entry["badness"] = metric(
                        [r[predictor] for r in badness_group],
                        [r[f"{mode}_bad"] for r in badness_group],
                    )
                results[mode][group_name][predictor] = entry

    pair_correlations = {}
    for large_only, name in ((False, "overall"), (True, "large_motion_q4")):
        pair_correlations[name] = {
            key: pair_correlation_bootstrap(
                pair_rows, key, "anchor2_minus_v2_heart_dice",
                opt.bootstrap_samples, opt.seed + 7000 + index, large_only,
            ) for index, key in enumerate(
                ("expected_preserve_fraction", "expected_correct_fraction")
            )
        }
    main_predictor_table = []
    for predictor in predictors:
        overall = results["expected"]["overall"][predictor]
        large = results["expected"]["large_motion_q4"][predictor]
        main_predictor_table.append({
            "predictor": predictor,
            "badness_auroc": overall["badness"]["auroc"],
            "utility_auroc": overall["utility"]["auroc"],
            "utility_auprc": overall["utility"]["auprc"],
            "large_motion_utility_auroc": large["utility"]["auroc"],
            "large_motion_utility_auprc": large["utility"]["auprc"],
        })
    main_predictor_table.append({
        "predictor": "supervised_oof_logistic_upper_bound",
        "badness_auroc": results["expected"]["overall"][
            "expected_badness_oof_upper_bound"
        ]["badness"]["auroc"],
        "utility_auroc": results["expected"]["overall"][
            "expected_utility_oof_upper_bound"
        ]["utility"]["auroc"],
        "utility_auprc": results["expected"]["overall"][
            "expected_utility_oof_upper_bound"
        ]["utility"]["auprc"],
        "large_motion_utility_auroc": results["expected"]["large_motion_q4"][
            "expected_utility_oof_upper_bound"
        ]["utility"]["auroc"],
        "large_motion_utility_auprc": results["expected"]["large_motion_q4"][
            "expected_utility_oof_upper_bound"
        ]["utility"]["auprc"],
    })
    previous = json.loads(
        Path(opt.previous_badness_summary).read_text(encoding="utf-8")
    )
    badness_consistency = {}
    for predictor in predictors:
        old = previous["results"]["overall"][predictor]
        new = results["expected"]["overall"][predictor]["badness"]
        auroc_difference = abs(float(old["auroc_bad"]) - float(new["auroc"]))
        auprc_difference = abs(float(old["auprc_bad"]) - float(new["auprc"]))
        badness_consistency[predictor] = {
            "previous_auroc": float(old["auroc_bad"]),
            "current_auroc": float(new["auroc"]),
            "auroc_absolute_difference": auroc_difference,
            "previous_auprc": float(old["auprc_bad"]),
            "current_auprc": float(new["auprc"]),
            "auprc_absolute_difference": auprc_difference,
        }
        if max(auroc_difference, auprc_difference) > 1e-8:
            raise RuntimeError(
                f"previous Good/Bad audit drift for {predictor}: {old} != {new}"
            )
    quality_utility = {
        mode: {
            "overall": utility_contingency(rows, mode, False),
            "large_motion_q4": utility_contingency(rows, mode, True),
        } for mode in ("expected", "map")
    }
    quality_utility_table = []
    for mode, groups in quality_utility.items():
        for group, qualities in groups.items():
            for quality, values in qualities.items():
                quality_utility_table.append({
                    "descriptor_mode": mode, "group": group,
                    "descriptor_quality": quality, **values,
                })
    report = {
        "version": VERSION, "patient": opt.patient, "patient4_read": False,
        "pairs": 171, "boundary_points": len(rows),
        "checkpoint_step": opt.checkpoint_step,
        "utility_margin_px": UTILITY_MARGIN_PX,
        "label": {
            "delta": "descriptor boundary error minus V2 boundary error",
            "correct": "delta >= +1 px", "preserve": "delta <= -1 px",
            "ambiguous": "-1 px < delta < +1 px; excluded from binary AUROC",
        },
        "large_motion_threshold_centroid_px": LARGE_MOTION_THRESHOLD_PX,
        "results": results,
        "primary_expected_predictor_table": main_predictor_table,
        "previous_badness_exact_consistency": badness_consistency,
        "quality_by_utility": quality_utility,
        "pair_level_anchor2_minus_v2_dice_correlations": pair_correlations,
        "macro_logical_slice_bootstrap": bootstrap,
        "supervised_oof_logistic": {
            "role": "diagnostic upper bound only; not a deployable mask-free estimator",
            "grouping": "five folds by logical slice; no pixel from a held-out slice enters training",
            "fits": logistic_reports,
        },
        "checkpoints": {
            "v2": {"path": opt.v2_checkpoint, "sha256": sha256(opt.v2_checkpoint)},
            "anchor2": {"path": opt.anchor2_checkpoint, "sha256": sha256(opt.anchor2_checkpoint)},
        },
        "contracts": {
            "primary_descriptor_target": "Expected offset; Dense Anchor1 target",
            "secondary_descriptor_target": "MAP",
            "predictors_use_heart_or_liver_mask": False,
            "heart_mask_usage": "boundary query, utility label, anatomy metrics only",
            "rank_fusion_domain": "all descriptor-supported pixels; no Heart mask",
            "same_fixed_boundary_points": True,
            "same_descriptor_payload_for_v2_and_predictors": True,
            "fixed_rank_combinations_fit_gt_labels": False,
            "no_registration_training": True,
            "real_liver_mask_required": False,
        },
    }
    write_csv(save / "primary_expected_predictor_table.csv", main_predictor_table)
    write_csv(save / "quality_by_utility_table.csv", quality_utility_table)
    (save / "utility_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
