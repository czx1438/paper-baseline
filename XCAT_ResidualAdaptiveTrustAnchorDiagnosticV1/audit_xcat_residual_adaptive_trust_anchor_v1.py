#!/usr/bin/env python3
"""Diagnostic for residual-adaptive trust in descriptor Anchor supervision."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data as Data
from scipy import ndimage

from TransModels.LDMMorph import LDMMorph
from TransModels.XCATAnchorAblationLWCAV1 import (
    CorrespondenceConditionedDiffeomorphic,
    CorrespondenceConditionedLDMMorph,
)
from train_xcat_anchor_dose_shuffle_v1 import FrozenDescriptorStack
from train_xcat_phase_graph_registration_v1 import body_mask, freeze
from utils.utils import SpatialTransform
from xcat_anatomy_metrics_v1 import anatomy_metrics, warp_binary_mask
from xcat_cc_lwca_common_v1 import (
    candidate_validity,
    resize_feature_offset,
    stable_seed,
)
from xcat_geometry_descriptor_common_v1 import sha256
from xcat_phase_graph_common_v1 import (
    XCATGraphSequenceDataset,
    collate_sequences,
    load_mask,
)
from xcat_registration_runtime_v1 import load_ldm, seed_everything


VERSION = "XCATResidualAdaptiveTrustAnchorDiagnosticV1.0"
PATIENT = 2
PAIRS = 171
LARGE_MOTION_THRESHOLD_PX = 21.540577046975454
GOOD_THRESHOLD_PX = 2.0
BAD_THRESHOLD_PX = 8.0
LAMBDA_BASE = 0.002781779735997519
LAMBDA_STRONG = 2.0 * LAMBDA_BASE


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--v2_checkpoint_2500", required=True)
    p.add_argument("--anchor1_checkpoint_2500", required=True)
    p.add_argument("--v2_checkpoint_5000", required=True)
    p.add_argument("--anchor1_checkpoint_5000", required=True)
    p.add_argument("--strong_checkpoint_2500", required=True)
    p.add_argument("--strong_checkpoint_5000", required=True)
    p.add_argument("--data_root", default="./xcat_data")
    p.add_argument("--mask_root", default="./ldm/data/coronal_slice_npz")
    p.add_argument("--ldm_config", required=True)
    p.add_argument("--ldm_ckpt", required=True)
    p.add_argument("--parent_descriptor_ckpt", required=True)
    p.add_argument("--descriptor_kill_ckpt", required=True)
    p.add_argument("--descriptor_audit_summary", required=True)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--seed", type=int, default=20260808)
    p.add_argument("--bootstrap_samples", type=int, default=500)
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


def model_from_checkpoint(path, expected_step, expected_method):
    payload = torch.load(path, map_location="cpu")
    method = str(payload.get("method"))
    if method != expected_method:
        raise RuntimeError(f"Unexpected method in {path}: {method} != {expected_method}")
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


def model_state_hash(path):
    payload = torch.load(path, map_location="cpu")
    state = payload["model_state_dict"]
    digest = hashlib.sha256()
    for name in sorted(state):
        digest.update(name.encode("utf-8"))
        digest.update(state[name].detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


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
    elif threshold_kind == "mid":
        result["to_good_fraction"] = float(np.mean(m < GOOD_THRESHOLD_PX))
        result["to_bad_fraction"] = float(np.mean(m > BAD_THRESHOLD_PX))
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
    for kind in ("good", "mid", "bad"):
        point_key = f"{mode}_{kind}_points"
        total = sum(int(row[point_key]) for row in selected)
        output[f"{mode}_{kind}_points"] = total
        for metric in (
            "descriptor_error_px", "model_error_px", "model_minus_descriptor_px",
            "improved_fraction", "preserved_or_rescued_fraction",
            "worsened_beyond_bad_fraction", "rescued_to_good_fraction",
            "to_good_fraction", "to_bad_fraction",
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


def cluster_bootstrap_contrast(rows, mode, left, right, kind, metric,
                               samples, seed, large_only):
    """Paired right-minus-left contrast clustered by logical slice."""
    selected = [
        row for row in rows
        if (not large_only or row["large_motion"])
        and int(row[f"{mode}_{kind}_points"]) > 0
    ]
    slices = sorted({int(row["slice_id"]) for row in selected})
    grouped = {s: [row for row in selected if int(row["slice_id"]) == s] for s in slices}
    point_key = f"{mode}_{kind}_points"
    left_key = f"{mode}_{left}_{kind}_{metric}"
    right_key = f"{mode}_{right}_{kind}_{metric}"

    def estimate(sample):
        weights = np.asarray([r[point_key] for r in sample], np.float64)
        left_values = np.asarray([r[left_key] for r in sample], np.float64)
        right_values = np.asarray([r[right_key] for r in sample], np.float64)
        return float(np.average(right_values - left_values, weights=weights))

    observed = estimate(selected)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(samples):
        picked = rng.choice(slices, size=len(slices), replace=True)
        sample = [row for s in picked for row in grouped[int(s)]]
        draws.append(estimate(sample))
    return {
        "estimand": f"{right} minus {left}",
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


def tie_safe_roc_auc(labels, scores):
    labels = np.asarray(labels, bool)
    scores = np.asarray(scores, np.float64)
    finite = np.isfinite(scores)
    labels, scores = labels[finite], scores[finite]
    positives, negatives = int(labels.sum()), int((~labels).sum())
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.size, np.float64)
    start = 0
    while start < scores.size:
        stop = start + 1
        while stop < scores.size and sorted_scores[stop] == sorted_scores[start]:
            stop += 1
        ranks[order[start:stop]] = .5 * ((start + 1) + stop)
        start = stop
    positive_rank_sum = float(ranks[labels].sum())
    return (
        positive_rank_sum - positives * (positives + 1) / 2.0
    ) / (positives * negatives)


def distribution(values):
    values = np.asarray(values, np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"points": 0, "q25": float("nan"), "median": float("nan"),
                "q75": float("nan"), "mean": float("nan")}
    return {
        "points": int(values.size),
        "q25": float(np.quantile(values, .25)),
        "median": float(np.quantile(values, .50)),
        "q75": float(np.quantile(values, .75)),
        "mean": float(values.mean()),
    }


def endpoint_valid(field):
    field = field[0].detach().cpu().numpy()
    height, width = field.shape[-2:]
    yy, xx = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    return (
        (yy + field[0] >= 0) & (yy + field[0] <= height - 1)
        & (xx + field[1] >= 0) & (xx + field[1] <= width - 1)
    )


def macro_slice_auc(point_blocks, score_key, subset, bootstrap_samples, seed):
    slice_values = []
    for slice_id in sorted({int(block["slice_id"]) for block in point_blocks}):
        blocks = [
            block for block in point_blocks
            if int(block["slice_id"]) == slice_id
            and (subset == "overall" or block["large_motion"])
        ]
        if not blocks:
            continue
        labels = np.concatenate([block["good"] for block in blocks])
        scores = np.concatenate([block[score_key] for block in blocks])
        auc = tie_safe_roc_auc(labels, scores)
        if np.isfinite(auc):
            slice_values.append(auc)
    values = np.asarray(slice_values, np.float64)
    if values.size == 0:
        return {"estimate": float("nan"), "ci95_low": float("nan"),
                "ci95_high": float("nan"), "logical_slices": 0}
    rng = np.random.default_rng(seed)
    draws = np.asarray([
        rng.choice(values, size=values.size, replace=True).mean()
        for _ in range(bootstrap_samples)
    ])
    return {
        "estimand": "macro logical-slice mean AUROC",
        "estimate": float(values.mean()),
        "ci95_low": float(np.quantile(draws, .025)),
        "ci95_high": float(np.quantile(draws, .975)),
        "logical_slices": int(values.size),
    }


@torch.no_grad()
def diagnostic_main():
    opt = options(); seed_everything(opt.seed)
    save = Path(opt.save_dir); save.mkdir(parents=True, exist_ok=True)
    ldm = load_ldm(opt.ldm_config, opt.ldm_ckpt); freeze(ldm)
    stack = FrozenDescriptorStack(
        ldm, opt.parent_descriptor_ckpt, opt.descriptor_kill_ckpt,
        opt.descriptor_audit_summary, "continued_control", torch.device("cuda"),
    )
    transform = SpatialTransform().cuda().eval(); freeze(transform)

    specs = {
        "v2_2500": (opt.v2_checkpoint_2500, 2500),
        "anchor1_2500": (opt.anchor1_checkpoint_2500, 2500),
        "v2_5000": (opt.v2_checkpoint_5000, 5000),
        "anchor1_5000": (opt.anchor1_checkpoint_5000, 5000),
        "strong_2500": (opt.strong_checkpoint_2500, 2500),
        "strong_5000": (opt.strong_checkpoint_5000, 5000),
    }
    models, payloads = {}, {}
    for name, (path, step) in specs.items():
        models[name], payloads[name] = model_from_checkpoint(
            path, step, "v2_swin_context_r1"
        )

    locked_fields = (
        "seed", "data_seed", "graph_mode", "bs", "lr", "t_enc",
        "candidate_chunk", "fg_thr", "beta", "smth_labda", "inverse_w",
        "closure_epsilon_px", "integration_steps", "velocity_limit",
        "grad_clip", "loss_type", "max_steps", "validation_interval",
        "descriptor_method",
    )
    reference = payloads["v2_2500"]
    for field in locked_fields:
        expected = reference.get("options", {}).get(field, reference.get(field))
        for name, payload in payloads.items():
            actual = payload.get("options", {}).get(field, payload.get(field))
            if actual != expected:
                raise RuntimeError(
                    f"protocol mismatch for {field}: v2_2500={expected}, {name}={actual}"
                )
    initial_hashes = {
        name: payload.get("initial_checkpoint_sha256")
        for name, payload in payloads.items()
    }
    if not all(initial_hashes.values()) or len(set(initial_hashes.values())) != 1:
        raise RuntimeError(f"shared-step0 mismatch: {initial_hashes}")
    for field in ("ldm_sha256", "parent_descriptor_sha256", "descriptor_kill_sha256"):
        values = {name: payload.get(field) for name, payload in payloads.items()}
        if len({value for value in values.values() if value}) != 1:
            raise RuntimeError(f"{field} mismatch: {values}")
    for name in ("strong_2500", "strong_5000"):
        saved_options = payloads[name].get("options", {})
        if (saved_options.get("anchor_ablation_mode") != "strong"
                or float(saved_options.get("anchor_weight_multiplier", -1)) != 2.0):
            raise RuntimeError(
                f"{name} is not the registered 2x Strong checkpoint: "
                f"mode={saved_options.get('anchor_ablation_mode')!r}, "
                f"multiplier={saved_options.get('anchor_weight_multiplier')!r}"
            )

    loader = Data.DataLoader(
        XCATGraphSequenceDataset(opt.data_root, "val", flip=False),
        batch_size=1, shuffle=False, num_workers=opt.num_workers,
        collate_fn=collate_sequences,
    )
    point_blocks = {name: [] for name in models}
    pair_rows = []
    pair_index = 0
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
            foreground = body_mask(fixed, .05)[0, 0].bool().cpu().numpy()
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
                descriptor = resize_feature_offset(
                    correspondence["expected_offset"], shape
                )
                descriptor_error, _ = boundary_error_map(moving_mask, descriptor)
                candidate_valid = correspondence.get("candidate_valid")
                if candidate_valid is None:
                    candidate_valid = candidate_validity(
                        correspondence["center"], correspondence["lattice"]
                    )
                candidate_support = F.interpolate(
                    candidate_valid.any(1, keepdim=True).float(),
                    size=shape, mode="nearest",
                )[0, 0].bool().cpu().numpy()
                anchor_domain = (
                    foreground & candidate_support & endpoint_valid(descriptor)
                )
                boundary_query = fixed_boundary & anchor_domain
                if not boundary_query.any() or not anchor_domain.any():
                    raise RuntimeError(
                        f"empty audit domain at slice={slice_id}, phase={phase}"
                    )
                baseline = anatomy_metrics(moving_mask, fixed_mask)
                large_motion = baseline["centroid_px"] >= LARGE_MOTION_THRESHOLD_PX
                row = {
                    "patient": patient, "slice_id": slice_id, "phase": phase,
                    "large_motion": large_motion,
                    "baseline_centroid_px": baseline["centroid_px"],
                    "anchor_domain_points": int(anchor_domain.sum()),
                    "boundary_query_points": int(boundary_query.sum()),
                    "boundary_anchor_coverage": float(
                        boundary_query.sum() / max(int(fixed_boundary.sum()), 1)
                    ),
                }
                for name, model in models.items():
                    prediction = displacement_to_pixels(model_forward(
                        model, moving, fixed, scores, raw_semantics, correspondence
                    ))
                    residual = torch.sqrt(
                        ((prediction - descriptor) ** 2).sum(1) + 1e-8
                    )[0].detach().cpu().numpy()
                    tau = float(np.median(residual[anchor_domain]))
                    trust = np.exp(-np.square(residual / (tau + 1e-6)))
                    implied_weight = LAMBDA_BASE + (
                        LAMBDA_STRONG - LAMBDA_BASE
                    ) * trust
                    query_residual = residual[boundary_query]
                    query_trust = trust[boundary_query]
                    query_error = descriptor_error[boundary_query]
                    good = query_error < GOOD_THRESHOLD_PX
                    mid = (query_error >= GOOD_THRESHOLD_PX) & (
                        query_error <= BAD_THRESHOLD_PX
                    )
                    bad = query_error > BAD_THRESHOLD_PX
                    point_blocks[name].append({
                        "slice_id": slice_id,
                        "phase": phase,
                        "large_motion": large_motion,
                        "residual": query_residual.astype(np.float32),
                        "neg_residual": (-query_residual).astype(np.float32),
                        "trust": query_trust.astype(np.float32),
                        "good": good,
                        "mid": mid,
                        "bad": bad,
                    })
                    row[f"{name}_tau_px"] = tau
                    row[f"{name}_raw_good_auc"] = tie_safe_roc_auc(
                        good, -query_residual
                    )
                    row[f"{name}_trust_good_auc"] = tie_safe_roc_auc(
                        good, query_trust
                    )
                    for group_name, group_mask in (
                        ("good", good), ("mid", mid), ("bad", bad)
                    ):
                        stats = distribution(query_residual[group_mask])
                        for key, value in stats.items():
                            row[f"{name}_{group_name}_r_{key}"] = value
                        row[f"{name}_{group_name}_trust_mean"] = finite_mean(
                            query_trust[group_mask]
                        )
                        row[f"{name}_{group_name}_weight_mean"] = finite_mean(
                            implied_weight[boundary_query][group_mask]
                        )
                    normalized = prediction / torch.tensor(
                        [max(shape[0] - 1, 1) / 2.0,
                         max(shape[1] - 1, 1) / 2.0],
                        device=prediction.device,
                    ).view(1, 2, 1, 1)
                    warped = warp_binary_mask(moving_mask, normalized, transform)
                    row[f"{name}_heart_dice"] = anatomy_metrics(
                        warped, fixed_mask
                    )["dice"]
                pair_rows.append(row)
                pair_index += 1
                print(
                    f"[Residual trust] {pair_index}/{PAIRS} "
                    f"slice={slice_id} phase={phase}", flush=True
                )

    if len(pair_rows) != PAIRS:
        raise RuntimeError(f"Expected {PAIRS} pairs, got {len(pair_rows)}")
    computed_threshold = float(np.quantile(
        [row["baseline_centroid_px"] for row in pair_rows], .75
    ))
    if abs(computed_threshold - LARGE_MOTION_THRESHOLD_PX) > 1e-6:
        raise RuntimeError(
            f"large-motion threshold drift: {computed_threshold} "
            f"!= {LARGE_MOTION_THRESHOLD_PX}"
        )

    summaries = {}
    for name, blocks in point_blocks.items():
        summaries[name] = {}
        for subset in ("overall", "large_motion_q4"):
            selected = [
                block for block in blocks
                if subset == "overall" or block["large_motion"]
            ]
            residual = np.concatenate([block["residual"] for block in selected])
            trust = np.concatenate([block["trust"] for block in selected])
            good = np.concatenate([block["good"] for block in selected])
            mid = np.concatenate([block["mid"] for block in selected])
            bad = np.concatenate([block["bad"] for block in selected])
            group_summary = {}
            for group_name, mask in (("good", good), ("mid", mid), ("bad", bad)):
                group_summary[group_name] = {
                    "residual_px": distribution(residual[mask]),
                    "trust_factor": distribution(trust[mask]),
                    "implied_lambda": distribution(
                        LAMBDA_BASE + (LAMBDA_STRONG - LAMBDA_BASE) * trust[mask]
                    ),
                }
            good_vs_non_good_raw_auc = tie_safe_roc_auc(good, -residual)
            good_vs_non_good_trust_auc = tie_safe_roc_auc(good, trust)
            good_bad = good | bad
            summaries[name][subset] = {
                "points": int(residual.size),
                "groups": group_summary,
                "pooled_auroc_neg_r_good_vs_non_good": good_vs_non_good_raw_auc,
                "pooled_auroc_trust_good_vs_non_good": good_vs_non_good_trust_auc,
                "pooled_auroc_neg_r_good_vs_bad": tie_safe_roc_auc(
                    good[good_bad], -residual[good_bad]
                ),
                "macro_slice_auroc_neg_r_good_vs_non_good": macro_slice_auc(
                    blocks, "neg_residual", subset, opt.bootstrap_samples,
                    opt.seed + len(summaries) * 100 + (subset != "overall"),
                ),
                "macro_slice_auroc_trust_good_vs_non_good": macro_slice_auc(
                    blocks, "trust", subset, opt.bootstrap_samples,
                    opt.seed + 5000 + len(summaries) * 100 + (subset != "overall"),
                ),
                "mean_heart_dice": finite_mean([
                    row[f"{name}_heart_dice"] for row in pair_rows
                    if subset == "overall" or row["large_motion"]
                ]),
            }

    report = {
        "version": VERSION,
        "patient": PATIENT,
        "patient4_read": False,
        "pairs": len(pair_rows),
        "descriptor_target": "Expected Scale2->Scale1->Scale0 offset",
        "residual_definition": "native-pixel L2 norm(predicted DVF - descriptor offset)",
        "group_thresholds_px": {
            "good_lt": GOOD_THRESHOLD_PX,
            "mid_ge": GOOD_THRESHOLD_PX,
            "mid_le": BAD_THRESHOLD_PX,
            "bad_gt": BAD_THRESHOLD_PX,
        },
        "tau_definition": "per-direction median residual over exact Anchor valid domain",
        "lambda_base": LAMBDA_BASE,
        "lambda_strong": LAMBDA_STRONG,
        "primary_question": "Can smaller residual distinguish GT-defined Good from non-Good?",
        "checkpoints": {
            name: {"path": path, "step": step, "sha256": sha256(path)}
            for name, (path, step) in specs.items()
        },
        "shared_step0_sha256": initial_hashes,
        "locked_protocol_fields": {
            field: reference.get("options", {}).get(field, reference.get(field))
            for field in locked_fields
        },
        "summaries": summaries,
        "contracts": {
            "training_performed": False,
            "gradient_computed": False,
            "heart_mask_role": "judge-only Good/Mid/Bad definition and anatomy metric",
            "tau_uses_heart_mask": False,
            "trust_signal_mask_free": True,
            "auroc_direction": "-r and trust_factor; larger score predicts Good",
        },
    }
    write_csv(save / "residual_trust_per_pair.csv", pair_rows)
    (save / "residual_trust_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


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
    checkpoint_paths = {
        "original": opt.original_checkpoint,
        "v2": opt.v2_checkpoint,
        "anchor1": opt.anchor1_checkpoint,
        "strong": opt.strong_checkpoint,
        "shuffle": opt.shuffle_checkpoint,
    }
    models["v2"], payloads["v2"] = model_from_checkpoint(
        opt.v2_checkpoint, opt.step, "v2_swin_context_r1"
    )
    models["original"], payloads["original"] = model_from_checkpoint(
        opt.original_checkpoint, opt.step, "original_lgca"
    )
    models["anchor1"], payloads["anchor1"] = model_from_checkpoint(
        opt.anchor1_checkpoint, opt.step, "v2_swin_context_r1"
    )
    models["strong"], payloads["strong"] = model_from_checkpoint(
        opt.strong_checkpoint, opt.step, "v2_swin_context_r1"
    )
    models["shuffle"], payloads["shuffle"] = model_from_checkpoint(
        opt.shuffle_checkpoint, opt.step, "v2_swin_context_r1"
    )
    output_models = list(REQUIRED_MODELS)
    locked_protocol_fields = (
        "seed", "data_seed", "graph_mode", "bs", "lr", "t_enc",
        "candidate_chunk", "fg_thr", "beta", "smth_labda", "inverse_w",
        "closure_epsilon_px", "integration_steps", "velocity_limit",
        "grad_clip", "loss_type", "max_steps",
        "validation_interval", "early_stop_patience", "early_stop_min_delta",
        "descriptor_method",
    )
    for field in locked_protocol_fields:
        reference = payloads["v2"].get("options", {}).get(
            field, payloads["v2"].get(field)
        )
        for name in payloads:
            if name == "v2":
                continue
            actual = payloads[name].get("options", {}).get(
                field, payloads[name].get(field)
            )
            if reference != actual:
                raise RuntimeError(
                    f"V2/{name} protocol mismatch for {field}: {reference} vs {actual}"
                )
    original_step0_state_hash = model_state_hash(opt.original_initial)
    candidate_step0_state_hash = model_state_hash(opt.candidate_initial)
    if original_step0_state_hash != candidate_step0_state_hash:
        raise RuntimeError(
            "Original and candidate step0 model tensors are not bit-exact: "
            f"{original_step0_state_hash} != {candidate_step0_state_hash}"
        )
    initial_hashes = {
        name: payload.get("initial_checkpoint_sha256")
        for name, payload in payloads.items()
    }
    if not all(initial_hashes.values()):
        raise RuntimeError(f"missing shared-step0 provenance: {initial_hashes}")
    unified_hashes = {
        name: value for name, value in initial_hashes.items() if name != "original"
    }
    if len(set(unified_hashes.values())) != 1:
        raise RuntimeError(f"synchronized unified shared-step0 mismatch: {unified_hashes}")
    expected_ablation = {
        "strong": ("strong", 2.0),
        "shuffle": ("shuffle", 1.0),
    }
    for name, (expected_mode, expected_multiplier) in expected_ablation.items():
        saved_options = payloads[name].get("options", {})
        actual_mode = saved_options.get("anchor_ablation_mode")
        actual_multiplier = float(saved_options.get("anchor_weight_multiplier", -1))
        if actual_mode != expected_mode or actual_multiplier != expected_multiplier:
            raise RuntimeError(
                f"wrong {name} checkpoint contract: mode={actual_mode!r}, "
                f"multiplier={actual_multiplier}; expected "
                f"{expected_mode!r}, {expected_multiplier}"
            )
    for field in ("ldm_sha256", "parent_descriptor_sha256", "descriptor_kill_sha256"):
        values = {name: payload.get(field) for name, payload in payloads.items()}
        present = [value for value in values.values() if value]
        if present and len(set(present)) != 1:
            raise RuntimeError(f"synchronized-model {field} mismatch: {values}")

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
                    "original": displacement_to_pixels(model_forward(
                        models["original"], moving, fixed, scores, raw_semantics,
                        correspondence
                    )),
                    "v2": displacement_to_pixels(model_forward(
                        models["v2"], moving, fixed, scores, raw_semantics,
                        correspondence
                    )),
                    "anchor1": displacement_to_pixels(model_forward(
                        models["anchor1"], moving, fixed, scores, raw_semantics,
                        correspondence
                    )),
                    "strong": displacement_to_pixels(model_forward(
                        models["strong"], moving, fixed, scores, raw_semantics,
                        correspondence
                    )),
                    "shuffle": displacement_to_pixels(model_forward(
                        models["shuffle"], moving, fixed, scores, raw_semantics,
                        correspondence
                    )),
                }
                fixed_boundary = surface(fixed_mask)
                candidate_valid = correspondence.get("candidate_valid")
                if candidate_valid is None:
                    candidate_valid = candidate_validity(
                        correspondence["center"], correspondence["lattice"]
                    )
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
                    mid = boundary_support & (descriptor_error >= GOOD_THRESHOLD_PX) & (
                        descriptor_error <= BAD_THRESHOLD_PX
                    )
                    bad = boundary_support & (descriptor_error > BAD_THRESHOLD_PX)
                    row[f"{mode}_good_points"] = int(good.sum())
                    row[f"{mode}_mid_points"] = int(mid.sum())
                    row[f"{mode}_bad_points"] = int(bad.sum())
                    for name in output_models:
                        flatten_group(
                            f"{mode}_{name}_good",
                            group_metrics(descriptor_error, model_errors[name], good, "good"),
                            row,
                        )
                        flatten_group(
                            f"{mode}_{name}_mid",
                            group_metrics(descriptor_error, model_errors[name], mid, "mid"),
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
        for model in output_models:
            summaries[mode][model] = {
                "overall": aggregate(rows, lambda _: True, mode, model),
                "large_motion_q4": aggregate(rows, lambda r: r["large_motion"], mode, model),
            }
    inference = {}
    counter = 0
    for mode in MODES:
        for model in output_models:
            for kind in ("good", "mid", "bad"):
                common_metrics = (
                    ("model_minus_descriptor_px", "retention_delta"),
                    ("improved_fraction", "improved_fraction"),
                )
                if kind == "good":
                    metrics = common_metrics + (
                        ("preserved_or_rescued_fraction", "preserved_fraction"),
                        ("worsened_beyond_bad_fraction", "worsened_beyond_bad_fraction"),
                    )
                elif kind == "bad":
                    metrics = common_metrics + (
                        ("preserved_or_rescued_fraction", "rescued_lt8_fraction"),
                        ("rescued_to_good_fraction", "rescued_to_good_fraction"),
                    )
                else:
                    metrics = common_metrics + (
                        ("to_good_fraction", "to_good_fraction"),
                        ("to_bad_fraction", "to_bad_fraction"),
                    )
                for metric, label in metrics:
                    for large in (False, True):
                        key = f"{mode}_{model}_{kind}_{label}_{'large' if large else 'overall'}"
                        inference[key] = cluster_bootstrap(
                            rows, mode, model, kind, metric, opt.bootstrap_samples,
                            opt.seed + counter, large,
                        )
                        counter += 1
    core_table = []
    for model in output_models:
        row = {"model": model}
        for group_name in ("overall", "large_motion_q4"):
            values = summaries["expected"][model][group_name]
            prefix = "" if group_name == "overall" else "large_motion_"
            row[prefix + "good_preserved_fraction"] = values[
                f"expected_{model}_good_preserved_or_rescued_fraction"
            ]
            row[prefix + "good_model_minus_descriptor_px"] = values[
                f"expected_{model}_good_model_minus_descriptor_px"
            ]
            row[prefix + "mid_improved_fraction"] = values[
                f"expected_{model}_mid_improved_fraction"
            ]
            row[prefix + "mid_to_good_fraction"] = values[
                f"expected_{model}_mid_to_good_fraction"
            ]
            row[prefix + "mid_to_bad_fraction"] = values[
                f"expected_{model}_mid_to_bad_fraction"
            ]
            row[prefix + "bad_improved_fraction"] = values[
                f"expected_{model}_bad_improved_fraction"
            ]
            row[prefix + "bad_rescued_lt8_fraction"] = values[
                f"expected_{model}_bad_preserved_or_rescued_fraction"
            ]
            row[prefix + "bad_rescued_lt2_fraction"] = values[
                f"expected_{model}_bad_rescued_to_good_fraction"
            ]
            row[prefix + "heart_dice"] = values[f"expected_{model}_heart_dice"]
        core_table.append(row)

    paired_mechanism_bootstrap = {}
    contrast_specs = (
        ("anchor1_minus_v2", "v2", "anchor1"),
        ("strong_minus_anchor1", "anchor1", "strong"),
        ("shuffle_minus_anchor1", "anchor1", "shuffle"),
        ("shuffle_minus_original", "original", "shuffle"),
    )
    mechanism_metrics = (
        ("good", "preserved_or_rescued_fraction"),
        ("mid", "improved_fraction"),
        ("mid", "to_good_fraction"),
        ("bad", "improved_fraction"),
        ("bad", "preserved_or_rescued_fraction"),
        ("bad", "rescued_to_good_fraction"),
    )
    contrast_counter = 0
    for label, left, right in contrast_specs:
        paired_mechanism_bootstrap[label] = {}
        for kind, metric in mechanism_metrics:
            for large_only in (False, True):
                group = "large_motion_q4" if large_only else "overall"
                key = f"{group}_{kind}_{metric}"
                paired_mechanism_bootstrap[label][key] = cluster_bootstrap_contrast(
                    rows, "expected", left, right, kind, metric,
                    opt.bootstrap_samples, opt.seed + 10000 + contrast_counter,
                    large_only,
                )
                contrast_counter += 1

    table_by_model = {row["model"]: row for row in core_table}
    mechanism_contrasts = {}
    for label, left, right in (
        ("anchor1_minus_v2", "v2", "anchor1"),
        ("strong_minus_anchor1", "anchor1", "strong"),
        ("shuffle_minus_anchor1", "anchor1", "shuffle"),
        ("shuffle_minus_original", "original", "shuffle"),
    ):
        mechanism_contrasts[label] = {
            key: float(table_by_model[right][key]) - float(table_by_model[left][key])
            for key in table_by_model[left]
            if key != "model"
        }

    report = {
        "version": VERSION,
        "patient": PATIENT,
        "patient4_read": False,
        "pairs": len(rows),
        "checkpoint_step": opt.step,
        "thresholds_px": {
            "good_lt": GOOD_THRESHOLD_PX,
            "mid_ge": GOOD_THRESHOLD_PX,
            "mid_le": BAD_THRESHOLD_PX,
            "bad_gt": BAD_THRESHOLD_PX,
        },
        "large_motion_threshold_centroid_px": LARGE_MOTION_THRESHOLD_PX,
        "primary_descriptor": "expected (the detached Dense Anchor1 target)",
        "secondary_descriptor": "MAP (descriptor-only anatomy upper-bound reference)",
        "checkpoints": {
            name: {"path": path, "sha256": sha256(path)}
            for name, path in checkpoint_paths.items()
        },
        "shared_step0_sha256": initial_hashes,
        "step0_state_dict_bit_exact": True,
        "shared_step0_model_state_sha256": original_step0_state_hash,
        "locked_protocol_fields": {
            field: payloads["v2"].get("options", {}).get(
                field, payloads["v2"].get(field)
            )
            for field in locked_protocol_fields
        },
        "non_optimization_protocol_fields": {
            name: {
                "checkpoint_interval": payload.get("options", {}).get(
                    "checkpoint_interval"
                ),
                "log_interval": payload.get("options", {}).get("log_interval"),
            }
            for name, payload in payloads.items()
        },
        "summaries": summaries,
        "primary_expected_offset_synchronized_table": core_table,
        "mechanism_contrasts": mechanism_contrasts,
        "paired_logical_slice_mechanism_bootstrap": paired_mechanism_bootstrap,
        "logical_slice_cluster_bootstrap": inference,
        "contracts": {
            "heart_mask_role": "judge-only; never enters descriptor or registration inference",
            "group_definition": "descriptor boundary error alone defines fixed good/mid/bad points",
            "same_points_compared": True,
            "same_descriptor_payload_for_all_models": True,
            "fairness_scope": (
                "Original/V2/Anchor1/Strong/Shuffle use bit-exact matched model "
                "initialization tensors, data schedule, base losses, optimizer, "
                "validation, and SVF protocol. Intended differences are architecture "
                "for Original versus V2 and Anchor target/strength for the ablations."
            ),
            "checkpoint_interval_policy": (
                "recorded but allowed to differ because checkpoint serialization "
                "does not alter forward, loss, optimizer, data schedule, or RNG"
            ),
            "oob_policy": "boundary distance at clipped endpoint plus Euclidean outside-image distance",
            "direction": "Fixed phase0 query to Moving phase-p sampling coordinates",
            "units": "native pixels",
        },
    }
    write_csv(save / "retention_per_pair.csv", rows)
    write_csv(save / "anchor_dose_shuffle_good_mid_bad_table.csv", core_table)
    (save / "retention_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    diagnostic_main()
