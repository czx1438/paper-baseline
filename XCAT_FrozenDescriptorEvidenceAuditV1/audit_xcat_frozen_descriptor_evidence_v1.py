#!/usr/bin/env python3
"""Descriptor-only reliability evidence audit on held-out synthetic geometry."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from train_xcat_anchor_dose_shuffle_v1 import FrozenDescriptorStack
from train_xcat_phase_graph_registration_v1 import freeze
from xcat_cc_lwca_common_v1 import resize_feature_offset, stable_seed
from xcat_equivariant_count_descriptor_common_v1 import geometry_case
from xcat_geometry_descriptor_common_v1 import extract_scores, target_at_scale
from xcat_multiscale_descriptor_anatomy_v1 import staged_correspondence
from xcat_registration_runtime_v1 import load_ldm, seed_everything


VERSION = "XCATFrozenDescriptorEvidenceAuditV1.0"
GOOD_PX = 2.0
BAD_PX = 8.0
SPLIT_SIZE = 171
SPLIT_RANGES = {
    "reliability_train_reserved": (171, 342),
    "reliability_val_reserved": (342, 513),
    "reliability_test": (513, 684),
}


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--mask_root", required=True)
    p.add_argument("--trajectory_audit", required=True)
    p.add_argument("--ldm_config", required=True)
    p.add_argument("--ldm_ckpt", required=True)
    p.add_argument("--parent_descriptor_ckpt", required=True)
    p.add_argument("--descriptor_kill_ckpt", required=True)
    p.add_argument("--descriptor_audit_summary", required=True)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--seed", type=int, default=20260808)
    p.add_argument("--candidate_chunk", type=int, default=16)
    p.add_argument("--bootstrap_samples", type=int, default=500)
    p.add_argument("--test_geometries", type=int, default=SPLIT_SIZE)
    return p.parse_args()


def write_csv(path, rows):
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader(); writer.writerows(rows)


def vector_to_native_on_grid(field, native_shape, target_grid):
    value = resize_feature_offset(field, target_grid).clone()
    value[:, 0] *= max(native_shape[0] - 1, 1) / max(target_grid[0] - 1, 1)
    value[:, 1] *= max(native_shape[1] - 1, 1) / max(target_grid[1] - 1, 1)
    return value


def scalar_to_grid(value, size, mode="bilinear"):
    kwargs = {"align_corners": True} if mode == "bilinear" else {}
    return F.interpolate(
        value[:, None].float(), size=size, mode=mode, **kwargs
    )[:, 0]


def map_residual(stage):
    index = stage["probability"].argmax(1)
    return stage["lattice"][index.reshape(-1)].reshape(
        index.shape[0], index.shape[1], index.shape[2], 2
    ).permute(0, 3, 1, 2)


def descriptor_fields(stack, moving, fixed, seed, candidate_chunk):
    scores = extract_scores(
        stack.ldm, moving, fixed, stack.timesteps, seed
    )
    stages = staged_correspondence(stack.descriptor(scores), candidate_chunk)
    return stages


def perturb_pair(fixed, moving, kind, seed):
    fixed_np = fixed[0, 0].detach().cpu().numpy().astype(np.float32)
    moving_np = moving[0, 0].detach().cpu().numpy().astype(np.float32)

    def apply(image, local_seed):
        rng = np.random.default_rng(int(local_seed))
        x = np.clip(image, 0.0, 1.0)
        if kind == "count":
            counts = 80.0
            return (rng.poisson(x * counts) / counts).astype(np.float32)
        if kind == "gaussian":
            return np.clip(x + rng.normal(0, .012, x.shape), 0, 1).astype(np.float32)
        if kind == "blur":
            return gaussian_filter(x, .75).astype(np.float32)
        if kind == "intensity":
            gamma = float(rng.uniform(.92, 1.08))
            scale = float(rng.uniform(.94, 1.06))
            return np.clip(scale * np.power(x, gamma), 0, 1).astype(np.float32)
        raise ValueError(kind)

    device = fixed.device
    fixed_aug = torch.from_numpy(apply(fixed_np, seed + 1))[None, None].to(device)
    moving_aug = torch.from_numpy(apply(moving_np, seed + 2))[None, None].to(device)
    return fixed_aug.float(), moving_aug.float()


def empirical_foreground(image, size):
    value = image[0, 0].detach().cpu().numpy()
    threshold = float(np.quantile(value, .05))
    mask = torch.from_numpy((value > threshold).astype(np.float32))[None, None]
    return F.interpolate(mask, size=size, mode="nearest")[0, 0].bool().numpy(), threshold


def average_precision(labels, scores):
    labels = np.asarray(labels, bool)
    scores = np.asarray(scores, np.float64)
    finite = np.isfinite(scores)
    labels, scores = labels[finite], scores[finite]
    positives = int(labels.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    labels, scores = labels[order], scores[order]
    tp = 0; fp = 0; previous_recall = 0.0; ap = 0.0; start = 0
    while start < scores.size:
        stop = start + 1
        while stop < scores.size and scores[stop] == scores[start]:
            stop += 1
        tp += int(labels[start:stop].sum())
        fp += int(stop - start - labels[start:stop].sum())
        recall = tp / positives
        precision = tp / max(tp + fp, 1)
        ap += (recall - previous_recall) * precision
        previous_recall = recall
        start = stop
    return float(ap)


def roc_auc(labels, scores):
    labels = np.asarray(labels, bool)
    scores = np.asarray(scores, np.float64)
    finite = np.isfinite(scores)
    labels, scores = labels[finite], scores[finite]
    positive, negative = int(labels.sum()), int((~labels).sum())
    if positive == 0 or negative == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.size, np.float64)
    start = 0
    while start < scores.size:
        stop = start + 1
        while stop < scores.size and sorted_scores[stop] == sorted_scores[start]:
            stop += 1
        ranks[order[start:stop]] = .5 * (start + 1 + stop)
        start = stop
    return float(
        (ranks[labels].sum() - positive * (positive + 1) / 2.0)
        / (positive * negative)
    )


def exact_quintiles(risk):
    order = np.argsort(np.asarray(risk), kind="mergesort")
    return [part for part in np.array_split(order, 5)]


def signal_metrics(epe, risk):
    epe = np.asarray(epe, np.float64)
    risk = np.asarray(risk, np.float64)
    finite = np.isfinite(epe) & np.isfinite(risk)
    epe, risk = epe[finite], risk[finite]
    good, bad = epe < GOOD_PX, epe > BAD_PX
    quintiles = []
    for index, selected in enumerate(exact_quintiles(risk), 1):
        quintiles.append({
            "quintile": index,
            "interpretation": "Q1 most reliable" if index == 1 else (
                "Q5 least reliable" if index == 5 else "intermediate"
            ),
            "points": int(selected.size),
            "mean_epe_px": float(epe[selected].mean()),
            "median_epe_px": float(np.median(epe[selected])),
            "good_fraction": float(good[selected].mean()),
            "bad_fraction": float(bad[selected].mean()),
            "mean_risk": float(risk[selected].mean()),
        })
    return {
        "points": int(epe.size),
        "good_prevalence": float(good.mean()),
        "bad_prevalence": float(bad.mean()),
        "good_auroc": roc_auc(good, -risk),
        "good_auprc": average_precision(good, -risk),
        "bad_auroc": roc_auc(bad, risk),
        "bad_auprc": average_precision(bad, risk),
        "risk_quintiles": quintiles,
    }


def macro_case_bootstrap(case_arrays, signal, label_kind, samples, seed):
    values = []
    for case in case_arrays:
        label = case["epe_px"] < GOOD_PX if label_kind == "good" else case["epe_px"] > BAD_PX
        score = -case[signal] if label_kind == "good" else case[signal]
        value = roc_auc(label, score)
        if np.isfinite(value):
            values.append(value)
    values = np.asarray(values, np.float64)
    rng = np.random.default_rng(seed)
    draws = np.asarray([
        rng.choice(values, size=values.size, replace=True).mean()
        for _ in range(samples)
    ])
    return {
        "estimand": "macro held-out geometry-case mean AUROC",
        "estimate": float(values.mean()),
        "ci95_low": float(np.quantile(draws, .025)),
        "ci95_high": float(np.quantile(draws, .975)),
        "cases": int(values.size),
    }


def complementarity(epe, first, second):
    epe = np.asarray(epe); first = np.asarray(first); second = np.asarray(second)
    finite = np.isfinite(epe) & np.isfinite(first) & np.isfinite(second)
    epe, first, second = epe[finite], first[finite], second[finite]
    first_high = first >= np.median(first)
    second_high = second >= np.median(second)
    output = {}
    for first_name, first_mask in (("first_low", ~first_high), ("first_high", first_high)):
        for second_name, second_mask in (("second_low", ~second_high), ("second_high", second_high)):
            selected = first_mask & second_mask
            output[f"{first_name}_{second_name}"] = {
                "points": int(selected.sum()),
                "mean_epe_px": float(epe[selected].mean()),
                "good_fraction": float((epe[selected] < GOOD_PX).mean()),
                "bad_fraction": float((epe[selected] > BAD_PX).mean()),
            }
    confident = ~first_high
    output["second_bad_auroc_within_first_low_risk"] = roc_auc(
        epe[confident] > BAD_PX, second[confident]
    )
    return output


@torch.no_grad()
def main():
    opt = options(); seed_everything(opt.seed)
    if opt.test_geometries != SPLIT_SIZE:
        raise ValueError("formal reliability-test audit requires exactly 171 geometries")
    save = Path(opt.save_dir); save.mkdir(parents=True, exist_ok=True)
    opt.xcat_root = opt.data_root
    ldm = load_ldm(opt.ldm_config, opt.ldm_ckpt); freeze(ldm)
    stack = FrozenDescriptorStack(
        ldm, opt.parent_descriptor_ckpt, opt.descriptor_kill_ckpt,
        opt.descriptor_audit_summary, "continued_control", torch.device("cuda"),
    )
    donors = json.loads(
        Path(opt.trajectory_audit).read_text(encoding="utf-8")
    )["donor_trajectories"]
    if any(int(item["patient"]) == 4 for item in donors):
        raise RuntimeError("locked patient4 donor detected")

    signal_names = (
        "entropy", "neg_pmax", "neg_margin", "cross_scale_21_px",
        "cross_scale_10_px", "cross_scale_total_px",
        "augmentation_disagreement_px", "augmentation_variance_px2",
        "final_edge_risk", "scale2_edge_risk",
    )
    arrays = {key: [] for key in (
        "geometry_id", "slice_id", "phase", "severity", "motion_p95_px",
        "epe_px", *signal_names,
    )}
    case_arrays = []
    case_rows = []
    start, stop = SPLIT_RANGES["reliability_test"]
    augmentation_kinds = ("count", "gaussian", "blur", "intensity")

    for case_number, geometry_id in enumerate(range(start, stop), 1):
        severity = int((geometry_id - start) % 4)
        case = geometry_case(opt, donors, "val", geometry_id, severity, torch.device("cuda"))
        extraction_seed = stable_seed(
            "frozen_descriptor_evidence", opt.seed, geometry_id, severity
        )
        stages = descriptor_fields(
            stack, case["moving_a"], case["fixed_a"], extraction_seed,
            opt.candidate_chunk,
        )
        final = stages["scale2_to_scale1_to_scale0"]
        grid = final["offset"].shape[-2:]
        native_shape = case["forward"].shape[-2:]
        prediction = vector_to_native_on_grid(final["offset"], native_shape, grid)
        gt_grid = target_at_scale(case["forward"], grid)
        gt = vector_to_native_on_grid(gt_grid, native_shape, grid)
        epe = (prediction - gt).square().sum(1).sqrt()[0]

        stage2 = stages["scale2_anchor"]
        stage1 = stages["scale2_to_scale1"]
        d2 = vector_to_native_on_grid(stage2["offset"], native_shape, grid)
        d1 = vector_to_native_on_grid(stage1["offset"], native_shape, grid)
        d0 = prediction
        c21 = (d2 - d1).square().sum(1).sqrt()[0]
        c10 = (d1 - d0).square().sum(1).sqrt()[0]

        augmented_offsets = []
        for aug_index, kind in enumerate(augmentation_kinds):
            fixed_aug, moving_aug = perturb_pair(
                case["fixed_a"], case["moving_a"], kind,
                stable_seed("descriptor_aug", opt.seed, geometry_id, severity, aug_index),
            )
            aug_stages = descriptor_fields(
                stack, moving_aug, fixed_aug, extraction_seed,
                opt.candidate_chunk,
            )
            aug_final = aug_stages["scale2_to_scale1_to_scale0"]
            augmented_offsets.append(
                vector_to_native_on_grid(aug_final["offset"], native_shape, grid)
            )
        augmented = torch.stack(augmented_offsets, 0)
        disagreement = (augmented - d0[None]).square().sum(2).sqrt().mean(0)[0]
        aug_variance = augmented.var(0, unbiased=False).sum(1)[0]

        final_radius = float(final["lattice"].abs().max())
        scale2_radius = float(stage2["lattice"].abs().max())
        final_edge_risk = map_residual(final).abs().amax(1)[0] / max(final_radius, 1e-6)
        scale2_edge_native_grid = (
            map_residual(stage2).abs().amax(1) / max(scale2_radius, 1e-6)
        )
        scale2_edge_risk = scalar_to_grid(
            scale2_edge_native_grid, grid, mode="nearest"
        )[0]

        probability = final["probability"]
        top = probability.topk(2, dim=1).values
        entropy = final["entropy"][0]
        pmax = top[:, 0][0]
        margin = (top[:, 0] - top[:, 1])[0]
        candidate_support = final["valid"].any(1)[0]
        foreground, foreground_threshold = empirical_foreground(case["fixed_a"], grid)
        valid = foreground & candidate_support.detach().cpu().numpy()

        values = {
            "epe_px": epe.detach().cpu().numpy()[valid].astype(np.float32),
            "entropy": entropy.detach().cpu().numpy()[valid].astype(np.float32),
            "neg_pmax": (-pmax).detach().cpu().numpy()[valid].astype(np.float32),
            "neg_margin": (-margin).detach().cpu().numpy()[valid].astype(np.float32),
            "cross_scale_21_px": c21.detach().cpu().numpy()[valid].astype(np.float32),
            "cross_scale_10_px": c10.detach().cpu().numpy()[valid].astype(np.float32),
            "cross_scale_total_px": (c21 + c10).detach().cpu().numpy()[valid].astype(np.float32),
            "augmentation_disagreement_px": disagreement.detach().cpu().numpy()[valid].astype(np.float32),
            "augmentation_variance_px2": aug_variance.detach().cpu().numpy()[valid].astype(np.float32),
            "final_edge_risk": final_edge_risk.detach().cpu().numpy()[valid].astype(np.float32),
            "scale2_edge_risk": scale2_edge_risk.detach().cpu().numpy()[valid].astype(np.float32),
        }
        case_arrays.append({
            "geometry_id": geometry_id,
            "slice_id": int(case["slice"]),
            "phase": int(case["phase"]),
            "severity": severity,
            "motion_p95_px": float(case["motion_p95_px"]),
            **values,
        })
        points = values["epe_px"].size
        metadata = {
            "geometry_id": geometry_id,
            "slice_id": int(case["slice"]),
            "phase": int(case["phase"]),
            "severity": severity,
            "motion_p95_px": float(case["motion_p95_px"]),
        }
        for key, value in metadata.items():
            arrays[key].append(np.full(points, value))
        for key, value in values.items():
            arrays[key].append(value)
        case_rows.append({
            **metadata,
            "points": int(points),
            "foreground_threshold": foreground_threshold,
            "mean_epe_px": float(values["epe_px"].mean()),
            "p95_epe_px": float(np.quantile(values["epe_px"], .95)),
            "good_fraction": float((values["epe_px"] < GOOD_PX).mean()),
            "bad_fraction": float((values["epe_px"] > BAD_PX).mean()),
        })
        print(
            f"[Frozen evidence] {case_number}/{SPLIT_SIZE} "
            f"geometry={geometry_id} phase={case['phase']} severity={severity}",
            flush=True,
        )

    pooled = {key: np.concatenate(value) for key, value in arrays.items()}
    if sorted(set(map(int, pooled["phase"]))) != list(range(1, 10)):
        raise RuntimeError("held-out reliability-test does not cover phases1..9")
    if set(map(int, pooled["geometry_id"])) & set(range(0, 171)):
        raise RuntimeError("held-out geometry overlaps prior descriptor audit IDs")

    signal_report = {}
    bootstrap_index = 0
    for signal in signal_names:
        signal_report[signal] = signal_metrics(pooled["epe_px"], pooled[signal])
        signal_report[signal]["macro_case_good_auroc"] = macro_case_bootstrap(
            case_arrays, signal, "good", opt.bootstrap_samples,
            opt.seed + bootstrap_index,
        ); bootstrap_index += 1
        signal_report[signal]["macro_case_bad_auroc"] = macro_case_bootstrap(
            case_arrays, signal, "bad", opt.bootstrap_samples,
            opt.seed + bootstrap_index,
        ); bootstrap_index += 1

    large_threshold = float(np.quantile(
        [row["motion_p95_px"] for row in case_rows], .75
    ))
    large = pooled["motion_p95_px"] >= large_threshold
    large_report = {
        signal: signal_metrics(pooled["epe_px"][large], pooled[signal][large])
        for signal in signal_names
    }
    complementarity_report = {
        "entropy_vs_augmentation": complementarity(
            pooled["epe_px"], pooled["entropy"],
            pooled["augmentation_disagreement_px"],
        ),
        "entropy_vs_cross_scale": complementarity(
            pooled["epe_px"], pooled["entropy"],
            pooled["cross_scale_total_px"],
        ),
        "augmentation_vs_cross_scale": complementarity(
            pooled["epe_px"], pooled["augmentation_disagreement_px"],
            pooled["cross_scale_total_px"],
        ),
    }

    np.savez_compressed(save / "heldout_descriptor_evidence_points.npz", **pooled)
    write_csv(save / "heldout_geometry_case_summary.csv", case_rows)
    split_manifest = {
        name: {"start_inclusive": begin, "stop_exclusive": end, "cases": end - begin}
        for name, (begin, end) in SPLIT_RANGES.items()
    }
    report = {
        "version": VERSION,
        "frozen_descriptor": True,
        "registration_model_used": False,
        "reliability_head_trained": False,
        "patient4_read": False,
        "split_manifest": split_manifest,
        "evaluated_split": "reliability_test",
        "heldout_from_prior_geometry_ids_0_170": True,
        "heldout_patient_limit": "patient2 reused; geometry seeds, donor assignments and noise realizations are unseen",
        "points": int(pooled["epe_px"].size),
        "cases": len(case_arrays),
        "phase_coverage": sorted(set(map(int, pooled["phase"]))),
        "severity_coverage": sorted(set(map(int, pooled["severity"]))),
        "good_threshold_px": GOOD_PX,
        "bad_threshold_px": BAD_PX,
        "large_deformation_threshold_motion_p95_px": large_threshold,
        "single_signal_overall": signal_report,
        "single_signal_large_deformation_q4": large_report,
        "complementarity_median_risk_quadrants": complementarity_report,
        "pre_registered_stop_rule": {
            "continue_to_reliability_head_only_if": (
                "augmentation/cross-scale evidence adds stable held-out information "
                "beyond entropy, judged by macro-case bootstrap and complementarity"
            ),
            "registration_training_allowed": False,
        },
        "contracts": {
            "predictor_inputs": "descriptor-only posterior, scales, augmentation stability, search-edge evidence",
            "gt_dvf_role": "judge-only EPE labels",
            "heart_or_liver_mask_in_predictor": False,
            "v2_anchor_or_strong_dvf_used": False,
            "audit_domain": "PET-derived empirical foreground intersect descriptor candidate-valid",
            "augmentation_geometry_changed": False,
            "same_ldm_noise_seed_across_augmentations": True,
            "quintiles": "exact equal-count rank bins; Q1 lowest risk",
            "auprc_ties": "grouped equal-score thresholds",
        },
    }
    (save / "frozen_descriptor_evidence_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
