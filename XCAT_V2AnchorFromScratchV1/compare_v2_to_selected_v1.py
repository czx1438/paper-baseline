"""Paired fixed-step inference for V2 versus the preselected V1/V1.1 Query."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


TOPOLOGY_NEG_RATIO_TOLERANCE = 1e-6
PAIR_FIELDS = ("patient", "slice_id", "phase")
BASELINE_FIELDS = (
    "heart_dice_before", "heart_assd_px_before", "heart_hd95_px_before",
    "heart_centroid_px_before", "liver_dice_before", "foreground_ncc_before",
)


def options():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2_validation", required=True)
    parser.add_argument("--selected_v1_validation", required=True)
    parser.add_argument("--selected_query", choices=("fixed_query", "swin_context"),
                        required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--bootstrap_repetitions", type=int, default=10000)
    parser.add_argument("--bootstrap_seed", type=int, default=20260811)
    parser.add_argument("--numeric_tolerance", type=float, default=1e-8)
    return parser.parse_args()


def load(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "summary" not in payload or "per_pair" not in payload:
        raise ValueError(f"not a registration validation payload: {path}")
    return payload


def key(row):
    return tuple(int(row[field]) for field in PAIR_FIELDS)


def index(rows, label):
    indexed = {}
    for row in rows:
        current = key(row)
        if current in indexed:
            raise RuntimeError(f"duplicate pair in {label}: {current}")
        indexed[current] = row
    return indexed


def benefits(candidate, reference, keys, endpoint):
    if endpoint == "heart_dice":
        return np.asarray([
            float(candidate[item][endpoint]) - float(reference[item][endpoint])
            for item in keys
        ], dtype=np.float64)
    if endpoint in ("heart_assd_px", "heart_hd95_px", "heart_centroid_px"):
        return np.asarray([
            float(reference[item][endpoint]) - float(candidate[item][endpoint])
            for item in keys
        ], dtype=np.float64)
    raise ValueError(endpoint)


def clustered_bootstrap(values, keys, repetitions, seed):
    clusters = sorted(set((item[0], item[1]) for item in keys))
    cluster_values = {
        cluster: values[[index for index, item in enumerate(keys)
                         if (item[0], item[1]) == cluster]]
        for cluster in clusters
    }
    rng = np.random.default_rng(int(seed))
    draws = np.empty(int(repetitions), dtype=np.float64)
    for iteration in range(int(repetitions)):
        selected = rng.integers(0, len(clusters), size=len(clusters))
        draws[iteration] = np.concatenate(
            [cluster_values[clusters[position]] for position in selected]
        ).mean()
    cluster_means = np.asarray([cluster_values[item].mean() for item in clusters])
    return {
        "mean_benefit": float(values.mean()),
        "ci95_low": float(np.quantile(draws, .025)),
        "ci95_high": float(np.quantile(draws, .975)),
        "positive_cluster_fraction": float((cluster_means > 0).mean()),
        "clusters": len(clusters),
        "pairs": len(keys),
        "bootstrap_repetitions": int(repetitions),
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    opt = options()
    if opt.bootstrap_repetitions < 1000:
        raise ValueError("at least 1000 bootstrap repetitions are required")
    v2 = load(opt.v2_validation)
    v1 = load(opt.selected_v1_validation)
    v2_index = index(v2["per_pair"], "V2")
    v1_index = index(v1["per_pair"], "selected V1/V1.1")
    keys = sorted(v2_index)
    if keys != sorted(v1_index):
        only_v2 = sorted(set(v2_index) - set(v1_index))[:5]
        only_v1 = sorted(set(v1_index) - set(v2_index))[:5]
        raise RuntimeError(f"pair keys differ: only_v2={only_v2} only_v1={only_v1}")
    for item in keys:
        for field in BASELINE_FIELDS:
            difference = abs(float(v2_index[item][field]) - float(v1_index[item][field]))
            if difference > opt.numeric_tolerance:
                raise RuntimeError(
                    f"unpaired baseline {field} at {item}: abs_diff={difference:.3e}"
                )

    v2_threshold = float(v2["summary"]["large_motion_threshold_centroid_px"])
    v1_threshold = float(v1["summary"]["large_motion_threshold_centroid_px"])
    if abs(v2_threshold - v1_threshold) > opt.numeric_tolerance:
        raise RuntimeError(
            f"large-motion thresholds differ: V2={v2_threshold} V1={v1_threshold}"
        )
    subsets = {
        "overall": keys,
        "large_motion": [item for item in keys if
                         float(v1_index[item]["heart_centroid_px_before"])
                         >= v1_threshold],
    }
    rows = []
    endpoints = ("heart_dice", "heart_assd_px", "heart_hd95_px",
                 "heart_centroid_px")
    for subset_index, (subset, subset_keys) in enumerate(subsets.items()):
        if not subset_keys:
            raise RuntimeError(f"empty subset: {subset}")
        for endpoint_index, endpoint in enumerate(endpoints):
            values = benefits(v2_index, v1_index, subset_keys, endpoint)
            rows.append({
                "candidate": "V2_cross_scale_anchor",
                "reference": f"selected_V1_{opt.selected_query}_old_anchor",
                "subset": subset,
                "endpoint": endpoint,
                "benefit_sign": "V2-V1" if endpoint == "heart_dice" else "V1-V2",
                **clustered_bootstrap(
                    values, subset_keys, opt.bootstrap_repetitions,
                    opt.bootstrap_seed + subset_index * 100 + endpoint_index,
                ),
            })

    v2_summary, v1_summary = v2["summary"], v1["summary"]
    topology = {
        "neg_ratio_v2": float(v2_summary["neg_ratio"]),
        "neg_ratio_v1": float(v1_summary["neg_ratio"]),
        "neg_ratio_tolerance": TOPOLOGY_NEG_RATIO_TOLERANCE,
        "neg_ratio_noninferior": (
            float(v2_summary["neg_ratio"])
            <= float(v1_summary["neg_ratio"]) + TOPOLOGY_NEG_RATIO_TOLERANCE
        ),
        "folds_v2": float(v2_summary.get("folds", 0.0)),
        "folds_v1": float(v1_summary.get("folds", 0.0)),
        "min_jac_v2": float(v2_summary["min_jac"]),
        "min_jac_v1": float(v1_summary["min_jac"]),
        "inverse_rms_px_v2": float(v2_summary["inverse_rms_px"]),
        "inverse_rms_px_v1": float(v1_summary["inverse_rms_px"]),
        "oob_ratio_v2": float(v2_summary["oob_ratio"]),
        "oob_ratio_v1": float(v1_summary["oob_ratio"]),
    }
    primary = [row for row in rows if row["subset"] == "large_motion"
               and row["endpoint"] in ("heart_dice", "heart_assd_px")]
    decision = {
        "version": "XCATV2VersusSelectedV1PairedComparisonV1.0",
        "selected_query_frozen_before_v2": opt.selected_query,
        "v2_validation": str(Path(opt.v2_validation).resolve()),
        "selected_v1_validation": str(Path(opt.selected_v1_validation).resolve()),
        "pair_keys_exact_match": True,
        "unregistered_baselines_exact_match": True,
        "large_motion_threshold_exact_match": True,
        "large_motion_threshold_centroid_px": v1_threshold,
        "cluster_unit": "(patient, logical_slice); phases remain within cluster",
        "primary_subset": "large_motion",
        "primary_endpoints": ["heart_dice", "heart_assd_px"],
        "mean_level_anchor_transfer_supported": (
            all(row["mean_benefit"] > 0 for row in primary)
            and topology["neg_ratio_noninferior"]
        ),
        "strict_cluster_ci_supported": (
            all(row["ci95_low"] > 0 for row in primary)
            and topology["neg_ratio_noninferior"]
        ),
        "topology": topology,
        "paired_cluster_bootstrap": rows,
    }
    output = Path(opt.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "v2_vs_selected_v1_cluster_bootstrap.csv", rows)
    (output / "v2_vs_selected_v1_decision.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
