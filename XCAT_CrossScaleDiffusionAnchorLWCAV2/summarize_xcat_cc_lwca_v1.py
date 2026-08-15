"""Fixed-step comparison with logical-slice clustered paired bootstrap."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


METHODS = (
    "original_lgca", "v2_fixed_query_r1", "v2_swin_context_r0",
    "v2_swin_context_r1", "v2_swin_context_r1_shuffle",
)
PRIMARY_CHOICES = ("v2_fixed_query_r1", "v2_swin_context_r1")
TOPOLOGY_NEG_RATIO_TOLERANCE = 1e-6
SHUFFLE_VALIDITY_TOLERANCE = 1e-7
SHUFFLE_MAX_NEAR_CENTER_FRACTION = .01
SHUFFLE_MIN_CHANGED_FRACTION = .95
SHUFFLE_MAX_SINGLETON_FRACTION = .05
REFERENCES = (
    "original_lgca", "v2_fixed_query_r1", "v2_swin_context_r0",
    "v2_swin_context_r1_shuffle",
)


def options():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_root", required=True)
    parser.add_argument("--step", type=int, default=5000)
    parser.add_argument("--bootstrap_repetitions", type=int, default=5000)
    parser.add_argument("--bootstrap_seed", type=int, default=20260810)
    parser.add_argument("--primary_method", choices=PRIMARY_CHOICES, required=True)
    return parser.parse_args()


def write_csv(path, rows):
    if not rows:
        raise ValueError("cannot write empty table")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pair_key(row):
    return int(row["patient"]), int(row["slice_id"]), int(row["phase"])


def cluster_bootstrap(candidate, reference, keys, endpoint, repetitions, seed):
    if endpoint == "heart_dice":
        differences = np.asarray([
            float(candidate[key][endpoint]) - float(reference[key][endpoint]) for key in keys
        ])
    elif endpoint == "heart_assd_px":
        differences = np.asarray([
            float(reference[key][endpoint]) - float(candidate[key][endpoint]) for key in keys
        ])
    else:
        raise ValueError(endpoint)
    clusters = sorted(set((key[0], key[1]) for key in keys))
    cluster_values = {
        cluster: differences[[
            index for index, key in enumerate(keys) if (key[0], key[1]) == cluster
        ]]
        for cluster in clusters
    }
    rng = np.random.default_rng(int(seed))
    draws = np.empty(int(repetitions), dtype=np.float64)
    for iteration in range(int(repetitions)):
        selected = rng.integers(0, len(clusters), size=len(clusters))
        draws[iteration] = np.concatenate([
            cluster_values[clusters[index]] for index in selected
        ]).mean()
    cluster_means = np.asarray([cluster_values[cluster].mean() for cluster in clusters])
    return {
        "mean_benefit": float(differences.mean()),
        "ci95_low": float(np.quantile(draws, .025)),
        "ci95_high": float(np.quantile(draws, .975)),
        "positive_cluster_fraction": float((cluster_means > 0).mean()),
        "zero_cluster_fraction": float((cluster_means == 0).mean()),
        "clusters": len(clusters),
        "pairs": len(keys),
        "bootstrap_repetitions": int(repetitions),
    }


def main():
    opt = options()
    primary = opt.primary_method
    if opt.bootstrap_repetitions < 1000:
        raise ValueError("at least 1000 clustered bootstrap repetitions are required")
    root = Path(opt.save_root)
    payloads = {}
    for method in METHODS:
        path = root / method / f"validation_step_{opt.step:06d}.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        payloads[method] = json.loads(path.read_text(encoding="utf-8"))
    summaries = {method: payloads[method]["summary"] for method in METHODS}
    indexed = {
        method: {pair_key(row): row for row in payloads[method]["per_pair"]}
        for method in METHODS
    }
    common_keys = sorted(indexed["original_lgca"])
    for method in METHODS:
        if sorted(indexed[method]) != common_keys:
            raise RuntimeError(f"paired validation keys differ for {method}")
    for key in common_keys:
        baseline = indexed["original_lgca"][key]
        for method in METHODS[1:]:
            row = indexed[method][key]
            for field in ("heart_dice_before", "heart_assd_px_before",
                          "heart_centroid_px_before"):
                if abs(float(row[field]) - float(baseline[field])) > 1e-8:
                    raise RuntimeError(f"unpaired baseline field {field}: {method} {key}")

    baseline_summary = summaries["original_lgca"]
    threshold = float(baseline_summary["large_motion_threshold_centroid_px"])
    subsets = {
        "large_motion": [key for key in common_keys if
                         float(indexed["original_lgca"][key]["heart_centroid_px_before"])
                         >= threshold],
        "overall": common_keys,
    }
    comparisons = []
    for method in METHODS:
        row = summaries[method]
        comparisons.append({
            "method": method, "step": opt.step,
            "heart_dice": row["heart_dice"],
            "heart_dice_delta": row["heart_dice"] - baseline_summary["heart_dice"],
            "heart_assd_px": row["heart_assd_px"],
            "heart_assd_improvement_px": baseline_summary["heart_assd_px"] - row["heart_assd_px"],
            "large_motion_heart_dice": row["large_motion_heart_dice"],
            "large_motion_heart_dice_delta": row["large_motion_heart_dice"]
            - baseline_summary["large_motion_heart_dice"],
            "large_motion_heart_assd_px": row["large_motion_heart_assd_px"],
            "large_motion_heart_assd_improvement_px":
            baseline_summary["large_motion_heart_assd_px"]
            - row["large_motion_heart_assd_px"],
            "neg_ratio": row["neg_ratio"], "min_jac": row["min_jac"],
            "inverse_rms_px": row["inverse_rms_px"],
        })
    write_csv(root / f"fixed_step_{opt.step:06d}_comparison.csv", comparisons)

    bootstrap_rows = []
    for reference_index, reference_method in enumerate(REFERENCES):
        for subset_index, (subset, keys) in enumerate(subsets.items()):
            for endpoint_index, endpoint in enumerate(("heart_dice", "heart_assd_px")):
                result = cluster_bootstrap(
                    indexed[primary], indexed[reference_method], keys, endpoint,
                    opt.bootstrap_repetitions,
                    opt.bootstrap_seed + reference_index * 100 + subset_index * 10
                    + endpoint_index,
                )
                bootstrap_rows.append({
                    "candidate": primary,
                    "reference": reference_method,
                    "comparison": f"{primary}_minus_{reference_method}",
                    "subset": subset,
                    "is_primary_subset": subset == "large_motion",
                    "endpoint": endpoint,
                    "benefit_sign": "candidate-reference" if endpoint == "heart_dice"
                    else "reference-candidate",
                    **result,
                })
    bootstrap_path = root / f"fixed_step_{opt.step:06d}_paired_cluster_bootstrap.csv"
    write_csv(bootstrap_path, bootstrap_rows)

    shuffle_summary = summaries["v2_swin_context_r1_shuffle"]
    validity = {
        "correct_valid_fraction": shuffle_summary.get("shuffle_correct_valid_fraction"),
        "shuffle_valid_fraction": shuffle_summary.get("shuffle_applied_valid_fraction"),
        "correct_valid_candidates_per_pixel": shuffle_summary.get(
            "shuffle_correct_valid_candidates_per_pixel"
        ),
        "shuffle_valid_candidates_per_pixel": shuffle_summary.get(
            "shuffle_applied_valid_candidates_per_pixel"
        ),
        "mean_validity_match_abs_error": shuffle_summary.get(
            "shuffle_validity_match_abs_error"
        ),
        "valid_count_exact_match_fraction": shuffle_summary.get(
            "shuffle_valid_count_exact_match_fraction"
        ),
        "changed_fraction": shuffle_summary.get("shuffle_changed_fraction"),
        "near_center_fraction": shuffle_summary.get("shuffle_near_center_fraction"),
        "singleton_fraction": shuffle_summary.get("shuffle_singleton_fraction"),
    }
    validity["frozen_tolerance"] = SHUFFLE_VALIDITY_TOLERANCE
    validity["control_passed"] = (
        validity["mean_validity_match_abs_error"] is not None
        and validity["mean_validity_match_abs_error"] <= SHUFFLE_VALIDITY_TOLERANCE
        and validity["valid_count_exact_match_fraction"] is not None
        and validity["valid_count_exact_match_fraction"] >= 1.0 - 1e-7
        and validity["changed_fraction"] is not None
        and validity["changed_fraction"] >= SHUFFLE_MIN_CHANGED_FRACTION
        and validity["near_center_fraction"] is not None
        and validity["near_center_fraction"] <= SHUFFLE_MAX_NEAR_CENTER_FRACTION
        and validity["singleton_fraction"] is not None
        and validity["singleton_fraction"] <= SHUFFLE_MAX_SINGLETON_FRACTION
    )
    primary_large = [row for row in bootstrap_rows if row["subset"] == "large_motion"]
    mean_mechanism_supported = all(row["mean_benefit"] > 0 for row in primary_large)
    strict_cluster_supported = all(row["ci95_low"] > 0 for row in primary_large)
    topology_noninferior = (
        float(summaries[primary]["neg_ratio"])
        <= float(summaries["original_lgca"]["neg_ratio"])
        + TOPOLOGY_NEG_RATIO_TOLERANCE
    )
    decision = {
        "version": "XCATCCLWCAClusteredInferenceV1.1",
        "step": opt.step,
        "primary_candidate": primary,
        "primary_comparisons": [f"{primary} vs {reference}" for reference in REFERENCES],
        "primary_subset": "large_motion Heart defined once from original unregistered centroid Q4",
        "primary_endpoints": ["Heart Dice", "Heart ASSD"],
        "cluster_unit": "(patient, logical_slice); phases remain inside cluster",
        "bootstrap_seed": opt.bootstrap_seed,
        "bootstrap_repetitions": opt.bootstrap_repetitions,
        "positive_benefit_definition": {
            "heart_dice": "Unified-R1 Dice - reference Dice",
            "heart_assd_px": "reference ASSD - Unified-R1 ASSD",
        },
        "shuffle_validity_audit": validity,
        "mean_level_mechanism_supported": (
            validity["control_passed"] and topology_noninferior
            and mean_mechanism_supported
        ),
        "strict_cluster_ci_supported": (
            validity["control_passed"] and topology_noninferior
            and strict_cluster_supported
        ),
        "topology_noninferior_to_original": topology_noninferior,
        "topology_neg_ratio_tolerance": TOPOLOGY_NEG_RATIO_TOLERANCE,
        "fixed_step_results": comparisons,
        "paired_cluster_bootstrap": bootstrap_rows,
        "support_condition": (
            "Unified-R1 should improve large-motion Heart Dice and ASSD over Original, "
            "Unified-NoCorr, Unified-R0 and exact-validity Shuffle, and not "
            "increase negative Jacobians; the shuffle validity control must pass; "
            "confidence intervals and positive cluster "
            "fractions are reported without treating phases as independent subjects"
        ),
    }
    (root / f"fixed_step_{opt.step:06d}_decision.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    (root / f"fixed_step_{opt.step:06d}_paired_cluster_bootstrap.json").write_text(
        json.dumps(bootstrap_rows, indent=2), encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
