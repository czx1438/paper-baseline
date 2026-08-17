#!/usr/bin/env python3
"""Post-cache nested diagnostic for context x candidate interaction observability.

Consumes only the frozen feature cache from XCATExpertProposalRoutingPressureAuditV1.0.
No XCAT images, masks, LDM, descriptor, registration model, Router, or Expert weights
are loaded here.  Patient4 cannot be read by construction.

Primary question
----------------
Does the *correctly associated* expert proposal add held-out routing-utility
information beyond the already-useful state-only representation, once we test a
strictly nested residual model that can always fall back to the state-only score
and that explicitly contains context x candidate interactions?
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from xcat_expert_proposal_nested_interaction_common_v2 import (
    center_expert_scores,
    cluster_bootstrap_mean,
    expert_utility_metrics,
    oof_loso_nested_predictions,
)


VERSION = "XCATExpertProposalNestedInteractionAuditV2.0"
METHOD = "v2_swin_context_r1"
UPSTREAM_VERSION = "XCATExpertProposalRoutingPressureAuditV1.0"
EXPECTED_CHECKPOINT_SHA256 = "23a788793a7d035da680a68f43a77ac2024ec55289f0d0c93dd7d7e9c46db9e6"
EXPECTED_CELLS = 6183
EXPECTED_PAIRS = 171
EXPECTED_SLICES = 19
EXPECTED_LARGE_PAIRS = 43
EXPECTED_STATE_GLOBAL = {
    "centered_pearson": 0.1711267317674205,
    "centered_spearman": 0.15587769362242798,
    "mean_cell_cosine": 0.1317798959191657,
    "positive_descent_alignment_fraction": 0.5636422448649523,
    "top_expert_accuracy": 0.4180818372958111,
}
UPSTREAM_REPLAY_TOL = 2e-6


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def options():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--previous_root",
        default="./logs/XCAT_ExpertProposalRoutingPressureAuditV1/v2_swin_context_r1",
    )
    p.add_argument(
        "--save_root",
        default="./logs/XCAT_ExpertProposalNestedInteractionAuditV2",
    )
    p.add_argument("--ridge_lambda", type=float, default=1e-2)
    p.add_argument("--state_pca_rank", type=int, default=8)
    p.add_argument("--proposal_pca_rank", type=int, default=8)
    p.add_argument("--bootstrap_draws", type=int, default=4000)
    p.add_argument("--seed", type=int, default=20260808)
    p.add_argument("--shuffle_seed", type=int, default=20260816)
    p.add_argument("--save_prediction_npz", type=int, choices=(0, 1), default=1)
    return p.parse_args()


def read_csv(path: Path) -> List[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    raise ValueError(f"cannot parse boolean: {value!r}")


def write_csv(path: Path, rows: List[dict]):
    if not rows:
        return
    fields, seen = [], set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def per_pair_probe_metrics(pred, target, pair_ids, pair_meta):
    rows = []
    for pair_id in np.unique(pair_ids):
        mask = pair_ids == pair_id
        metrics = expert_utility_metrics(pred[mask], target[mask])
        meta = pair_meta[int(pair_id)]
        rows.append({
            "pair_id": int(pair_id),
            "patient": int(meta["patient"]),
            "slice_id": int(meta["slice_id"]),
            "phase": int(meta["phase"]),
            "large_motion": bool(meta["large_motion"]),
            **metrics,
        })
    return rows


def bootstrap_probe_metric(rows, key, seed, draws):
    return cluster_bootstrap_mean(
        [float(r[key]) for r in rows],
        [int(r["slice_id"]) for r in rows],
        seed=seed,
        draws=draws,
    )


def paired_bootstrap_difference(rows_a, rows_b, key, seed, draws):
    """Return B-A with logical-slice clustered bootstrap."""
    by_a = {int(r["pair_id"]): r for r in rows_a}
    by_b = {int(r["pair_id"]): r for r in rows_b}
    ids = sorted(set(by_a) & set(by_b))
    diffs, clusters = [], []
    for i in ids:
        a = float(by_a[i][key])
        b = float(by_b[i][key])
        if np.isfinite(a) and np.isfinite(b):
            diffs.append(b - a)
            clusters.append(int(by_a[i]["slice_id"]))
    return cluster_bootstrap_mean(diffs, clusters, seed=seed, draws=draws)


def verify_upstream(previous: Path):
    summary_path = previous / "summary.json"
    pair_path = previous / "per_pair.csv"
    npz_path = previous / "diagnostic_features_oof.npz"
    for path in (summary_path, pair_path, npz_path):
        if not path.is_file():
            raise RuntimeError(f"missing upstream audit artifact: {path}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("version") != UPSTREAM_VERSION:
        raise RuntimeError(
            f"wrong upstream version: {summary.get('version')} != {UPSTREAM_VERSION}"
        )
    checkpoint = summary.get("checkpoint") or {}
    if checkpoint.get("sha256") != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError("upstream checkpoint SHA does not match formal rerun@5000")
    if int(checkpoint.get("step", -1)) != 5000:
        raise RuntimeError("upstream checkpoint step must be 5000")
    if summary.get("patient4_read") is not False:
        raise RuntimeError("upstream audit patient4 contract is not false")
    replay = summary.get("learned_replay") or {}
    if replay.get("status") != "pass":
        raise RuntimeError("upstream learned replay did not pass")
    if abs(float(replay.get("heart_dice", -1)) - 0.6805043209397555) > UPSTREAM_REPLAY_TOL:
        raise RuntimeError("upstream Heart Dice replay changed")
    if abs(float(replay.get("large_motion_heart_dice", -1)) - 0.6303198150591817) > UPSTREAM_REPLAY_TOL:
        raise RuntimeError("upstream large-motion Heart Dice replay changed")
    sample = summary.get("sample_contract") or {}
    if int(sample.get("probe_active_body_cells", -1)) != EXPECTED_CELLS:
        raise RuntimeError("upstream active-cell count changed")
    if int(sample.get("pairs", -1)) != EXPECTED_PAIRS or int(sample.get("logical_slices", -1)) != EXPECTED_SLICES:
        raise RuntimeError("upstream pair/slice count changed")

    rows = read_csv(pair_path)
    if len(rows) != EXPECTED_PAIRS:
        raise RuntimeError(f"upstream per_pair rows={len(rows)} != {EXPECTED_PAIRS}")
    pair_meta: Dict[int, dict] = {}
    for row in rows:
        pid = int(row["pair_id"])
        if pid in pair_meta:
            raise RuntimeError(f"duplicate upstream pair_id={pid}")
        if int(row["patient"]) != 2:
            raise RuntimeError("upstream per_pair contains non-patient2 row")
        pair_meta[pid] = {
            "patient": int(row["patient"]),
            "slice_id": int(row["slice_id"]),
            "phase": int(row["phase"]),
            "large_motion": parse_bool(row["large_motion"]),
        }
    if sorted(pair_meta) != list(range(EXPECTED_PAIRS)):
        raise RuntimeError("upstream pair ids must be exactly 0..170")
    if sum(int(v["large_motion"]) for v in pair_meta.values()) != EXPECTED_LARGE_PAIRS:
        raise RuntimeError("upstream large-motion pair count changed")

    return summary, pair_meta, {
        "summary_json": str(summary_path),
        "summary_sha256": sha256(summary_path),
        "per_pair_csv": str(pair_path),
        "per_pair_sha256": sha256(pair_path),
        "diagnostic_npz": str(npz_path),
        "diagnostic_npz_sha256": sha256(npz_path),
    }


def load_cache(npz_path: Path):
    with np.load(npz_path, allow_pickle=False) as z:
        required = (
            "state", "expert_features", "privileged_utility_direction",
            "learned_scores", "state_only_oof", "logical_slice", "pair_id",
            "cell_y", "cell_x",
        )
        missing = [k for k in required if k not in z]
        if missing:
            raise RuntimeError(f"upstream NPZ missing keys: {missing}")
        data = {k: np.asarray(z[k]) for k in required}
    state = data["state"]
    experts = data["expert_features"]
    target = data["privileged_utility_direction"]
    if state.shape != (EXPECTED_CELLS, 32):
        raise RuntimeError(f"state shape changed: {state.shape}")
    if experts.shape != (EXPECTED_CELLS, 4, 64):
        raise RuntimeError(f"expert shape changed: {experts.shape}")
    if target.shape != (EXPECTED_CELLS, 4):
        raise RuntimeError(f"target shape changed: {target.shape}")
    if np.unique(data["logical_slice"]).size != EXPECTED_SLICES:
        raise RuntimeError("logical-slice count changed in NPZ")
    if np.unique(data["pair_id"]).size != EXPECTED_PAIRS:
        raise RuntimeError("pair count changed in NPZ")
    for name, value in data.items():
        if not np.isfinite(value).all():
            raise RuntimeError(f"non-finite upstream cache field: {name}")
    return data


def method_pair_rows(predictions, target, pair_ids, pair_meta):
    return {
        name: per_pair_probe_metrics(pred, target, pair_ids, pair_meta)
        for name, pred in predictions.items()
    }


def clustered_summary(pair_rows, pair_meta, seed, draws):
    keys = (
        "centered_spearman",
        "mean_cell_cosine",
        "positive_descent_alignment_fraction",
        "top_expert_accuracy",
    )
    out = {name: {} for name in pair_rows}
    out.update({
        "proposal_minus_state": {},
        "interaction_minus_state": {},
        "interaction_minus_proposal": {},
        "interaction_minus_shuffled": {},
        "shuffled_minus_state": {},
    })
    for j, key in enumerate(keys):
        for i, (name, rows) in enumerate(pair_rows.items()):
            out[name][key] = bootstrap_probe_metric(
                rows, key, seed + 100 * (i + 1) + j, draws
            )
        out["proposal_minus_state"][key] = paired_bootstrap_difference(
            pair_rows["state_only"], pair_rows["state_plus_proposal"], key,
            seed + 1000 + j, draws,
        )
        out["interaction_minus_state"][key] = paired_bootstrap_difference(
            pair_rows["state_only"], pair_rows["state_plus_interaction"], key,
            seed + 1100 + j, draws,
        )
        out["interaction_minus_proposal"][key] = paired_bootstrap_difference(
            pair_rows["state_plus_proposal"], pair_rows["state_plus_interaction"], key,
            seed + 1200 + j, draws,
        )
        out["interaction_minus_shuffled"][key] = paired_bootstrap_difference(
            pair_rows["state_plus_shuffled_interaction"], pair_rows["state_plus_interaction"], key,
            seed + 1300 + j, draws,
        )
        out["shuffled_minus_state"][key] = paired_bootstrap_difference(
            pair_rows["state_only"], pair_rows["state_plus_shuffled_interaction"], key,
            seed + 1400 + j, draws,
        )
    return out


def main():
    args = options()
    if abs(args.ridge_lambda - 1e-2) > 1e-12:
        raise RuntimeError("formal ridge lambda is pre-registered at 0.01")
    if int(args.state_pca_rank) != 8 or int(args.proposal_pca_rank) != 8:
        raise RuntimeError("formal PCA ranks are locked to 8/8")
    if int(args.seed) != 20260808 or int(args.shuffle_seed) != 20260816:
        raise RuntimeError("formal seeds changed")
    if int(args.bootstrap_draws) < 1000:
        raise RuntimeError("bootstrap_draws must be >= 1000")

    previous = Path(args.previous_root)
    upstream_summary, pair_meta, upstream_contract = verify_upstream(previous)
    data = load_cache(previous / "diagnostic_features_oof.npz")

    state = data["state"].astype(np.float64)
    experts = data["expert_features"].astype(np.float64)
    target = data["privileged_utility_direction"].astype(np.float64)
    groups = data["logical_slice"].astype(np.int64)
    pair_ids = data["pair_id"].astype(np.int64)
    cell_y = data["cell_y"].astype(np.int64)
    cell_x = data["cell_x"].astype(np.int64)

    predictions = oof_loso_nested_predictions(
        state=state,
        expert_features=experts,
        target_utility=target,
        groups=groups,
        pair_id=pair_ids,
        cell_y=cell_y,
        cell_x=cell_x,
        ridge_lambda=args.ridge_lambda,
        state_pca_rank=args.state_pca_rank,
        proposal_pca_rank=args.proposal_pca_rank,
        shuffle_seed=args.shuffle_seed,
    )

    # Reproduce the upstream state-only family before interpreting anything.
    saved_state = center_expert_scores(data["state_only_oof"].astype(np.float64))
    recomputed_state = center_expert_scores(predictions["state_only"])
    state_replay_error = float(np.max(np.abs(saved_state - recomputed_state)))
    if state_replay_error > 5e-6:
        raise RuntimeError(
            f"state-only OOF replay mismatch vs upstream cache: {state_replay_error}"
        )
    state_global = expert_utility_metrics(recomputed_state, target)
    for key, expected in EXPECTED_STATE_GLOBAL.items():
        if abs(float(state_global[key]) - expected) > 5e-6:
            raise RuntimeError(
                f"state-only global metric replay failed for {key}: "
                f"{state_global[key]} vs {expected}"
            )

    global_metrics = {
        name: expert_utility_metrics(pred, target)
        for name, pred in predictions.items()
    }
    pair_rows = method_pair_rows(predictions, target, pair_ids, pair_meta)
    clustered = clustered_summary(pair_rows, pair_meta, args.seed, args.bootstrap_draws)

    large_pair_rows = {
        name: [r for r in rows if r["large_motion"]]
        for name, rows in pair_rows.items()
    }
    if any(len(rows) != EXPECTED_LARGE_PAIRS for rows in large_pair_rows.values()):
        raise RuntimeError("large-motion per-pair rows must be 43 for every method")
    clustered_large = clustered_summary(
        large_pair_rows, pair_meta, args.seed + 5000, args.bootstrap_draws
    )

    save = Path(args.save_root) / METHOD
    save.mkdir(parents=True, exist_ok=True)

    protocol = {
        "version": VERSION,
        "scientific_question": (
            "Do correctly associated expert proposals add held-out routing-utility observability "
            "beyond state-only context when tested as a strictly nested context×candidate residual?"
        ),
        "registration_training_performed": False,
        "feature_extraction_performed": False,
        "mask_read_by_this_script": False,
        "patient4_read": False,
        "upstream_contract": upstream_contract,
        "probe_target_inherited_from_upstream": (
            "unit-normalized centered negative soft-Heart-Dice logit gradient; privileged target "
            "was created upstream after mask-free features were detached"
        ),
        "nested_design": {
            "state_baseline": "outer-fold standardized ridge 32->4",
            "strict_fallback": "augmented prediction = frozen outer-fold state prediction + learned shared residual",
            "proposal_representation": "Y_k - mean_k(Y), PCA fitted on outer-training mask-free proposal rows only",
            "state_pca_rank": args.state_pca_rank,
            "proposal_pca_rank": args.proposal_pca_rank,
            "proposal_only_residual_features": args.proposal_pca_rank,
            "interaction_residual_features": (
                args.proposal_pca_rank + args.state_pca_rank * args.proposal_pca_rank
            ),
            "interaction_formula": "[proposal_pc, vec(state_pc outer proposal_pc)]",
            "shuffled_control": (
                "same residual dimension/protocol; deterministic varying non-zero cyclic expert "
                "permutation within each cell preserves the exact proposal set but breaks candidate-to-expert association"
            ),
            "ridge_lambda": args.ridge_lambda,
            "ridge_definition": "mean-squared-error ridge",
            "outer_cv": "leave-one-logical-slice-out; all 9 phases of held slice stay together",
            "hyperparameter_search": False,
        },
        "primary_comparisons": [
            "state_plus_interaction minus state_only",
            "state_plus_interaction minus state_plus_proposal",
            "state_plus_interaction minus state_plus_shuffled_interaction",
        ],
        "interpretation_guardrail": (
            "A positive interaction-minus-state result alone is insufficient if the same gain is "
            "reproduced by shuffled candidates. Correct association and interaction-specific gain are required."
        ),
        "options": vars(args),
    }
    (save / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    summary = {
        "version": VERSION,
        "upstream_version": upstream_summary["version"],
        "upstream_checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "upstream_artifacts": upstream_contract,
        "cache_replay": {
            "status": "pass",
            "state_only_oof_centered_max_abs_error": state_replay_error,
            "state_only_global_metrics": state_global,
        },
        "sample_contract": {
            "active_cells": int(state.shape[0]),
            "pairs": int(np.unique(pair_ids).size),
            "logical_slices": int(np.unique(groups).size),
            "large_motion_pairs": EXPECTED_LARGE_PAIRS,
            "state_channels": int(state.shape[1]),
            "experts": int(experts.shape[1]),
            "expert_feature_channels": int(experts.shape[2]),
            "state_pca_rank": args.state_pca_rank,
            "proposal_pca_rank": args.proposal_pca_rank,
            "proposal_only_residual_features": args.proposal_pca_rank,
            "interaction_residual_features": int(
                args.proposal_pca_rank + args.state_pca_rank * args.proposal_pca_rank
            ),
        },
        "oof_probe_global_descriptive": global_metrics,
        "oof_probe_clustered_pair_macro": clustered,
        "oof_probe_clustered_pair_macro_large_motion": clustered_large,
        "interpretation_contract": {
            "support_candidate_interaction": (
                "Require held-out state_plus_interaction to improve over state_only and proposal-only, "
                "and to outperform the same-capacity shuffled-candidate interaction control. This supports "
                "context×candidate observability and justifies a Candidate-Aware residual Router experiment."
            ),
            "objective_alignment_priority": (
                "If state-only remains informative but correctly associated interaction adds no robust "
                "increment beyond proposal/shuffled controls, do not train Candidate-Aware Router solely "
                "from this hypothesis; prioritize why the mask-free training objective fails to exploit "
                "state information already present in x_dec."
            ),
            "capacity_warning": (
                "Interaction residual has more features than state-only; interaction-minus-shuffled is the "
                "critical same-capacity association control."
            ),
            "no_automatic_threshold": True,
        },
        "patient4_read": False,
    }
    (save / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    for name, rows in pair_rows.items():
        write_csv(save / f"probe_per_pair_{name}_oof.csv", rows)

    if args.save_prediction_npz:
        np.savez_compressed(
            save / "nested_probe_predictions_oof.npz",
            privileged_utility_direction=target.astype(np.float32),
            logical_slice=groups.astype(np.int16),
            pair_id=pair_ids.astype(np.int16),
            cell_y=cell_y.astype(np.int16),
            cell_x=cell_x.astype(np.int16),
            **{k: v.astype(np.float32) for k, v in predictions.items()},
        )

    print("[AUDIT PASS]")
    print(json.dumps({
        "cache_replay": summary["cache_replay"],
        "global": global_metrics,
        "primary_overall": {
            "interaction_minus_state": clustered["interaction_minus_state"],
            "interaction_minus_proposal": clustered["interaction_minus_proposal"],
            "interaction_minus_shuffled": clustered["interaction_minus_shuffled"],
        },
        "primary_large_motion": {
            "interaction_minus_state": clustered_large["interaction_minus_state"],
            "interaction_minus_proposal": clustered_large["interaction_minus_proposal"],
            "interaction_minus_shuffled": clustered_large["interaction_minus_shuffled"],
        },
        "output": str(save.resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
