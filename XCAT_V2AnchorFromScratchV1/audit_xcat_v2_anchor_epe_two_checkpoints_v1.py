#!/usr/bin/env python3
"""Evaluate identical 171 validation pairs for V2 and V2+Anchor checkpoints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.utils.data as Data

from TransModels.LDMMorph import LDMMorph
from TransModels.XCATCorrespondenceConditionedLWCAV1 import (
    CorrespondenceConditionedDiffeomorphic,
    CorrespondenceConditionedLDMMorph,
)
from train_xcat_cc_lwca_v1 import FrozenDescriptorStack, validate
from train_xcat_phase_graph_registration_v1 import freeze
from utils.utils import SpatialTransform
from xcat_geometry_descriptor_common_v1 import sha256
from xcat_phase_graph_common_v1 import XCATGraphSequenceDataset, collate_sequences
from xcat_registration_runtime_v1 import load_ldm, seed_everything

VERSION = "XCATV2AnchorEPETwoCheckpointAuditV1.0"
FIELDS = (
    "pairs", "anchor_epe_px", "anchor_target_magnitude_px",
    "anchor_prediction_magnitude_px", "anchor_valid_fraction_image",
    "anchor_valid_fraction_foreground", "heart_dice", "heart_assd_px",
    "heart_hd95_px", "heart_centroid_px", "neg_ratio", "folds", "min_jac",
    "large_motion_pairs", "large_motion_anchor_epe_px",
    "large_motion_anchor_target_magnitude_px",
    "large_motion_anchor_prediction_magnitude_px",
    "large_motion_anchor_valid_fraction_image",
    "large_motion_anchor_valid_fraction_foreground",
    "large_motion_heart_dice", "large_motion_heart_assd_px",
    "large_motion_heart_hd95_px", "large_motion_heart_centroid_px",
    "large_motion_neg_ratio", "large_motion_folds", "large_motion_min_jac",
    "large_motion_threshold_centroid_px",
)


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
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--seed", type=int, default=20260808)
    p.add_argument("--t_enc", type=int, default=1)
    p.add_argument("--candidate_chunk", type=int, default=16)
    p.add_argument("--fg_thr", type=float, default=.05)
    p.add_argument("--closure_epsilon_px", type=float, default=.05)
    p.add_argument("--integration_steps", type=int, default=6)
    p.add_argument("--velocity_limit", type=float, default=.25)
    p.add_argument("--descriptor_method", default="continued_control")
    p.add_argument("--method", default="v2_swin_context_r1")
    p.add_argument("--graph_mode", default="bidirectional_reference")
    return p.parse_args()


def compact(summary):
    return {key: summary[key] for key in FIELDS if key in summary}


def paired_delta(v2_rows, anchor_rows):
    key = lambda row: (row["patient"], row["slice_id"], row["phase"])
    a = {key(row): row for row in v2_rows}
    b = {key(row): row for row in anchor_rows}
    if set(a) != set(b) or len(a) != 171:
        raise RuntimeError(f"validation key mismatch: {len(a)} vs {len(b)}")
    threshold_a = float(np.quantile([row["heart_centroid_px_before"] for row in v2_rows], .75))
    threshold_b = float(np.quantile([row["heart_centroid_px_before"] for row in anchor_rows], .75))
    if abs(threshold_a - threshold_b) > 1e-9:
        raise RuntimeError("large-motion thresholds differ")
    all_delta, large_delta = [], []
    for item in sorted(a):
        delta = a[item]["anchor_epe_px"] - b[item]["anchor_epe_px"]
        all_delta.append(delta)
        if a[item]["heart_centroid_px_before"] >= threshold_a:
            large_delta.append(delta)
    return {
        "definition": "positive means Anchor checkpoint is closer to frozen correspondence",
        "anchor_epe_reduction_px": float(np.mean(all_delta)),
        "anchor_epe_reduction_positive_pair_fraction": float(np.mean(np.asarray(all_delta) > 0)),
        "large_motion_anchor_epe_reduction_px": float(np.mean(large_delta)),
        "large_motion_anchor_epe_reduction_positive_pair_fraction": float(
            np.mean(np.asarray(large_delta) > 0)
        ),
        "large_motion_threshold_centroid_px": threshold_a,
    }


def main():
    opt = options(); seed_everything(opt.seed)
    save = Path(opt.save_dir); save.mkdir(parents=True, exist_ok=True)
    ldm = load_ldm(opt.ldm_config, opt.ldm_ckpt); freeze(ldm)
    stack = FrozenDescriptorStack(
        ldm, opt.parent_descriptor_ckpt, opt.descriptor_kill_ckpt,
        opt.descriptor_audit_summary, opt.descriptor_method, torch.device("cuda"),
    )
    base = LDMMorph(256, 384, 640, 896, use_ldm=True, use_motion_film=False)
    backbone = CorrespondenceConditionedLDMMorph(base, opt.method, pair_score_channels=256)
    model = CorrespondenceConditionedDiffeomorphic(
        backbone, opt.integration_steps, opt.velocity_limit
    ).cuda()
    transform = SpatialTransform().cuda().eval(); freeze(transform)
    loader = Data.DataLoader(
        XCATGraphSequenceDataset(opt.data_root, "val", flip=False), batch_size=1,
        shuffle=False, num_workers=0, collate_fn=collate_sequences,
    )
    results, rows_by_name = {}, {}
    for name, path in (("v2", opt.v2_checkpoint), ("anchor", opt.anchor_checkpoint)):
        payload = torch.load(path, map_location="cpu")
        if payload.get("method") != opt.method:
            raise RuntimeError(f"{name} method mismatch: {payload.get('method')}")
        if int(payload.get("step", -1)) != opt.step:
            raise RuntimeError(
                f"{name} is not step {opt.step}: {payload.get('step')}"
            )
        model.load_state_dict(payload["model_state_dict"], strict=True)
        summary, rows = validate(opt, model, stack, transform, loader, opt.step)
        if int(summary["pairs"]) != 171:
            raise RuntimeError(f"{name} evaluated {summary['pairs']} pairs")
        results[name] = {
            "checkpoint": str(path), "checkpoint_sha256": sha256(path),
            "metrics": compact(summary),
        }
        rows_by_name[name] = rows
        print(f"[{name}]", results[name]["metrics"])
    report = {
        "version": VERSION, "checkpoint_step": opt.step,
        "fixed_validation_pairs": 171,
        "same_frozen_ldm_descriptor_stack": True,
        "v2": results["v2"], "anchor": results["anchor"],
        "paired_comparison": paired_delta(rows_by_name["v2"], rows_by_name["anchor"]),
    }
    (save / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (save / "per_pair.json").write_text(json.dumps({
        "v2": rows_by_name["v2"], "anchor": rows_by_name["anchor"]
    }, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
