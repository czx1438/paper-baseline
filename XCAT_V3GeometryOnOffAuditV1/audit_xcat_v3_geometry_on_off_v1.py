#!/usr/bin/env python3
"""Paired V3 checkpoint inference with its geometry message ON versus OFF."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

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


VERSION = "XCATV3GeometryOnOffAuditV1.0"
METHOD = "v3_explicit_attention_geometry"


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--data_root", default=None)
    p.add_argument("--mask_root", default=None)
    p.add_argument("--ldm_config", default=None)
    p.add_argument("--ldm_ckpt", default=None)
    p.add_argument("--parent_descriptor_ckpt", default=None)
    p.add_argument("--descriptor_kill_ckpt", default=None)
    p.add_argument("--descriptor_audit_summary", default=None)
    p.add_argument("--num_workers", type=int, default=0)
    return p.parse_args()


def numeric_delta(on, off):
    result = {}
    for key in sorted(set(on) & set(off)):
        if isinstance(on[key], (int, float)) and isinstance(off[key], (int, float)):
            result[key] = float(off[key]) - float(on[key])
    return result


def assert_paired(on_rows, off_rows):
    if len(on_rows) != len(off_rows) or len(on_rows) != 171:
        raise RuntimeError(f"expected paired 171 rows, got {len(on_rows)} and {len(off_rows)}")
    keys = ("patient", "slice_id", "phase")
    exact_fields = (
        "heart_dice_before", "heart_assd_px_before", "heart_hd95_px_before",
        "heart_centroid_px_before", "foreground_ncc_before", "foreground_mse_before",
    )
    for index, (on, off) in enumerate(zip(on_rows, off_rows)):
        if tuple(on[k] for k in keys) != tuple(off[k] for k in keys):
            raise RuntimeError(f"pair order mismatch at row {index}")
        for field in exact_fields:
            if on[field] != off[field]:
                raise RuntimeError(f"paired input metric mismatch at row {index}: {field}")


def main():
    cli = options()
    checkpoint = torch.load(cli.checkpoint, map_location="cpu")
    if checkpoint.get("method") != METHOD:
        raise RuntimeError(f"checkpoint method is not {METHOD}: {checkpoint.get('method')}")
    saved = dict(checkpoint.get("options", {}))
    for name in (
        "data_root", "mask_root", "ldm_config", "ldm_ckpt",
        "parent_descriptor_ckpt", "descriptor_kill_ckpt",
        "descriptor_audit_summary",
    ):
        value = getattr(cli, name)
        if value is not None:
            saved[name] = value
    saved["num_workers"] = cli.num_workers
    saved["method"] = METHOD
    required = (
        "data_root", "mask_root", "ldm_config", "ldm_ckpt",
        "parent_descriptor_ckpt", "descriptor_kill_ckpt",
        "descriptor_audit_summary", "seed", "t_enc", "candidate_chunk",
        "fg_thr", "closure_epsilon_px", "integration_steps", "velocity_limit",
        "graph_mode",
    )
    missing = [name for name in required if name not in saved]
    if missing:
        raise RuntimeError(f"checkpoint options are missing: {missing}")
    opt = SimpleNamespace(**saved)
    seed_everything(opt.seed)

    loader = Data.DataLoader(
        XCATGraphSequenceDataset(opt.data_root, "val", flip=False),
        batch_size=1, shuffle=False, num_workers=opt.num_workers,
        collate_fn=collate_sequences,
    )
    ldm = load_ldm(opt.ldm_config, opt.ldm_ckpt)
    freeze(ldm)
    stack = FrozenDescriptorStack(
        ldm, opt.parent_descriptor_ckpt, opt.descriptor_kill_ckpt,
        opt.descriptor_audit_summary, opt.descriptor_method,
        torch.device("cuda"),
    )
    base = LDMMorph(256, 384, 640, 896, use_ldm=True, use_motion_film=False)
    backbone = CorrespondenceConditionedLDMMorph(base, METHOD, pair_score_channels=256)
    model = CorrespondenceConditionedDiffeomorphic(
        backbone, opt.integration_steps, opt.velocity_limit
    ).cuda()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    transform = SpatialTransform().cuda().eval()
    freeze(transform)

    step = int(checkpoint.get("step", -1))
    on_summary, on_rows = validate(opt, model, stack, transform, loader, step)

    geometry = model.backbone.finest_fusion.semantic_attention.geometry_embedding
    handle = geometry.register_forward_hook(lambda _module, _inputs, output: torch.zeros_like(output))
    try:
        off_summary, off_rows = validate(opt, model, stack, transform, loader, step)
    finally:
        handle.remove()

    assert_paired(on_rows, off_rows)
    if abs(float(off_summary["geometry_embedding_norm"])) > 1e-12:
        raise RuntimeError("geometry-OFF forward did not produce zero geometry message")
    if float(on_summary["geometry_embedding_norm"]) <= 0.0:
        raise RuntimeError("geometry-ON checkpoint has no active geometry message")

    save = Path(cli.save_dir)
    save.mkdir(parents=True, exist_ok=True)
    paired = []
    for on, off in zip(on_rows, off_rows):
        paired.append({
            "patient": on["patient"], "slice_id": on["slice_id"], "phase": on["phase"],
            "heart_centroid_px_before": on["heart_centroid_px_before"],
            "on": on, "off": off, "off_minus_on": numeric_delta(on, off),
        })
    result = {
        "version": VERSION,
        "checkpoint": str(Path(cli.checkpoint).resolve()),
        "checkpoint_sha256": sha256(cli.checkpoint),
        "checkpoint_step": step,
        "method": METHOD,
        "pairs": len(on_rows),
        "geometry_on": on_summary,
        "geometry_off": off_summary,
        "off_minus_on": numeric_delta(on_summary, off_summary),
        "primary_interpretation": {
            "large_positive_off_minus_on_heart_dice": "current geometry message directly harms deformation",
            "near_zero_off_minus_on_heart_dice": "shared optimization trajectory is the dominant explanation",
        },
        "pair_identity_exact": True,
        "patient4_read": False,
        "per_pair": paired,
    }
    (save / "geometry_on_off_summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "checkpoint_step": step,
        "on_heart_dice": on_summary["heart_dice"],
        "off_heart_dice": off_summary["heart_dice"],
        "off_minus_on_heart_dice": result["off_minus_on"]["heart_dice"],
        "on_large_heart_dice": on_summary["large_motion_heart_dice"],
        "off_large_heart_dice": off_summary["large_motion_heart_dice"],
        "off_minus_on_large_heart_dice": result["off_minus_on"]["large_motion_heart_dice"],
        "on_geometry_norm": on_summary["geometry_embedding_norm"],
        "off_geometry_norm": off_summary["geometry_embedding_norm"],
    }, indent=2))


if __name__ == "__main__":
    main()
