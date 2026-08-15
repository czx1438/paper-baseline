#!/usr/bin/env python3
"""Evaluate aligned V2, V3-ON, and V3-OFF checkpoint trajectories."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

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


VERSION = "XCATV2V3GeometryTrajectoryAuditV1.0"
V2_METHOD = "v2_swin_context_r1"
V3_METHOD = "v3_explicit_attention_geometry"


def options():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2_dir", required=True)
    parser.add_argument("--v3_dir", required=True)
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--steps", nargs="+", type=int, default=(500, 1000, 1500))
    parser.add_argument("--v3_1250_checkpoint")
    parser.add_argument("--v2_1250_checkpoint")
    parser.add_argument("--data_root")
    parser.add_argument("--mask_root")
    parser.add_argument("--ldm_config")
    parser.add_argument("--ldm_ckpt")
    parser.add_argument("--parent_descriptor_ckpt")
    parser.add_argument("--descriptor_kill_ckpt")
    parser.add_argument("--descriptor_audit_summary")
    parser.add_argument("--num_workers", type=int, default=0)
    return parser.parse_args()


def checkpoint_path(root, step):
    return Path(root) / f"step_{step:06d}.pth"


def resolved_options(checkpoint, cli, method):
    saved = dict(checkpoint.get("options", {}))
    for name in (
        "data_root", "mask_root", "ldm_config", "ldm_ckpt",
        "parent_descriptor_ckpt", "descriptor_kill_ckpt",
        "descriptor_audit_summary",
    ):
        override = getattr(cli, name)
        if override is not None:
            saved[name] = override
    saved["method"] = method
    saved["num_workers"] = cli.num_workers
    required = (
        "data_root", "mask_root", "ldm_config", "ldm_ckpt",
        "parent_descriptor_ckpt", "descriptor_kill_ckpt",
        "descriptor_audit_summary", "descriptor_method", "seed", "t_enc",
        "candidate_chunk", "fg_thr", "closure_epsilon_px",
        "integration_steps", "velocity_limit", "graph_mode",
    )
    missing = [name for name in required if name not in saved]
    if missing:
        raise RuntimeError(f"checkpoint options are missing: {missing}")
    return SimpleNamespace(**saved)


def build_model(method, opt, state):
    base = LDMMorph(256, 384, 640, 896, use_ldm=True, use_motion_film=False)
    backbone = CorrespondenceConditionedLDMMorph(base, method, pair_score_channels=256)
    model = CorrespondenceConditionedDiffeomorphic(
        backbone, opt.integration_steps, opt.velocity_limit
    ).cuda()
    if method == V2_METHOD:
        incompatible = model.load_state_dict(state, strict=False)
        allowed_missing = {
            "backbone.backbone.lwca1.semantic_attention.geometry_embedding.0.weight",
            "backbone.backbone.lwca1.semantic_attention.geometry_embedding.0.bias",
            "backbone.backbone.lwca1.semantic_attention.geometry_embedding.2.weight",
            "backbone.backbone.lwca1.semantic_attention.geometry_embedding.2.bias",
        }
        if set(incompatible.missing_keys) != allowed_missing or incompatible.unexpected_keys:
            raise RuntimeError(
                "V2 checkpoint compatibility failure: "
                f"missing={incompatible.missing_keys}, "
                f"unexpected={incompatible.unexpected_keys}"
            )
        print("[Checkpoint] V2 common parameters loaded exactly", flush=True)
    else:
        model.load_state_dict(state, strict=True)
    return model.eval()


def assert_rows(reference, candidate, label):
    if len(reference) != 171 or len(candidate) != 171:
        raise RuntimeError(f"{label}: expected 171 rows, got {len(reference)} and {len(candidate)}")
    keys = ("patient", "slice_id", "phase")
    fixed_fields = (
        "heart_dice_before", "heart_assd_px_before", "heart_hd95_px_before",
        "heart_centroid_px_before", "foreground_ncc_before", "foreground_mse_before",
    )
    for index, (left, right) in enumerate(zip(reference, candidate)):
        if tuple(left[k] for k in keys) != tuple(right[k] for k in keys):
            raise RuntimeError(f"{label}: pair mismatch at row {index}")
        for field in fixed_fields:
            if left[field] != right[field]:
                raise RuntimeError(f"{label}: input metric mismatch at row {index}: {field}")


def deltas(left, right):
    result = {}
    for key in sorted(set(left) & set(right)):
        if isinstance(left[key], (int, float)) and isinstance(right[key], (int, float)):
            result[key] = float(right[key]) - float(left[key])
    return result


def main():
    cli = options()
    available = []
    missing = []
    for step in cli.steps:
        v2 = checkpoint_path(cli.v2_dir, step)
        v3 = checkpoint_path(cli.v3_dir, step)
        if v2.is_file() and v3.is_file():
            available.append((step, v2, v3))
        else:
            missing.append({
                "step": step,
                "v2_checkpoint": str(v2),
                "v2_exists": v2.is_file(),
                "v3_checkpoint": str(v3),
                "v3_exists": v3.is_file(),
            })
    if not available:
        raise RuntimeError("no step has both V2 and V3 checkpoints")

    first = torch.load(str(available[0][1]), map_location="cpu")
    first_opt = resolved_options(first, cli, V2_METHOD)
    seed_everything(first_opt.seed)
    loader = Data.DataLoader(
        XCATGraphSequenceDataset(first_opt.data_root, "val", flip=False),
        batch_size=1, shuffle=False, num_workers=cli.num_workers,
        collate_fn=collate_sequences,
    )
    ldm = load_ldm(first_opt.ldm_config, first_opt.ldm_ckpt)
    freeze(ldm)
    stack = FrozenDescriptorStack(
        ldm, first_opt.parent_descriptor_ckpt, first_opt.descriptor_kill_ckpt,
        first_opt.descriptor_audit_summary, first_opt.descriptor_method,
        torch.device("cuda"),
    )
    transform = SpatialTransform().cuda().eval()
    freeze(transform)

    trajectory = []
    for step, v2_path, v3_path in available:
        print(f"[Trajectory] step={step} V2 validation starting", flush=True)
        v2_ckpt = torch.load(str(v2_path), map_location="cpu")
        if v2_ckpt.get("method") != V2_METHOD:
            raise RuntimeError(f"{v2_path} method={v2_ckpt.get('method')}, expected {V2_METHOD}")
        v2_opt = resolved_options(v2_ckpt, cli, V2_METHOD)
        v2_model = build_model(V2_METHOD, v2_opt, v2_ckpt["model_state_dict"])
        v2_summary, v2_rows = validate(v2_opt, v2_model, stack, transform, loader, step)
        del v2_model, v2_ckpt
        torch.cuda.empty_cache()

        print(f"[Trajectory] step={step} V3-ON validation starting", flush=True)
        v3_ckpt = torch.load(str(v3_path), map_location="cpu")
        if v3_ckpt.get("method") != V3_METHOD:
            raise RuntimeError(f"{v3_path} method={v3_ckpt.get('method')}, expected {V3_METHOD}")
        v3_opt = resolved_options(v3_ckpt, cli, V3_METHOD)
        v3_model = build_model(V3_METHOD, v3_opt, v3_ckpt["model_state_dict"])
        v3_on, v3_on_rows = validate(v3_opt, v3_model, stack, transform, loader, step)

        print(f"[Trajectory] step={step} V3-OFF validation starting", flush=True)
        geometry = v3_model.backbone.finest_fusion.semantic_attention.geometry_embedding
        handle = geometry.register_forward_hook(
            lambda _module, _inputs, output: torch.zeros_like(output)
        )
        try:
            v3_off, v3_off_rows = validate(v3_opt, v3_model, stack, transform, loader, step)
        finally:
            handle.remove()
        del v3_model, v3_ckpt
        torch.cuda.empty_cache()

        assert_rows(v2_rows, v3_on_rows, f"step {step} V2/V3-ON")
        assert_rows(v2_rows, v3_off_rows, f"step {step} V2/V3-OFF")
        if abs(float(v3_off["geometry_embedding_norm"])) > 1e-12:
            raise RuntimeError(f"step {step}: V3-OFF geometry message is not zero")

        row = {
            "step": step,
            "v2_checkpoint": str(v2_path.resolve()),
            "v2_checkpoint_sha256": sha256(str(v2_path)),
            "v3_checkpoint": str(v3_path.resolve()),
            "v3_checkpoint_sha256": sha256(str(v3_path)),
            "v2": v2_summary,
            "v3_on": v3_on,
            "v3_off": v3_off,
            "v3_off_minus_on": deltas(v3_on, v3_off),
            "v3_off_minus_v2": deltas(v2_summary, v3_off),
            "v3_on_minus_v2": deltas(v2_summary, v3_on),
            "pair_identity_exact": True,
        }
        trajectory.append(row)
        print(json.dumps({
            "step": step,
            "v2_heart_dice": v2_summary["heart_dice"],
            "v3_on_heart_dice": v3_on["heart_dice"],
            "v3_off_heart_dice": v3_off["heart_dice"],
            "v3_off_minus_v2": row["v3_off_minus_v2"]["heart_dice"],
            "v3_off_minus_on": row["v3_off_minus_on"]["heart_dice"],
        }, indent=2), flush=True)

    special_v3 = Path(cli.v3_1250_checkpoint) if cli.v3_1250_checkpoint else None
    if special_v3 is not None and special_v3.is_file():
        step = 1250
        print("[Trajectory] step=1250 V3 best checkpoint validation starting", flush=True)
        v3_ckpt = torch.load(str(special_v3), map_location="cpu")
        if int(v3_ckpt.get("step", -1)) != step:
            raise RuntimeError(
                f"{special_v3} stores step={v3_ckpt.get('step')}, expected 1250"
            )
        if v3_ckpt.get("method") != V3_METHOD:
            raise RuntimeError(
                f"{special_v3} method={v3_ckpt.get('method')}, expected {V3_METHOD}"
            )
        v3_opt = resolved_options(v3_ckpt, cli, V3_METHOD)
        v3_model = build_model(V3_METHOD, v3_opt, v3_ckpt["model_state_dict"])
        v3_on, v3_on_rows = validate(v3_opt, v3_model, stack, transform, loader, step)

        print("[Trajectory] step=1250 V3-OFF validation starting", flush=True)
        geometry = v3_model.backbone.finest_fusion.semantic_attention.geometry_embedding
        handle = geometry.register_forward_hook(
            lambda _module, _inputs, output: torch.zeros_like(output)
        )
        try:
            v3_off, v3_off_rows = validate(v3_opt, v3_model, stack, transform, loader, step)
        finally:
            handle.remove()
        del v3_model, v3_ckpt
        torch.cuda.empty_cache()
        assert_rows(v3_on_rows, v3_off_rows, "step 1250 V3-ON/V3-OFF")
        if abs(float(v3_off["geometry_embedding_norm"])) > 1e-12:
            raise RuntimeError("step 1250: V3-OFF geometry message is not zero")

        v2_summary = None
        v2_rows = None
        v2_path = Path(cli.v2_1250_checkpoint) if cli.v2_1250_checkpoint else None
        v2_sha = None
        if v2_path is not None and v2_path.is_file():
            candidate = torch.load(str(v2_path), map_location="cpu")
            if int(candidate.get("step", -1)) == step:
                if candidate.get("method") != V2_METHOD:
                    raise RuntimeError(
                        f"{v2_path} method={candidate.get('method')}, expected {V2_METHOD}"
                    )
                print("[Trajectory] step=1250 V2 best checkpoint validation starting", flush=True)
                v2_opt = resolved_options(candidate, cli, V2_METHOD)
                v2_model = build_model(V2_METHOD, v2_opt, candidate["model_state_dict"])
                v2_summary, v2_rows = validate(
                    v2_opt, v2_model, stack, transform, loader, step
                )
                del v2_model
                torch.cuda.empty_cache()
                assert_rows(v2_rows, v3_on_rows, "step 1250 V2/V3-ON")
                v2_sha = sha256(str(v2_path))
            else:
                print(
                    f"[Trajectory] V2 best checkpoint stores step={candidate.get('step')}; "
                    "1250 V2 comparison remains unavailable",
                    flush=True,
                )
            del candidate

        row = {
            "step": step,
            "checkpoint_kind": "best_val_heart_verified_internal_step",
            "v2_available": v2_summary is not None,
            "v2_checkpoint": str(v2_path.resolve()) if v2_summary is not None else None,
            "v2_checkpoint_sha256": v2_sha,
            "v3_checkpoint": str(special_v3.resolve()),
            "v3_checkpoint_sha256": sha256(str(special_v3)),
            "v2": v2_summary,
            "v3_on": v3_on,
            "v3_off": v3_off,
            "v3_off_minus_on": deltas(v3_on, v3_off),
            "v3_off_minus_v2": deltas(v2_summary, v3_off) if v2_summary else None,
            "v3_on_minus_v2": deltas(v2_summary, v3_on) if v2_summary else None,
            "pair_identity_exact": True,
        }
        trajectory.append(row)
        trajectory.sort(key=lambda item: item["step"])
        print(json.dumps({
            "step": step,
            "v2_heart_dice": v2_summary["heart_dice"] if v2_summary else None,
            "v3_on_heart_dice": v3_on["heart_dice"],
            "v3_off_heart_dice": v3_off["heart_dice"],
            "v3_off_minus_v2": (
                row["v3_off_minus_v2"]["heart_dice"] if v2_summary else None
            ),
            "v3_off_minus_on": row["v3_off_minus_on"]["heart_dice"],
        }, indent=2), flush=True)

    result = {
        "version": VERSION,
        "requested_steps": cli.steps,
        "evaluated_steps": [row["step"] for row in trajectory],
        "missing_steps": missing,
        "pairs_per_forward": 171,
        "trajectory": trajectory,
        "comparison_contract": {
            "v3_off_minus_v2": "isolates accumulated shared-parameter trajectory difference at the same step",
            "v3_off_minus_on": "isolates the instantaneous geometry-message effect at the same V3 checkpoint",
            "missing_checkpoint_policy": "report unavailable; never substitute a neighboring step",
        },
        "patient4_read": False,
    }
    save = Path(cli.save_dir)
    save.mkdir(parents=True, exist_ok=True)
    output = save / "v2_v3_geometry_trajectory_summary.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[Complete] {output}", flush=True)


if __name__ == "__main__":
    main()
