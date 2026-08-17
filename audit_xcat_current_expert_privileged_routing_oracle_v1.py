#!/usr/bin/env python3
"""Privileged routing ceiling for the CURRENT trained K=4 expert basis.

Scientific question
-------------------
The trained spatial router is functionally useful, but the final Heart Dice still
nearly ties Anchor-Strong. Is the remaining ceiling caused mainly by the learned
router failing to choose the current experts optimally, or by the current expert
basis itself not containing sufficiently good local corrections?

This audit freezes the entire trained V1@5000 model. For each patient2 validation
pair it replaces ONLY the learned 16x16x4 routing logits with privileged, per-pair
optimizable logits. Ground-truth Heart masks are used only in this offline oracle
optimization and judging. Experts, correction head, Base, descriptor, V2 backbone,
and SVF integrator are never updated.

The result is a best-found CONDITIONAL ceiling of the current expert basis under
privileged spatial routing. It is not a theoretical upper bound for future expert
architectures and is not deployable on SEY.
"""
from __future__ import annotations

import argparse
import csv
import inspect
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
import torch.utils.data as Data

from xcat_current_expert_privileged_routing_oracle_common_v1 import (
    logits_from_probs,
    probs_from_logits,
    routing_stats,
    soft_dice,
)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import train_xcat_anchor_dose_shuffle_v1 as anchor_train
import train_xcat_spatial_adaptive_preserve_correct_v1 as train_v1

from sey_allpairs_symmetric_common_v1 import field_rms_px
from train_xcat_phase_graph_registration_v1 import masked_similarity, oob_ratio
from utils.utils import SpatialTransform
from xcat_anatomy_metrics_v1 import anatomy_metrics, warp_binary_mask
from xcat_cc_lwca_common_v1 import stable_seed
from xcat_geometry_descriptor_common_v1 import (
    LOCKED_TEST_PATIENTS,
    VAL_PATIENTS,
    assert_split,
    sha256,
)
from xcat_phase_graph_common_v1 import (
    SPLITS,
    XCATGraphSequenceDataset,
    collate_sequences,
    load_mask,
)
from xcat_registration_runtime_v1 import (
    body_mask,
    jacobian_values,
    load_ldm,
    masked_mse,
    ncc_loss,
    seed_everything,
)

EXPERIMENT_VERSION = "XCATCurrentExpertPrivilegedRoutingOracleV1.0"
METHOD = "v2_swin_context_r1"


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--data_root", default="./xcat_data")
    p.add_argument("--mask_root", default="./ldm/data/coronal_slice_npz")
    p.add_argument("--ldm_config", required=True)
    p.add_argument("--ldm_ckpt", required=True)
    p.add_argument("--parent_descriptor_ckpt", required=True)
    p.add_argument("--descriptor_kill_ckpt", required=True)
    p.add_argument("--descriptor_audit_summary", required=True)
    p.add_argument("--initial_checkpoint", required=True)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--require_step", type=int, default=5000)
    p.add_argument("--opt_steps", type=int, default=80)
    p.add_argument("--router_lr", type=float, default=0.15)
    p.add_argument("--random_restarts", type=int, default=2)
    p.add_argument("--random_logit_std", type=float, default=1.0)
    p.add_argument("--grad_clip", type=float, default=5.0)
    p.add_argument("--topology_neg_tolerance", type=float, default=1e-7)
    p.add_argument("--bootstrap_reps", type=int, default=5000)
    p.add_argument("--bootstrap_seed", type=int, default=20260816)
    p.add_argument("--replay_tolerance", type=float, default=2e-6)
    return p.parse_args()


def module_paths() -> Dict[str, str]:
    import TransModels.XCATSpatialAdaptivePreserveCorrectV1 as model_module
    import xcat_registration_runtime_v1 as runtime

    modules = {
        "audit": sys.modules[__name__],
        "train_xcat_anchor_dose_shuffle_v1": anchor_train,
        "train_xcat_spatial_adaptive_preserve_correct_v1": train_v1,
        "TransModels.XCATSpatialAdaptivePreserveCorrectV1": model_module,
        "xcat_registration_runtime_v1": runtime,
    }
    return {name: str(Path(inspect.getfile(mod)).resolve()) for name, mod in modules.items()}


def _checkpoint_opt(payload: Mapping[str, object], args) -> SimpleNamespace:
    raw = dict(payload.get("options", {}))
    required = (
        "method", "graph_mode", "t_enc", "candidate_chunk", "fg_thr",
        "integration_steps", "velocity_limit", "correction_channels",
        "expert_count", "router_hidden", "router_cell_size_px", "seed",
        "descriptor_method",
    )
    missing = [k for k in required if k not in raw]
    if missing:
        raise RuntimeError(f"checkpoint options missing: {missing}")
    raw.update({
        "data_root": args.data_root,
        "mask_root": args.mask_root,
        "ldm_config": args.ldm_config,
        "ldm_ckpt": args.ldm_ckpt,
        "parent_descriptor_ckpt": args.parent_descriptor_ckpt,
        "descriptor_kill_ckpt": args.descriptor_kill_ckpt,
        "descriptor_audit_summary": args.descriptor_audit_summary,
        "initial_checkpoint": args.initial_checkpoint,
        "num_workers": args.num_workers,
    })
    return SimpleNamespace(**raw)


def verify_checkpoint(payload, opt, args) -> Dict[str, object]:
    if payload.get("version") != train_v1.EXPERIMENT_VERSION:
        raise RuntimeError(
            f"checkpoint version mismatch: {payload.get('version')} != {train_v1.EXPERIMENT_VERSION}"
        )
    if payload.get("method") != METHOD or opt.method != METHOD:
        raise RuntimeError("oracle is locked to v2_swin_context_r1")
    if int(payload.get("step", -1)) != int(args.require_step):
        raise RuntimeError(
            f"checkpoint step {payload.get('step')} != required {args.require_step}"
        )
    if opt.descriptor_method != "continued_control":
        raise RuntimeError("oracle is locked to continued_control descriptor")
    if int(opt.expert_count) != 4 or int(opt.router_cell_size_px) != 32:
        raise RuntimeError("oracle is locked to trained K=4, 32px routing architecture")
    checks = (
        ("ldm_sha256", args.ldm_ckpt),
        ("parent_descriptor_sha256", args.parent_descriptor_ckpt),
        ("descriptor_kill_sha256", args.descriptor_kill_ckpt),
        ("initial_checkpoint_sha256", args.initial_checkpoint),
    )
    for field, path in checks:
        expected = payload.get(field)
        actual = sha256(path)
        if expected != actual:
            raise RuntimeError(f"checkpoint provenance mismatch {field}: {expected} != {actual}")
    if payload.get("split") != {k: list(v) for k, v in SPLITS.items()}:
        raise RuntimeError("checkpoint split contract differs from current split")
    return {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_sha256": sha256(args.checkpoint),
        "step": int(payload["step"]),
        "training_validation": payload.get("validation"),
        "expert_count": int(opt.expert_count),
        "router_cell_size_px": int(opt.router_cell_size_px),
        "seed": int(opt.seed),
    }


def mask_tensor(mask, device) -> torch.Tensor:
    value = torch.from_numpy(np.asarray(mask, np.float32)).to(device)
    return value.unsqueeze(0).unsqueeze(0)


def _float_mean(rows: Sequence[Mapping[str, object]], key: str) -> float:
    values = [float(r[key]) for r in rows if key in r and np.isfinite(float(r[key]))]
    return float(np.mean(values)) if values else float("nan")


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields, seen = [], set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _cluster_bootstrap_gain(
    rows: Sequence[Mapping[str, object]], metric_gain_key: str, reps: int, seed: int
) -> Dict[str, object]:
    clusters: Dict[Tuple[int, int], List[float]] = {}
    vals = []
    for row in rows:
        value = float(row[metric_gain_key])
        if not np.isfinite(value):
            continue
        key = (int(row["patient"]), int(row["slice_id"]))
        clusters.setdefault(key, []).append(value)
        vals.append(value)
    if not vals:
        return {"estimate": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan"), "pairs": 0, "clusters": 0}
    keys = sorted(clusters)
    rng = np.random.default_rng(int(seed))
    boot = np.empty(int(reps), np.float64)
    for i in range(int(reps)):
        sampled = rng.integers(0, len(keys), size=len(keys))
        values = []
        for idx in sampled:
            values.extend(clusters[keys[int(idx)]])
        boot[i] = float(np.mean(values))
    arr = np.asarray(vals, np.float64)
    return {
        "estimate": float(arr.mean()),
        "ci95_low": float(np.quantile(boot, 0.025)),
        "ci95_high": float(np.quantile(boot, 0.975)),
        "pairs": int(arr.size),
        "clusters": int(len(keys)),
        "pair_positive_fraction": float((arr > 1e-8).mean()),
        "median": float(np.median(arr)),
        "q25": float(np.quantile(arr, 0.25)),
        "q75": float(np.quantile(arr, 0.75)),
    }


class FrozenExpertExtractor:
    """Capture the exact decoder feature from one learned-model forward."""

    def __init__(self, model):
        self.model = model
        self._decoder = None
        self._hook = model.adaptive_correction.register_forward_pre_hook(self._capture)

    def close(self):
        self._hook.remove()

    def _capture(self, module, inputs):
        del module
        if len(inputs) != 1:
            raise RuntimeError("adaptive_correction pre-hook expected one input")
        self._decoder = inputs[0]

    @torch.no_grad()
    def forward_pair(self, opt, stack, transform, moving, fixed, noise_seed, shuffle_seed):
        self._decoder = None
        output, cost_audit, encoder_audit, correspondence = anchor_train.forward_pair(
            opt, self.model, stack, transform, moving, fixed,
            noise_seed, shuffle_seed, return_correspondence=True,
        )
        decoder = self._decoder
        self._decoder = None
        if decoder is None:
            raise RuntimeError("failed to capture decoder feature")

        op = self.model.adaptive_correction
        correction_repr = op.correction_stem(decoder)
        expert_outputs = torch.stack(
            [expert(correction_repr) for expert in op.experts], dim=1
        )  # [B,K,C,H,W]
        return {
            "learned": output,
            "decoder": decoder.detach(),
            "correction_repr": correction_repr.detach(),
            "expert_outputs": expert_outputs.detach(),
            "learned_probs_low": output["router_probs_low"].detach(),
            "base_velocity": output["base_velocity"].detach(),
            "base_displacement": output["base_displacement"].detach(),
            "correspondence": correspondence,
            "cost_audit": cost_audit,
            "encoder_audit": encoder_audit,
        }


def compose_from_logits(model, expert_outputs, base_velocity, logits_low):
    op = model.adaptive_correction
    h, w = expert_outputs.shape[-2:]
    probs_low, probs = probs_from_logits(logits_low, h, w)
    mixed = (probs[:, :, None] * expert_outputs).sum(dim=1)
    mixed = op.post_mix_act(mixed)
    correction_control = op.correction_flow_head(mixed)
    correction_velocity = model._bounded_residual_velocity(base_velocity, correction_control)
    final_velocity = base_velocity + correction_velocity
    displacement = model.integrator(final_velocity)
    return {
        "probs_low": probs_low,
        "probs_high": probs,
        "mixed": mixed,
        "correction_control": correction_control,
        "correction_velocity": correction_velocity,
        "velocity": final_velocity,
        "displacement": displacement,
    }


def _initializations(learned_probs_low, random_restarts: int, random_std: float, seed: int):
    learned_logits = logits_from_probs(learned_probs_low.detach())
    inits = [("learned", learned_logits.clone()), ("uniform", torch.zeros_like(learned_logits))]
    rng = np.random.default_rng(int(seed))
    for idx in range(int(random_restarts)):
        noise = torch.from_numpy(
            rng.normal(0.0, float(random_std), size=tuple(learned_logits.shape)).astype(np.float32)
        ).to(device=learned_logits.device, dtype=learned_logits.dtype)
        if idx % 2 == 0:
            inits.append((f"random_around_learned_{idx}", learned_logits + noise))
        else:
            inits.append((f"random_from_uniform_{idx}", noise))
    return inits


def optimize_privileged_routing(
    model,
    expert_outputs,
    base_velocity,
    learned_probs_low,
    moving_heart_t,
    fixed_heart_t,
    transform,
    steps: int,
    lr: float,
    random_restarts: int,
    random_logit_std: float,
    grad_clip: float,
    seed: int,
):
    candidates = []
    for restart_id, (restart_name, init) in enumerate(
        _initializations(learned_probs_low, random_restarts, random_logit_std, seed)
    ):
        logits = init.detach().clone().requires_grad_(True)
        optimizer = torch.optim.Adam([logits], lr=float(lr))
        best_soft = -float("inf")
        first_soft = None
        best_logits = logits.detach().clone()
        best_step = 0

        for step in range(int(steps) + 1):
            optimizer.zero_grad(set_to_none=True)
            composed = compose_from_logits(model, expert_outputs, base_velocity, logits)
            _, warped_soft = transform(
                moving_heart_t, composed["displacement"].permute(0, 2, 3, 1)
            )
            score = soft_dice(warped_soft, fixed_heart_t)
            value = float(score.detach())
            if not np.isfinite(value):
                raise RuntimeError(f"non-finite soft Dice at restart={restart_name}, step={step}")
            if first_soft is None:
                first_soft = value
            if value > best_soft:
                best_soft = value
                best_logits = logits.detach().clone()
                best_step = int(step)
            if step == int(steps):
                break
            (1.0 - score).backward()
            if logits.grad is None or not torch.isfinite(logits.grad).all():
                raise RuntimeError(f"non-finite routing gradient at restart={restart_name}, step={step}")
            torch.nn.utils.clip_grad_norm_([logits], max_norm=float(grad_clip))
            optimizer.step()

        with torch.no_grad():
            final = compose_from_logits(model, expert_outputs, base_velocity, best_logits)
            low_stats = routing_stats(final["probs_low"])
            high_stats = routing_stats(final["probs_high"])
        candidates.append({
            "restart_id": int(restart_id),
            "restart_name": restart_name,
            "first_soft_dice": float(first_soft),
            "best_soft_dice": float(best_soft),
            "best_step": int(best_step),
            "logits_low": best_logits.detach(),
            "probs_low": final["probs_low"].detach(),
            "probs_high": final["probs_high"].detach(),
            "velocity": final["velocity"].detach(),
            "displacement": final["displacement"].detach(),
            "correction_velocity": final["correction_velocity"].detach(),
            "router_usage": low_stats["usage"],
            "router_entropy": low_stats["entropy"],
            "router_max_probability": low_stats["max_probability"],
            "router_spatial_std": low_stats["spatial_std"],
            "router_tv": low_stats["tv"],
            "effective_router_usage": high_stats["usage"],
            "effective_router_entropy": high_stats["entropy"],
            "effective_router_max_probability": high_stats["max_probability"],
            "effective_router_spatial_std": high_stats["spatial_std"],
            "effective_router_tv": high_stats["tv"],
        })
    return candidates


def evaluate_field(
    opt,
    displacement,
    velocity,
    correction_velocity,
    moving,
    fixed,
    moving_masks,
    fixed_masks,
    transform,
    correspondence,
):
    with torch.no_grad():
        _, warped = transform(moving, displacement.permute(0, 2, 3, 1))
        foreground = body_mask(fixed, opt.fg_thr)
        negative, folds, minimum = jacobian_values(displacement)[0]
        anchor = anchor_train.anchor_loss_native(displacement, correspondence, foreground)
        row = {
            "foreground_ncc": float(1 - ncc_loss(fixed, warped, mask=foreground).item()),
            "foreground_mse": float(masked_mse(warped, fixed, foreground).item()),
            "neg_ratio": float(negative),
            "folds": float(folds),
            "min_jac": float(minimum),
            "oob_ratio": float(oob_ratio(displacement)),
            "anchor_epe_px": float(anchor["loss"]),
            "velocity_rms_px": float(field_rms_px(velocity)),
            "correction_velocity_rms_px": float(field_rms_px(correction_velocity)),
        }
        for organ in ("heart", "liver"):
            warped_mask = warp_binary_mask(moving_masks[organ], displacement, transform)
            metrics = anatomy_metrics(warped_mask, fixed_masks[organ])
            row.update({f"{organ}_{k}": float(v) for k, v in metrics.items()})
            ncc, mse = masked_similarity(fixed, warped, fixed_masks[organ])
            row[f"{organ}_ncc"] = float(ncc)
            row[f"{organ}_mse"] = float(mse)
        return row


def summarize_rows(rows: Sequence[Mapping[str, object]]) -> Dict[str, object]:
    keys = (
        "foreground_ncc", "foreground_mse", "neg_ratio", "folds", "min_jac",
        "oob_ratio", "anchor_epe_px", "velocity_rms_px", "correction_velocity_rms_px",
        "heart_dice", "heart_assd_px", "heart_hd95_px", "heart_centroid_px",
        "heart_ncc", "heart_mse", "liver_dice", "liver_assd_px", "liver_hd95_px",
        "liver_centroid_px", "liver_ncc", "liver_mse",
    )
    out = {"pairs": len(rows)}
    for key in keys:
        out[key] = _float_mean(rows, key)
    return out


def main():
    args = options()
    if args.opt_steps < 1 or args.random_restarts < 0:
        raise RuntimeError("invalid optimization protocol")
    if args.bootstrap_reps < 1000:
        raise RuntimeError("bootstrap_reps must be >=1000 for formal audit")
    if tuple(LOCKED_TEST_PATIENTS) != (4,):
        raise RuntimeError("patient4 lock contract changed")
    assert_split(VAL_PATIENTS, "val")

    paths = module_paths()
    print("[Runtime module paths]", json.dumps(paths, indent=2))

    payload = torch.load(args.checkpoint, map_location="cpu")
    opt = _checkpoint_opt(payload, args)
    provenance = verify_checkpoint(payload, opt, args)
    training_validation = payload.get("validation") or {}
    large_threshold = float(training_validation.get("large_motion_threshold_centroid_px", float("nan")))
    if not np.isfinite(large_threshold):
        raise RuntimeError("checkpoint validation lacks fixed large-motion threshold")

    seed_everything(int(opt.seed))
    loader = Data.DataLoader(
        XCATGraphSequenceDataset(opt.data_root, "val", flip=False),
        batch_size=1,
        shuffle=False,
        num_workers=opt.num_workers,
        collate_fn=collate_sequences,
    )

    ldm = load_ldm(opt.ldm_config, opt.ldm_ckpt)
    anchor_train.freeze(ldm)
    stack = anchor_train.FrozenDescriptorStack(
        ldm,
        opt.parent_descriptor_ckpt,
        opt.descriptor_kill_ckpt,
        opt.descriptor_audit_summary,
        opt.descriptor_method,
        torch.device("cuda"),
    )
    model = train_v1.make_model(opt, stack).cuda()
    result = model.load_state_dict(payload["model_state_dict"], strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"strict checkpoint load unexpectedly non-empty: {result}")
    model.eval()
    anchor_train.freeze(model)

    transform = SpatialTransform().cuda().eval()
    anchor_train.freeze(transform)
    extractor = FrozenExpertExtractor(model)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "summary.json").exists():
        raise RuntimeError(f"refuse to overwrite completed oracle: {output_dir}")

    protocol = {
        "version": EXPERIMENT_VERSION,
        "scientific_question": (
            "With Base/backbone/current K=4 expert basis/correction head frozen, how much Heart Dice "
            "headroom remains if a privileged per-pair 16x16x4 spatial router is optimized using GT Heart masks?"
        ),
        "checkpoint": provenance,
        "optimization": {
            "optimized_variable": "per-pair low-resolution router logits [1,4,16,16] only",
            "objective": "1 - differentiable soft Heart Dice",
            "optimizer": "Adam",
            "steps": int(args.opt_steps),
            "lr": float(args.router_lr),
            "grad_clip": float(args.grad_clip),
            "initializations": ["learned", "uniform", f"{args.random_restarts} deterministic random restarts"],
            "random_logit_std": float(args.random_logit_std),
            "selection": "best hard Heart Dice among topology-nonworsening optimized restarts plus learned fallback",
            "topology_nonworsening": (
                "candidate neg_ratio <= that pair's learned-router neg_ratio + tolerance"
            ),
            "topology_neg_tolerance": float(args.topology_neg_tolerance),
        },
        "frozen": [
            "LDM", "descriptor", "V2 correspondence backbone", "decoder", "Base head",
            "CorrectionStem", "all four Experts", "CorrectionHead", "SVF integrator",
        ],
        "heart_mask_role": "PRIVILEGED oracle optimization + judge on patient2 only",
        "liver_mask_role": "judge only; never optimized",
        "patient4_read": False,
        "scope_guardrail": (
            "This is a best-found conditional ceiling of the CURRENT expert basis. It is not a theoretical "
            "upper bound for future expert architectures and is not a deployable mask-free router."
        ),
        "large_motion_threshold_centroid_px": large_threshold,
        "bootstrap": {
            "type": "logical-slice clustered bootstrap of per-pair oracle-minus-learned headroom",
            "clusters": "(patient,slice_id); all phases stay together",
            "reps": int(args.bootstrap_reps),
            "seed": int(args.bootstrap_seed),
            "note": "descriptive uncertainty of privileged headroom, not a held-out significance test",
        },
        "runtime_module_paths": paths,
    }
    (output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    learned_rows, safe_rows, any_rows, pair_rows, restart_rows = [], [], [], [], []
    selected_probs, learned_probs_records, keys = [], [], []
    selected_restart_names = []

    try:
        pair_counter = 0
        for images, patients, slices in loader:
            images = images.cuda().float()
            for item in range(images.shape[0]):
                patient, slice_id = int(patients[item]), int(slices[item])
                fixed = images[item:item + 1, 0]
                shape = fixed.shape[-2:]
                fixed_masks = {
                    organ: load_mask(opt.mask_root, patient, 0, slice_id, organ, shape)
                    for organ in ("heart", "liver")
                }
                fixed_heart_t = mask_tensor(fixed_masks["heart"], fixed.device)

                for phase in range(1, 10):
                    pair_counter += 1
                    moving = images[item:item + 1, phase]
                    moving_masks = {
                        organ: load_mask(opt.mask_root, patient, phase, slice_id, organ, shape)
                        for organ in ("heart", "liver")
                    }
                    moving_heart_t = mask_tensor(moving_masks["heart"], moving.device)

                    components = extractor.forward_pair(
                        opt, stack, transform, moving, fixed,
                        stable_seed("validation_noise", opt.seed, patient, slice_id, phase, 0),
                        stable_seed("validation_shuffle", opt.seed, patient, slice_id, phase, 0),
                    )
                    learned = components["learned"]
                    learned_metrics = evaluate_field(
                        opt,
                        learned["displacement"], learned["velocity"], learned["correction_velocity"],
                        moving, fixed, moving_masks, fixed_masks, transform,
                        components["correspondence"],
                    )
                    base_metrics = evaluate_field(
                        opt,
                        components["base_displacement"], components["base_velocity"],
                        torch.zeros_like(components["base_velocity"]),
                        moving, fixed, moving_masks, fixed_masks, transform,
                        components["correspondence"],
                    )
                    baseline_heart = anatomy_metrics(moving_masks["heart"], fixed_masks["heart"])
                    large_motion = bool(float(baseline_heart["centroid_px"]) >= large_threshold)

                    # Release costly descriptor-side tensors before iterative privileged routing.
                    correspondence = components["correspondence"]
                    components["correspondence"] = None
                    candidates = optimize_privileged_routing(
                        model,
                        components["expert_outputs"],
                        components["base_velocity"],
                        components["learned_probs_low"],
                        moving_heart_t,
                        fixed_heart_t,
                        transform,
                        args.opt_steps,
                        args.router_lr,
                        args.random_restarts,
                        args.random_logit_std,
                        args.grad_clip,
                        stable_seed("current_expert_oracle", opt.seed, patient, slice_id, phase),
                    )

                    learned_low_stats = routing_stats(components["learned_probs_low"])
                    learned_candidate = {
                        "restart_id": -1,
                        "restart_name": "learned_fallback",
                        "best_soft_dice": float("nan"),
                        "best_step": -1,
                        "probs_low": components["learned_probs_low"],
                        "probs_high": None,
                        "velocity": learned["velocity"],
                        "displacement": learned["displacement"],
                        "correction_velocity": learned["correction_velocity"],
                        "router_usage": learned_low_stats["usage"],
                        "router_entropy": learned_low_stats["entropy"],
                        "router_max_probability": learned_low_stats["max_probability"],
                        "router_spatial_std": learned_low_stats["spatial_std"],
                        "router_tv": learned_low_stats["tv"],
                        **learned_metrics,
                        "topology_safe": True,
                    }

                    evaluated = []
                    for cand in candidates:
                        metrics = evaluate_field(
                            opt,
                            cand["displacement"], cand["velocity"], cand["correction_velocity"],
                            moving, fixed, moving_masks, fixed_masks, transform, correspondence,
                        )
                        safe = bool(
                            np.isfinite(metrics["neg_ratio"])
                            and metrics["neg_ratio"]
                            <= learned_metrics["neg_ratio"] + float(args.topology_neg_tolerance)
                        )
                        l1 = float(
                            (cand["probs_low"] - components["learned_probs_low"]).abs().mean()
                        )
                        disp_gap = float(field_rms_px(cand["displacement"] - learned["displacement"]))
                        merged = {**cand, **metrics, "topology_safe": safe,
                                  "routing_l1_from_learned": l1,
                                  "displacement_rms_from_learned_px": disp_gap}
                        evaluated.append(merged)
                        rr = {
                            "patient": patient, "slice_id": slice_id, "phase": phase,
                            "large_motion": large_motion,
                            "restart_id": int(cand["restart_id"]),
                            "restart_name": cand["restart_name"],
                            "first_soft_dice": cand["first_soft_dice"],
                            "best_soft_dice": cand["best_soft_dice"],
                            "best_step": cand["best_step"],
                            "hard_heart_dice": metrics["heart_dice"],
                            "heart_assd_px": metrics["heart_assd_px"],
                            "heart_hd95_px": metrics["heart_hd95_px"],
                            "liver_dice": metrics["liver_dice"],
                            "neg_ratio": metrics["neg_ratio"],
                            "folds": metrics["folds"],
                            "min_jac": metrics["min_jac"],
                            "oob_ratio": metrics["oob_ratio"],
                            "topology_safe": safe,
                            "anchor_epe_px": metrics["anchor_epe_px"],
                            "routing_l1_from_learned": l1,
                            "router_entropy": float(cand["router_entropy"]),
                            "router_max_probability": float(cand["router_max_probability"]),
                            "router_spatial_std": float(cand["router_spatial_std"]),
                            "router_tv": float(cand["router_tv"]),
                            "displacement_rms_from_learned_px": disp_gap,
                        }
                        for k, value in enumerate(cand["router_usage"]):
                            rr[f"expert_usage_{k}"] = float(value)
                        restart_rows.append(rr)

                    any_candidates = [learned_candidate] + evaluated
                    best_any = max(any_candidates, key=lambda x: (float(x["heart_dice"]), -float(x["neg_ratio"])))
                    safe_optimized = [c for c in evaluated if c["topology_safe"]]
                    safe_candidates = [learned_candidate] + safe_optimized
                    best_safe = max(safe_candidates, key=lambda x: (float(x["heart_dice"]), -float(x["neg_ratio"])))

                    # Build mode rows for aggregate summaries.
                    common = {"patient": patient, "slice_id": slice_id, "phase": phase,
                              "large_motion": large_motion,
                              "heart_centroid_px_before": float(baseline_heart["centroid_px"])}
                    learned_row = {**common, **learned_metrics}
                    safe_row = {**common, **{k: v for k, v in best_safe.items() if isinstance(v, (int, float, bool, np.floating))}}
                    any_row = {**common, **{k: v for k, v in best_any.items() if isinstance(v, (int, float, bool, np.floating))}}
                    # Ensure canonical metric fields are present, including tensor-derived candidate fields.
                    for dst, src in ((safe_row, best_safe), (any_row, best_any)):
                        for key_name in (
                            "foreground_ncc", "foreground_mse", "neg_ratio", "folds", "min_jac", "oob_ratio",
                            "anchor_epe_px", "velocity_rms_px", "correction_velocity_rms_px",
                            "heart_dice", "heart_assd_px", "heart_hd95_px", "heart_centroid_px", "heart_ncc", "heart_mse",
                            "liver_dice", "liver_assd_px", "liver_hd95_px", "liver_centroid_px", "liver_ncc", "liver_mse",
                        ):
                            dst[key_name] = float(src[key_name])
                    learned_rows.append(learned_row)
                    safe_rows.append(safe_row)
                    any_rows.append(any_row)

                    gain_safe = float(best_safe["heart_dice"] - learned_metrics["heart_dice"])
                    gain_any = float(best_any["heart_dice"] - learned_metrics["heart_dice"])
                    pair_row = {
                        **common,
                        "base_heart_dice": base_metrics["heart_dice"],
                        "learned_heart_dice": learned_metrics["heart_dice"],
                        "oracle_safe_heart_dice": float(best_safe["heart_dice"]),
                        "oracle_any_heart_dice": float(best_any["heart_dice"]),
                        "oracle_safe_gain_vs_learned": gain_safe,
                        "oracle_any_gain_vs_learned": gain_any,
                        "learned_liver_dice": learned_metrics["liver_dice"],
                        "oracle_safe_liver_dice": float(best_safe["liver_dice"]),
                        "oracle_safe_liver_change": float(best_safe["liver_dice"] - learned_metrics["liver_dice"]),
                        "learned_foreground_ncc": learned_metrics["foreground_ncc"],
                        "oracle_safe_foreground_ncc": float(best_safe["foreground_ncc"]),
                        "oracle_safe_foreground_ncc_change": float(best_safe["foreground_ncc"] - learned_metrics["foreground_ncc"]),
                        "learned_neg_ratio": learned_metrics["neg_ratio"],
                        "oracle_safe_neg_ratio": float(best_safe["neg_ratio"]),
                        "oracle_any_neg_ratio": float(best_any["neg_ratio"]),
                        "learned_min_jac": learned_metrics["min_jac"],
                        "oracle_safe_min_jac": float(best_safe["min_jac"]),
                        "oracle_any_min_jac": float(best_any["min_jac"]),
                        "learned_anchor_epe_px": learned_metrics["anchor_epe_px"],
                        "oracle_safe_anchor_epe_px": float(best_safe["anchor_epe_px"]),
                        "oracle_safe_source": best_safe["restart_name"],
                        "oracle_any_source": best_any["restart_name"],
                        "oracle_safe_uses_optimized": bool(best_safe["restart_id"] >= 0),
                        "oracle_any_uses_optimized": bool(best_any["restart_id"] >= 0),
                        "oracle_safe_best_soft_dice": float(best_safe.get("best_soft_dice", float("nan"))),
                        "oracle_safe_best_step": int(best_safe.get("best_step", -1)),
                        "oracle_safe_router_entropy": float(best_safe["router_entropy"]),
                        "oracle_safe_router_max_probability": float(best_safe["router_max_probability"]),
                        "oracle_safe_router_spatial_std": float(best_safe["router_spatial_std"]),
                        "oracle_safe_router_tv": float(best_safe["router_tv"]),
                        "oracle_safe_routing_l1_from_learned": float(
                            (best_safe["probs_low"] - components["learned_probs_low"]).abs().mean()
                        ),
                        "oracle_safe_displacement_rms_from_learned_px": float(
                            field_rms_px(best_safe["displacement"] - learned["displacement"])
                        ),
                        "safe_optimized_restart_count": len(safe_optimized),
                        "optimized_restart_count": len(evaluated),
                    }
                    for k, value in enumerate(best_safe["router_usage"]):
                        pair_row[f"oracle_safe_expert_usage_{k}"] = float(value)
                    for k, value in enumerate(learned_low_stats["usage"]):
                        pair_row[f"learned_expert_usage_{k}"] = float(value)
                    pair_rows.append(pair_row)

                    selected_probs.append(best_safe["probs_low"].detach().cpu().numpy()[0].astype(np.float32))
                    learned_probs_records.append(components["learned_probs_low"].detach().cpu().numpy()[0].astype(np.float32))
                    keys.append((patient, slice_id, phase))
                    selected_restart_names.append(str(best_safe["restart_name"]))

                    print(
                        f"[Pair {pair_counter:03d}/171] p={patient} z={slice_id:02d} phase={phase} "
                        f"learned={learned_metrics['heart_dice']:.6f} "
                        f"safe_oracle={float(best_safe['heart_dice']):.6f} gain={gain_safe:+.6f} "
                        f"any={float(best_any['heart_dice']):.6f} "
                        f"source={best_safe['restart_name']} safe={bool(best_safe['topology_safe'])}"
                    )
                    # Drop graph-heavy references before next pair.
                    del candidates, evaluated, components, correspondence

        if pair_counter != 171:
            raise RuntimeError(f"expected 171 validation pairs, got {pair_counter}")
    finally:
        extractor.close()

    learned_summary = summarize_rows(learned_rows)
    safe_summary = summarize_rows(safe_rows)
    any_summary = summarize_rows(any_rows)

    large_learned = [r for r in learned_rows if r["large_motion"]]
    large_safe = [r for r in safe_rows if r["large_motion"]]
    large_any = [r for r in any_rows if r["large_motion"]]
    learned_summary["large_motion"] = summarize_rows(large_learned)
    safe_summary["large_motion"] = summarize_rows(large_safe)
    any_summary["large_motion"] = summarize_rows(large_any)

    # Exact learned replay against the checkpoint's own synchronized validation.
    replay_fields = {
        "heart_dice": (learned_summary["heart_dice"], training_validation.get("heart_dice")),
        "large_motion_heart_dice": (
            learned_summary["large_motion"]["heart_dice"], training_validation.get("large_motion_heart_dice")
        ),
        "foreground_ncc": (learned_summary["foreground_ncc"], training_validation.get("foreground_ncc")),
    }
    replay = {"status": "pass", "tolerance": float(args.replay_tolerance), "fields": {}}
    for name, (actual, expected) in replay_fields.items():
        if expected is None:
            raise RuntimeError(f"checkpoint validation missing replay field {name}")
        err = abs(float(actual) - float(expected))
        replay["fields"][name] = {"audit": float(actual), "checkpoint_validation": float(expected), "abs_error": err}
        if err > float(args.replay_tolerance):
            raise RuntimeError(f"learned replay mismatch {name}: {err}")

    # Headroom rows for descriptive clustered bootstrap.
    overall_gain = _cluster_bootstrap_gain(
        pair_rows, "oracle_safe_gain_vs_learned", args.bootstrap_reps, args.bootstrap_seed
    )
    large_pair_rows = [r for r in pair_rows if r["large_motion"]]
    large_gain = _cluster_bootstrap_gain(
        large_pair_rows, "oracle_safe_gain_vs_learned", args.bootstrap_reps, args.bootstrap_seed + 1009
    )

    strong_ref = training_validation.get("strong_synchronized_reference") or {}
    selected_optimized_fraction = float(np.mean([bool(r["oracle_safe_uses_optimized"]) for r in pair_rows]))
    large_selected_optimized_fraction = float(np.mean([bool(r["oracle_safe_uses_optimized"]) for r in large_pair_rows]))

    summary = {
        "version": EXPERIMENT_VERSION,
        "checkpoint": provenance,
        "learned_replay": replay,
        "large_motion_threshold_centroid_px": large_threshold,
        "summaries": {
            "learned": learned_summary,
            "privileged_safe_oracle": safe_summary,
            "privileged_best_any": any_summary,
        },
        "headroom": {
            "overall_safe_oracle_minus_learned": overall_gain,
            "large_motion_safe_oracle_minus_learned": large_gain,
            "safe_oracle_selected_optimized_fraction": selected_optimized_fraction,
            "large_motion_safe_oracle_selected_optimized_fraction": large_selected_optimized_fraction,
            "safe_oracle_gain_vs_strong_synchronized": (
                float(safe_summary["heart_dice"] - float(strong_ref["heart_dice"]))
                if "heart_dice" in strong_ref else float("nan")
            ),
            "large_motion_safe_oracle_gain_vs_strong_synchronized": (
                float(safe_summary["large_motion"]["heart_dice"] - float(strong_ref["large_motion_heart_dice"]))
                if "large_motion_heart_dice" in strong_ref else float("nan")
            ),
            "mean_liver_change_safe_oracle_minus_learned": _float_mean(pair_rows, "oracle_safe_liver_change"),
            "mean_foreground_ncc_change_safe_oracle_minus_learned": _float_mean(pair_rows, "oracle_safe_foreground_ncc_change"),
            "mean_router_l1_safe_oracle_from_learned": _float_mean(pair_rows, "oracle_safe_routing_l1_from_learned"),
            "mean_displacement_rms_safe_oracle_from_learned_px": _float_mean(pair_rows, "oracle_safe_displacement_rms_from_learned_px"),
        },
        "restart_selection_counts": {
            name: int(selected_restart_names.count(name)) for name in sorted(set(selected_restart_names))
        },
        "interpretation_contract": {
            "large_positive_headroom": (
                "Current expert/correction basis contains substantially better corrections than the learned router is recovering; "
                "next architecture work should prioritize router observability/conditioning before replacing experts."
            ),
            "small_headroom": (
                "Even privileged GT-mask routing cannot improve much; current expert/correction basis is the main ceiling and should be redesigned."
            ),
            "mixed_headroom": (
                "Both routing and expert-basis limitations remain; inspect overall vs large-motion headroom and per-pair restart maps before changing architecture."
            ),
            "warning": (
                "No automatic numeric threshold is imposed here. Interpret continuous headroom, topology, liver tradeoff, and CIs together."
            ),
        },
        "patient4_read": False,
    }

    _write_csv(output_dir / "per_pair_oracle.csv", pair_rows)
    _write_csv(output_dir / "restart_candidates.csv", restart_rows)
    _write_csv(output_dir / "per_pair_learned_metrics.csv", learned_rows)
    _write_csv(output_dir / "per_pair_safe_oracle_metrics.csv", safe_rows)
    _write_csv(output_dir / "per_pair_best_any_metrics.csv", any_rows)
    np.savez_compressed(
        output_dir / "routing_maps_lowres.npz",
        patient=np.asarray([k[0] for k in keys], np.int16),
        slice_id=np.asarray([k[1] for k in keys], np.int16),
        phase=np.asarray([k[2] for k in keys], np.int16),
        learned_probs=np.stack(learned_probs_records, axis=0),
        safe_oracle_probs=np.stack(selected_probs, axis=0),
        selected_restart=np.asarray(selected_restart_names),
    )
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    table = [
        {
            "mode": "learned",
            "heart_dice": learned_summary["heart_dice"],
            "large_motion_heart_dice": learned_summary["large_motion"]["heart_dice"],
            "liver_dice": learned_summary["liver_dice"],
            "neg_ratio": learned_summary["neg_ratio"],
            "min_jac": learned_summary["min_jac"],
        },
        {
            "mode": "privileged_safe_oracle",
            "heart_dice": safe_summary["heart_dice"],
            "large_motion_heart_dice": safe_summary["large_motion"]["heart_dice"],
            "liver_dice": safe_summary["liver_dice"],
            "neg_ratio": safe_summary["neg_ratio"],
            "min_jac": safe_summary["min_jac"],
        },
        {
            "mode": "privileged_best_any",
            "heart_dice": any_summary["heart_dice"],
            "large_motion_heart_dice": any_summary["large_motion"]["heart_dice"],
            "liver_dice": any_summary["liver_dice"],
            "neg_ratio": any_summary["neg_ratio"],
            "min_jac": any_summary["min_jac"],
        },
    ]
    _write_csv(output_dir / "oracle_summary_table.csv", table)

    print("[Learned replay PASS]", json.dumps(replay, indent=2))
    print("[Current-expert privileged routing oracle summary]")
    print(json.dumps(summary["headroom"], indent=2))
    print(f"[Output] {output_dir}")


if __name__ == "__main__":
    main()
