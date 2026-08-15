#!/usr/bin/env python3
"""Uniform descriptor-to-V2 residual-path dose oracle on patient2."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data as Data

from audit_xcat_real_descriptor_registration_transition_v1 import (
    LARGE_MOTION_THRESHOLD_PX,
    file_sha256,
    model_forward,
    model_from_checkpoint,
)
from train_xcat_anchor_dose_shuffle_v1 import FrozenDescriptorStack
from train_xcat_phase_graph_registration_v1 import freeze
from utils.utils import SpatialTransform
from xcat_anatomy_metrics_v1 import anatomy_metrics, warp_binary_mask
from xcat_cc_lwca_common_v1 import resize_feature_offset, stable_seed
from xcat_phase_graph_common_v1 import (
    XCATGraphSequenceDataset,
    collate_sequences,
    load_mask,
)
from xcat_registration_runtime_v1 import load_ldm, seed_everything


VERSION = "XCATUniformResidualPathOracleAuditV1.0"
PATIENT = 2
PAIRS = 171
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
LABELS = ("a0", "a025", "a050", "a075", "a100")
ENDPOINT_TOLERANCE = 1e-5


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--v2_checkpoint", required=True)
    p.add_argument("--v2_validation_json", required=True)
    p.add_argument("--descriptor_reference_csv", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--mask_root", required=True)
    p.add_argument("--ldm_config", required=True)
    p.add_argument("--ldm_ckpt", required=True)
    p.add_argument("--parent_descriptor_ckpt", required=True)
    p.add_argument("--descriptor_kill_ckpt", required=True)
    p.add_argument("--descriptor_audit_summary", required=True)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--seed", type=int, default=20260808)
    p.add_argument("--bootstrap_samples", type=int, default=2000)
    p.add_argument("--num_workers", type=int, default=0)
    return p.parse_args()


def jacobian_metrics(field_px):
    field = field_px[0].detach().cpu().numpy()
    dy_y, dy_x = np.gradient(field[0])
    dx_y, dx_x = np.gradient(field[1])
    determinant = (1.0 + dy_y) * (1.0 + dx_x) - dy_x * dx_y
    return {
        "neg_ratio": float(np.mean(determinant <= 0.0)),
        "min_jac": float(determinant.min()),
    }


def normalized_field(field_px):
    value = field_px.clone()
    value[:, 0] *= 2.0 / max(value.shape[-2] - 1, 1)
    value[:, 1] *= 2.0 / max(value.shape[-1] - 1, 1)
    return value


def evaluate_field(field_px, moving_mask, fixed_mask, transform):
    warped = warp_binary_mask(moving_mask, normalized_field(field_px), transform)
    return {**anatomy_metrics(warped, fixed_mask), **jacobian_metrics(field_px)}


def pair_key(row):
    return int(row["patient"]), int(row["slice_id"]), int(row["phase"])


def load_descriptor_reference(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    output = {}
    for row in rows:
        key = pair_key(row)
        output[key] = {
            "dice": float(row["descriptor_heart_dice"]),
            "assd_px": float(row["descriptor_heart_assd_px"]),
            "hd95_px": float(row["descriptor_heart_hd95_px"]),
            "centroid_px": float(row["descriptor_heart_centroid_px"]),
        }
    if len(output) != PAIRS:
        raise RuntimeError(f"Descriptor reference must contain {PAIRS} pairs, got {len(output)}")
    return output


def load_v2_reference(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if "per_pair" not in payload:
        raise RuntimeError("V2 validation JSON has no per_pair records")
    output = {}
    for row in payload["per_pair"]:
        key = pair_key(row)
        output[key] = {
            "dice": float(row["heart_dice"]),
            "assd_px": float(row["heart_assd_px"]),
            "hd95_px": float(row["heart_hd95_px"]),
            "centroid_px": float(row["heart_centroid_px"]),
            "neg_ratio": float(row["neg_ratio"]),
            "min_jac": float(row["min_jac"]),
        }
    if len(output) != PAIRS:
        raise RuntimeError(f"V2 reference must contain {PAIRS} pairs, got {len(output)}")
    return output, payload.get("summary", {})


def assert_endpoint(name, actual, reference, metrics):
    errors = {metric: abs(float(actual[metric]) - float(reference[metric])) for metric in metrics}
    if any(value > ENDPOINT_TOLERANCE for value in errors.values()):
        raise RuntimeError(
            f"{name} endpoint mismatch; flow/seed/unit/warp protocol drift: {errors}"
        )
    return errors


def runtime_provenance(payload, opt):
    expected = {
        "ldm_sha256": file_sha256(opt.ldm_ckpt),
        "parent_descriptor_sha256": file_sha256(opt.parent_descriptor_ckpt),
        "descriptor_kill_sha256": file_sha256(opt.descriptor_kill_ckpt),
    }
    mismatches = {
        key: {"checkpoint": payload.get(key), "runtime": value}
        for key, value in expected.items() if payload.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"V2 checkpoint/runtime provenance mismatch: {mismatches}")
    options = payload.get("options", {})
    if int(payload.get("step", -1)) != 5000 or str(payload.get("method")) != "v2_swin_context_r1":
        raise RuntimeError("Oracle requires V2 v2_swin_context_r1@5000")
    return {
        "status": "pass", "runtime_file_sha256": expected,
        "initial_checkpoint_sha256": payload.get("initial_checkpoint_sha256"),
        "seed": options.get("seed", payload.get("seed")),
        "data_seed": options.get("data_seed", payload.get("data_seed")),
    }


def write_csv(path, rows):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def aggregate(rows, subset):
    selected = [row for row in rows if subset(row)]
    if not selected:
        raise RuntimeError("Empty summary subset")
    best_counts = {str(alpha): sum(row["best_alpha"] == alpha for row in selected)
                   for alpha in ALPHAS}
    result = {
        "pairs": len(selected),
        "best_alpha_counts": best_counts,
        "best_alpha_fractions": {
            key: float(value / len(selected)) for key, value in best_counts.items()
        },
        "descriptor_dice": float(np.mean([row["dice_a0"] for row in selected])),
        "v2_dice": float(np.mean([row["dice_a100"] for row in selected])),
        "oracle_path_dice": float(np.mean([row["best_dice"] for row in selected])),
        "oracle_gain_vs_descriptor": float(np.mean([
            row["oracle_gain_vs_descriptor"] for row in selected
        ])),
        "oracle_gain_vs_v2": float(np.mean([
            row["oracle_gain_vs_v2"] for row in selected
        ])),
    }
    for label in LABELS:
        for metric in ("dice", "assd_px", "hd95_px", "centroid_px", "neg_ratio", "min_jac"):
            result[f"{metric}_{label}"] = float(np.mean([
                row[f"{metric}_{label}"] for row in selected
            ]))
    return result


def clustered_gain(rows, key, samples, seed, subset):
    selected = [row for row in rows if subset(row)]
    slices = sorted({int(row["slice_id"]) for row in selected})
    values = {slice_id: float(np.mean([
        row[key] for row in selected if int(row["slice_id"]) == slice_id
    ])) for slice_id in slices}
    estimate = float(np.mean(list(values.values())))
    rng = np.random.default_rng(seed)
    draws = [float(np.mean([values[int(item)] for item in rng.choice(
        slices, len(slices), replace=True
    )])) for _ in range(samples)]
    return {
        "estimand": "macro logical-slice mean",
        "estimate": estimate,
        "ci95_low": float(np.quantile(draws, .025)),
        "ci95_high": float(np.quantile(draws, .975)),
        "logical_slices": len(slices),
    }


@torch.no_grad()
def main():
    opt = options(); seed_everything(opt.seed)
    save = Path(opt.save_dir); save.mkdir(parents=True, exist_ok=True)
    descriptor_reference = load_descriptor_reference(opt.descriptor_reference_csv)
    v2_reference, v2_reference_summary = load_v2_reference(opt.v2_validation_json)

    payload_only = torch.load(opt.v2_checkpoint, map_location="cpu")
    fairness = runtime_provenance(payload_only, opt)
    model, payload = model_from_checkpoint(opt.v2_checkpoint, 5000)
    ldm = load_ldm(opt.ldm_config, opt.ldm_ckpt); freeze(ldm)
    stack = FrozenDescriptorStack(
        ldm, opt.parent_descriptor_ckpt, opt.descriptor_kill_ckpt,
        opt.descriptor_audit_summary, "continued_control", torch.device("cuda"),
    )
    transform = SpatialTransform().cuda().eval(); freeze(transform)
    loader = Data.DataLoader(
        XCATGraphSequenceDataset(opt.data_root, "val", flip=False),
        batch_size=1, shuffle=False, num_workers=opt.num_workers,
        collate_fn=collate_sequences,
    )

    rows, endpoint_errors = [], {"alpha0": [], "alpha1": []}
    for images, patients, slices in loader:
        images = images.cuda().float()
        for item in range(images.shape[0]):
            patient, slice_id = int(patients[item]), int(slices[item])
            if patient != PATIENT:
                raise RuntimeError(f"Patient leakage: expected patient2, got {patient}")
            fixed = images[item:item + 1, 0]
            shape = fixed.shape[-2:]
            fixed_mask = load_mask(opt.mask_root, patient, 0, slice_id, "heart", shape)
            for phase in range(1, 10):
                moving = images[item:item + 1, phase]
                moving_mask = load_mask(opt.mask_root, patient, phase, slice_id, "heart", shape)
                seed = stable_seed("validation_noise", opt.seed, patient, slice_id, phase, 0)
                scores, semantics, correspondence, _ = stack.scores_and_offset(
                    moving, fixed, "v2_swin_context_r1", 1, seed, 16,
                    shuffle_seed=stable_seed(
                        "validation_shuffle", opt.seed, patient, slice_id, phase, 0
                    ),
                )
                if correspondence is None:
                    raise RuntimeError("Missing V2 correspondence payload")
                descriptor = resize_feature_offset(correspondence["expected_offset"], shape)
                v2 = model_forward(model, moving, fixed, scores, semantics, correspondence)
                row = {"patient": patient, "slice_id": slice_id, "phase": phase}
                baseline = anatomy_metrics(moving_mask, fixed_mask)
                row["large_motion"] = baseline["centroid_px"] >= LARGE_MOTION_THRESHOLD_PX
                row["baseline_centroid_px"] = baseline["centroid_px"]
                alpha_metrics = []
                for alpha, label in zip(ALPHAS, LABELS):
                    field = descriptor + alpha * (v2 - descriptor)
                    metrics = evaluate_field(field, moving_mask, fixed_mask, transform)
                    alpha_metrics.append(metrics)
                    for metric, value in metrics.items():
                        row[f"{metric}_{label}"] = value

                key = patient, slice_id, phase
                endpoint_errors["alpha0"].append(assert_endpoint(
                    "alpha=0 descriptor", alpha_metrics[0], descriptor_reference[key],
                    ("dice", "assd_px", "hd95_px", "centroid_px"),
                ))
                endpoint_errors["alpha1"].append(assert_endpoint(
                    "alpha=1 V2", alpha_metrics[-1], v2_reference[key],
                    ("dice", "assd_px", "hd95_px", "centroid_px"),
                ))
                dice_values = np.asarray([metrics["dice"] for metrics in alpha_metrics])
                best_index = int(np.argmax(dice_values))
                row["best_alpha"] = ALPHAS[best_index]
                row["best_dice"] = float(dice_values[best_index])
                row["oracle_gain_vs_descriptor"] = float(row["best_dice"] - dice_values[0])
                row["oracle_gain_vs_v2"] = float(row["best_dice"] - dice_values[-1])
                rows.append(row)
                print(
                    f"[Uniform residual oracle] {len(rows)}/{PAIRS} "
                    f"slice={slice_id} phase={phase} best_alpha={row['best_alpha']}",
                    flush=True,
                )

    if len(rows) != PAIRS:
        raise RuntimeError(f"Expected {PAIRS} pairs, got {len(rows)}")
    computed = float(np.quantile([row["baseline_centroid_px"] for row in rows], .75))
    if abs(computed - LARGE_MOTION_THRESHOLD_PX) > 1e-6:
        raise RuntimeError(f"Large-motion cohort drift: {computed}")

    summary = {
        "version": VERSION,
        "patient": PATIENT, "pairs": PAIRS,
        "alphas": list(ALPHAS),
        "best_alpha_tie_break": "smallest alpha via first argmax",
        "registration_training_performed": False,
        "anchor_models_used": False,
        "heart_mask_role": "oracle judge only",
        "endpoint_contract": {
            "tolerance": ENDPOINT_TOLERANCE,
            "alpha0_reference": str(opt.descriptor_reference_csv),
            "alpha1_reference": str(opt.v2_validation_json),
            "alpha0_max_abs_error": {
                metric: max(item[metric] for item in endpoint_errors["alpha0"])
                for metric in endpoint_errors["alpha0"][0]
            },
            "alpha1_max_abs_error": {
                metric: max(item[metric] for item in endpoint_errors["alpha1"])
                for metric in endpoint_errors["alpha1"][0]
            },
            "status": "pass",
        },
        "checkpoint_runtime_fairness": fairness,
        "v2_reference_summary": v2_reference_summary,
        "overall": aggregate(rows, lambda _: True),
        "large_motion_q4": aggregate(rows, lambda row: row["large_motion"]),
        "clustered_inference": {
            "overall_gain_vs_descriptor": clustered_gain(
                rows, "oracle_gain_vs_descriptor", opt.bootstrap_samples,
                opt.seed + 1, lambda _: True,
            ),
            "overall_gain_vs_v2": clustered_gain(
                rows, "oracle_gain_vs_v2", opt.bootstrap_samples,
                opt.seed + 2, lambda _: True,
            ),
            "large_gain_vs_descriptor": clustered_gain(
                rows, "oracle_gain_vs_descriptor", opt.bootstrap_samples,
                opt.seed + 3, lambda row: row["large_motion"],
            ),
            "large_gain_vs_v2": clustered_gain(
                rows, "oracle_gain_vs_v2", opt.bootstrap_samples,
                opt.seed + 4, lambda row: row["large_motion"],
            ),
        },
        "interpretation_limit": "Per-pair best alpha is an oracle upper bound, not deployable selection.",
    }
    write_csv(save / "uniform_residual_path_oracle_per_pair.csv", rows)
    (save / "uniform_residual_path_oracle_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
