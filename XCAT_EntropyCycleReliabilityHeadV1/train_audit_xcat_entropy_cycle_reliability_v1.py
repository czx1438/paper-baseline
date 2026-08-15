#!/usr/bin/env python3
"""Train tiny descriptor-only reliability heads, then open locked test."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as Data
from scipy import ndimage

from audit_xcat_frozen_descriptor_evidence_v1 import (
    BAD_PX,
    GOOD_PX,
    average_precision,
    descriptor_fields,
    empirical_foreground,
    map_residual,
    roc_auc,
    vector_to_native_on_grid,
)
from train_xcat_anchor_dose_shuffle_v1 import FrozenDescriptorStack
from train_xcat_phase_graph_registration_v1 import freeze
from xcat_cc_lwca_common_v1 import resize_feature_offset, stable_seed
from xcat_equivariant_count_descriptor_common_v1 import geometry_case
from xcat_geometry_descriptor_common_v1 import target_at_scale
from xcat_phase_graph_common_v1 import SLICES, load_image, load_mask
from xcat_registration_runtime_v1 import load_ldm, seed_everything


VERSION = "XCATEntropyCycleReliabilityHeadV1.0"
SPLITS = {
    "train": (171, 342),
    "val": (342, 513),
    "test": (513, 684),
}
FEATURES_2 = ("entropy_normalized", "log1p_cycle_px")
FEATURES_3 = (*FEATURES_2, "scale2_edge_risk")


def options():
    p = argparse.ArgumentParser()
    for name in (
        "data_root", "mask_root", "trajectory_audit", "ldm_config", "ldm_ckpt",
        "parent_descriptor_ckpt", "descriptor_kill_ckpt",
        "descriptor_audit_summary", "save_dir",
    ):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--seed", type=int, default=20260808)
    p.add_argument("--candidate_chunk", type=int, default=16)
    p.add_argument("--points_per_case", type=int, default=4096)
    p.add_argument("--bootstrap_samples", type=int, default=1000)
    p.add_argument("--batch_size", type=int, default=8192)
    p.add_argument("--num_workers", type=int, default=0)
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


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sample_at_offset(field, offset):
    batch, _, height, width = field.shape
    yy, xx = torch.meshgrid(
        torch.arange(height, device=field.device, dtype=field.dtype),
        torch.arange(width, device=field.device, dtype=field.dtype), indexing="ij",
    )
    y = yy[None] + offset[:, 0]
    x = xx[None] + offset[:, 1]
    grid = torch.stack((
        2.0 * x / max(width - 1, 1) - 1.0,
        2.0 * y / max(height - 1, 1) - 1.0,
    ), dim=-1)
    sampled = F.grid_sample(
        field, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )
    valid = (y >= 0) & (y <= height - 1) & (x >= 0) & (x <= width - 1)
    return sampled, valid


def pair_evidence(stack, moving, fixed, seed, native_shape, candidate_chunk):
    forward = descriptor_fields(stack, moving, fixed, seed, candidate_chunk)
    reverse = descriptor_fields(stack, fixed, moving, seed + 70000019, candidate_chunk)
    f0 = forward["scale2_to_scale1_to_scale0"]
    r0 = reverse["scale2_to_scale1_to_scale0"]
    grid = f0["offset"].shape[-2:]
    reverse_offset = resize_feature_offset(r0["offset"], grid)
    sampled_reverse, endpoint_valid = sample_at_offset(reverse_offset, f0["offset"])
    reverse_support = r0["valid"].any(1, keepdim=True).float()
    sampled_support, _ = sample_at_offset(reverse_support, f0["offset"])
    cycle = f0["offset"] + sampled_reverse
    cycle_native = vector_to_native_on_grid(cycle, native_shape, grid)
    cycle_px = cycle_native.square().sum(1).sqrt()[0]

    forward_support = f0["valid"].any(1)[0]
    valid = forward_support & endpoint_valid[0] & (sampled_support[0, 0] > .999)
    entropy = f0["entropy"][0] / np.log(float(f0["probability"].shape[1]))
    scale2 = forward["scale2_anchor"]
    radius = float(scale2["lattice"].abs().max())
    edge = map_residual(scale2).abs().amax(1) / max(radius, 1e-6)
    edge = F.interpolate(edge[:, None], size=grid, mode="nearest")[:, 0][0]
    return {
        "forward": f0["offset"],
        "grid": grid,
        "valid": valid,
        "entropy_normalized": entropy,
        "cycle_px": cycle_px,
        "log1p_cycle_px": torch.log1p(cycle_px),
        "scale2_edge_risk": edge,
    }


def flatten_case(case, evidence, epe, foreground, metadata):
    valid = foreground & evidence["valid"].detach().cpu().numpy()
    output = {
        "epe_px": epe.detach().cpu().numpy()[valid].astype(np.float32),
    }
    for feature in FEATURES_3:
        output[feature] = evidence[feature].detach().cpu().numpy()[valid].astype(np.float32)
    output.update(metadata)
    return output


@torch.no_grad()
def extract_synthetic_split(opt, stack, donors, split_name):
    begin, end = SPLITS[split_name]
    cases = []
    for number, geometry_id in enumerate(range(begin, end), 1):
        severity = int((geometry_id - begin) % 4)
        case = geometry_case(
            opt, donors, "val", geometry_id, severity, torch.device("cuda")
        )
        seed = stable_seed("entropy_cycle_reliability", opt.seed, geometry_id, severity)
        evidence = pair_evidence(
            stack, case["moving_a"], case["fixed_a"], seed,
            case["forward"].shape[-2:], opt.candidate_chunk,
        )
        gt = target_at_scale(case["forward"], evidence["grid"])
        prediction = evidence["forward"]
        native_shape = case["forward"].shape[-2:]
        prediction_native = vector_to_native_on_grid(
            prediction, native_shape, evidence["grid"]
        )
        gt_native = vector_to_native_on_grid(gt, native_shape, evidence["grid"])
        epe = (prediction_native - gt_native).square().sum(1).sqrt()[0]
        foreground, threshold = empirical_foreground(case["fixed_a"], evidence["grid"])
        cases.append(flatten_case(
            case, evidence, epe, foreground,
            {
                "geometry_id": geometry_id,
                "slice_id": int(case["slice"]),
                "phase": int(case["phase"]),
                "severity": severity,
                "motion_p95_px": float(case["motion_p95_px"]),
                "foreground_threshold": threshold,
            },
        ))
        print(
            f"[Evidence {split_name}] {number}/171 geometry={geometry_id} "
            f"phase={case['phase']} severity={severity}", flush=True,
        )
    phases = sorted({int(case["phase"]) for case in cases})
    if phases != list(range(1, 10)):
        raise RuntimeError(f"{split_name} phase coverage drift: {phases}")
    return cases


def deterministic_training_sample(cases, points_per_case, seed):
    rows = []
    rng = np.random.default_rng(seed)
    for case in cases:
        number = case["epe_px"].size
        chosen = rng.choice(number, min(number, points_per_case), replace=False)
        x = np.stack([case[name][chosen] for name in FEATURES_3], 1)
        y = (case["epe_px"][chosen] > BAD_PX).astype(np.float32)
        rows.append((x, y))
    return np.concatenate([row[0] for row in rows]), np.concatenate([row[1] for row in rows])


class LogisticHead(nn.Module):
    def __init__(self, dimensions):
        super().__init__(); self.linear = nn.Linear(dimensions, 1)

    def forward(self, x):
        return self.linear(x)[:, 0]


class TinyMLP(nn.Module):
    def __init__(self, dimensions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dimensions, 16), nn.ReLU(),
            nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 1),
        )

    def forward(self, x):
        return self.net(x)[:, 0]


def fit_head(model, train_x, train_y, val_x, val_y, seed, batch_size, epochs, lr):
    torch.manual_seed(seed)
    for module in model.modules():
        if hasattr(module, "reset_parameters"):
            module.reset_parameters()
    model = model.cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    x = torch.from_numpy(train_x).float(); y = torch.from_numpy(train_y).float()
    loader = Data.DataLoader(
        Data.TensorDataset(x, y), batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed), num_workers=0,
    )
    val_x_t = torch.from_numpy(val_x).float().cuda()
    val_y_t = torch.from_numpy(val_y).float().cuda()
    best_state = None; best_loss = float("inf"); best_epoch = 0; stale = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.cuda(), batch_y.cuda()
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(batch_x), batch_y)
            loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            val_logits = model(val_x_t)
            val_loss = float(F.binary_cross_entropy_with_logits(val_logits, val_y_t))
            val_score = torch.sigmoid(val_logits).cpu().numpy()
        val_auc = roc_auc(val_y > .5, val_score)
        history.append({"epoch": epoch, "val_bce": val_loss, "val_bad_auroc": val_auc})
        if val_loss < best_loss - 1e-6:
            best_loss = val_loss; best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict()); stale = 0
        else:
            stale += 1
        if stale >= 10:
            break
    model.load_state_dict(best_state); model.eval()
    return model, {"best_epoch": best_epoch, "best_val_bce": best_loss, "history": history}


def standardize(train_x, *others):
    mean = train_x.mean(0); std = train_x.std(0); std = np.maximum(std, 1e-6)
    return ((train_x - mean) / std, *[(x - mean) / std for x in others], mean, std)


@torch.no_grad()
def predict(model, x):
    output = []
    for start in range(0, len(x), 65536):
        logits = model(torch.from_numpy(x[start:start + 65536]).float().cuda())
        output.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(output)


def calibration(labels, probability):
    labels = np.asarray(labels, np.float64); probability = np.asarray(probability, np.float64)
    bins = []
    ece = 0.0
    for low in np.linspace(0, .9, 10):
        high = low + .1
        selected = (probability >= low) & (probability < high if high < 1 else probability <= high)
        if selected.any():
            confidence = float(probability[selected].mean())
            actual = float(labels[selected].mean())
            ece += selected.mean() * abs(confidence - actual)
            bins.append({"low": float(low), "high": float(high), "points": int(selected.sum()),
                         "predicted_bad": confidence, "actual_bad": actual})
    return {"brier": float(np.mean((probability - labels) ** 2)),
            "ece10": float(ece), "bins": bins}


def evaluate_ranking(labels, scores):
    labels = np.asarray(labels, bool); scores = np.asarray(scores)
    return {"bad_auroc": roc_auc(labels, scores),
            "bad_auprc": average_precision(labels, scores)}


def evaluate_probability(labels, scores):
    result = evaluate_ranking(labels, scores)
    result["calibration"] = calibration(labels, scores)
    return result


def case_predictions(cases, head, feature_names, mean, std):
    output = []
    indices = [FEATURES_3.index(name) for name in feature_names]
    for case in cases:
        x = np.stack([case[name] for name in FEATURES_3], 1)
        x = (x - mean) / std
        output.append(predict(head, x[:, indices]))
    return output


def paired_case_auc_delta(cases, newer_scores, baseline_signal, samples, seed):
    deltas = []
    for case, newer in zip(cases, newer_scores):
        label = case["epe_px"] > BAD_PX
        newer_auc = roc_auc(label, newer)
        baseline_auc = roc_auc(label, case[baseline_signal])
        if np.isfinite(newer_auc) and np.isfinite(baseline_auc):
            deltas.append(newer_auc - baseline_auc)
    values = np.asarray(deltas, np.float64); rng = np.random.default_rng(seed)
    draws = np.asarray([rng.choice(values, len(values), replace=True).mean() for _ in range(samples)])
    return {"estimate": float(values.mean()), "ci95_low": float(np.quantile(draws, .025)),
            "ci95_high": float(np.quantile(draws, .975)), "cases": int(values.size)}


def boundary_error(moving_mask, offset_native):
    field = offset_native[0].detach().cpu().numpy(); h, w = field.shape[-2:]
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    y, x = yy + field[0], xx + field[1]
    cy, cx = np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)
    boundary = np.asarray(moving_mask, bool) & ~ndimage.binary_erosion(moving_mask)
    distance = ndimage.distance_transform_edt(~boundary)
    inside = ndimage.map_coordinates(distance, [cy, cx], order=1, mode="nearest")
    return inside + np.hypot(y - cy, x - cx)


@torch.no_grad()
def extract_anatomy_cases(opt, stack):
    cases = []
    for slice_id in range(SLICES):
        fixed_np = load_image(opt.data_root, 2, 0, slice_id)
        low, high = float(fixed_np.min()), float(fixed_np.max())
        normalize = lambda image: torch.from_numpy(
            (image - low) / max(high - low, 1e-6)
        )[None, None].cuda().float()
        fixed = normalize(fixed_np)
        fixed_mask = load_mask(opt.mask_root, 2, 0, slice_id, "heart", fixed_np.shape)
        fixed_boundary = fixed_mask & ~ndimage.binary_erosion(fixed_mask)
        for phase in range(1, 10):
            moving_np = load_image(opt.data_root, 2, phase, slice_id)
            moving = normalize(moving_np)
            moving_mask = load_mask(opt.mask_root, 2, phase, slice_id, "heart", moving_np.shape)
            seed = stable_seed("entropy_cycle_anatomy", opt.seed, 2, slice_id, phase)
            evidence = pair_evidence(stack, moving, fixed, seed, fixed_np.shape, opt.candidate_chunk)
            offset_native = resize_feature_offset(evidence["forward"], fixed_np.shape)
            error = boundary_error(moving_mask, offset_native)
            valid_native = F.interpolate(
                evidence["valid"][None, None].float(), size=fixed_np.shape, mode="nearest"
            )[0, 0].bool().cpu().numpy()
            query = fixed_boundary & valid_native
            case = {"epe_px": error[query].astype(np.float32),
                    "slice_id": slice_id, "phase": phase}
            for feature in FEATURES_3:
                native = F.interpolate(
                    evidence[feature][None, None].float(), size=fixed_np.shape,
                    mode="bilinear", align_corners=True,
                )[0, 0].cpu().numpy()
                case[feature] = native[query].astype(np.float32)
            cases.append(case)
            print(f"[Anatomy transfer] {len(cases)}/171 slice={slice_id} phase={phase}", flush=True)
    return cases


def pooled_model_metrics(cases, score_lists):
    labels = np.concatenate([case["epe_px"] > BAD_PX for case in cases])
    scores = np.concatenate(score_lists)
    return evaluate_probability(labels, scores)


def save_cases(path, cases):
    payload = {}
    for key in ("epe_px", *FEATURES_3):
        payload[key] = np.concatenate([case[key] for case in cases])
    for key in ("geometry_id", "slice_id", "phase", "severity", "motion_p95_px"):
        if key in cases[0]:
            payload[key] = np.concatenate([
                np.full(case["epe_px"].size, case[key]) for case in cases
            ])
    np.savez_compressed(path, **payload)


def main():
    opt = options(); seed_everything(opt.seed)
    save = Path(opt.save_dir); save.mkdir(parents=True, exist_ok=True)
    opt.xcat_root = opt.data_root
    ldm = load_ldm(opt.ldm_config, opt.ldm_ckpt); freeze(ldm)
    stack = FrozenDescriptorStack(
        ldm, opt.parent_descriptor_ckpt, opt.descriptor_kill_ckpt,
        opt.descriptor_audit_summary, "continued_control", torch.device("cuda"),
    )
    donors = json.loads(Path(opt.trajectory_audit).read_text(encoding="utf-8"))["donor_trajectories"]
    if any(int(item["patient"]) == 4 for item in donors):
        raise RuntimeError("patient4 donor detected")

    train_cases = extract_synthetic_split(opt, stack, donors, "train")
    val_cases = extract_synthetic_split(opt, stack, donors, "val")
    save_cases(save / "reliability_train_evidence.npz", train_cases)
    save_cases(save / "reliability_val_evidence.npz", val_cases)

    train_x, train_y = deterministic_training_sample(
        train_cases, opt.points_per_case, opt.seed + 1
    )
    val_x, val_y = deterministic_training_sample(
        val_cases, opt.points_per_case, opt.seed + 2
    )
    for split_name, features, labels in (
        ("train", train_x, train_y), ("val", val_x, val_y)
    ):
        if not np.isfinite(features).all():
            raise RuntimeError(f"{split_name} features contain NaN/Inf")
        if np.unique(labels).size != 2:
            raise RuntimeError(f"{split_name} does not contain both Good/non-Bad and Bad labels")
    train_std, val_std, mean, std = standardize(train_x, val_x)

    heads = {}
    histories = {}
    for name, model, indices, epochs, lr in (
        ("entropy_cycle_logistic", LogisticHead(2), (0, 1), 80, .02),
        ("entropy_cycle_mlp", TinyMLP(2), (0, 1), 80, .003),
        ("entropy_cycle_edge_logistic", LogisticHead(3), (0, 1, 2), 80, .02),
    ):
        heads[name], histories[name] = fit_head(
            model, train_std[:, indices], train_y, val_std[:, indices], val_y,
            opt.seed + len(heads) * 101, opt.batch_size, epochs, lr,
        )

    artifact = {
        "version": VERSION,
        "feature_order": FEATURES_3,
        "normalization_mean": mean,
        "normalization_std": std,
        "heads": {name: head.state_dict() for name, head in heads.items()},
        "histories": histories,
        "train_geometry_ids": SPLITS["train"],
        "val_geometry_ids": SPLITS["val"],
        "test_geometry_ids_locked_until_after_this_artifact": SPLITS["test"],
    }
    artifact_path = save / "frozen_reliability_heads.pth"
    torch.save(artifact, artifact_path)
    frozen_manifest = {
        "status": "heads_frozen_before_test_read",
        "artifact": str(artifact_path),
        "sha256": file_sha256(artifact_path),
        "selected_by": "validation BCE only",
        "locked_test_geometry_ids": [513, 684],
    }
    (save / "head_frozen_before_test.json").write_text(
        json.dumps(frozen_manifest, indent=2), encoding="utf-8"
    )
    print("[LOCKED TEST NOW OPEN]", frozen_manifest, flush=True)

    test_cases = extract_synthetic_split(opt, stack, donors, "test")
    save_cases(save / "reliability_locked_test_evidence.npz", test_cases)
    anatomy_cases = extract_anatomy_cases(opt, stack)

    report_models = {}
    for domain, cases in (("synthetic_locked_test", test_cases),
                          ("patient2_anatomy_judge", anatomy_cases)):
        labels = np.concatenate([case["epe_px"] > BAD_PX for case in cases])
        report_models[domain] = {
            "entropy": evaluate_ranking(
                labels, np.concatenate([case["entropy_normalized"] for case in cases])
            ),
            "cycle": evaluate_ranking(
                labels, np.concatenate([case["log1p_cycle_px"] for case in cases])
            ),
        }
        for name, head in heads.items():
            features = FEATURES_3 if "edge" in name else FEATURES_2
            scores = case_predictions(cases, head, features, mean, std)
            report_models[domain][name] = pooled_model_metrics(cases, scores)
            report_models[domain][name]["paired_macro_case_auc_delta_vs_entropy"] = (
                paired_case_auc_delta(
                    cases, scores, "entropy_normalized", opt.bootstrap_samples,
                    opt.seed + len(report_models[domain]) * 37,
                )
            )
            report_models[domain][name]["paired_macro_case_auc_delta_vs_cycle"] = (
                paired_case_auc_delta(
                    cases, scores, "log1p_cycle_px", opt.bootstrap_samples,
                    opt.seed + 1000 + len(report_models[domain]) * 37,
                )
            )

    synthetic = report_models["synthetic_locked_test"]
    anatomy = report_models["patient2_anatomy_judge"]
    primary = "entropy_cycle_logistic"
    synthetic_pooled_gate = (
        synthetic[primary]["bad_auroc"] > synthetic["entropy"]["bad_auroc"]
        and synthetic[primary]["bad_auroc"] > synthetic["cycle"]["bad_auroc"]
    )
    anatomy_pooled_gate = anatomy[primary]["bad_auroc"] > anatomy["entropy"]["bad_auroc"]
    synthetic_strict_gate = (
        synthetic[primary]["paired_macro_case_auc_delta_vs_entropy"]["ci95_low"] > 0.0
        and synthetic[primary]["paired_macro_case_auc_delta_vs_cycle"]["ci95_low"] > 0.0
    )
    anatomy_strict_gate = (
        anatomy[primary]["paired_macro_case_auc_delta_vs_entropy"]["ci95_low"] > 0.0
    )
    report = {
        "version": VERSION,
        "frozen_descriptor": True,
        "registration_training_performed": False,
        "patient4_read": False,
        "split_contract": {
            "train": [171, 342], "val": [342, 513], "locked_test": [513, 684],
            "head_frozen_before_locked_test_read": True,
            "head_artifact_sha256": frozen_manifest["sha256"],
        },
        "primary_features": FEATURES_2,
        "secondary_edge_feature_model": FEATURES_3,
        "head_training_histories": histories,
        "results": report_models,
        "gates": {
            "pooled_combined_beats_both_single_signals_on_locked_synthetic": synthetic_pooled_gate,
            "pooled_combined_beats_entropy_on_patient2_anatomy": anatomy_pooled_gate,
            "strict_clustered_combined_beats_both_on_locked_synthetic": synthetic_strict_gate,
            "strict_clustered_combined_beats_entropy_on_patient2_anatomy": anatomy_strict_gate,
            "continue_to_anchor_utility_bridge": bool(
                synthetic_strict_gate and anatomy_strict_gate
            ),
        },
        "contracts": {
            "synthetic_gt_role": "Bad label only",
            "heart_mask_role": "patient2 anatomy judge only",
            "descriptor_inputs_only": True,
            "no_cross_scale_or_augmentation_in_primary_head": True,
            "test_used_for_model_selection": False,
            "calibration_reported_for_learned_probabilities_only": True,
        },
    }
    (save / "entropy_cycle_reliability_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
