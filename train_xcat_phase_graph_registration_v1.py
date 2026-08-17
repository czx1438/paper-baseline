#!/usr/bin/env python3
"""Equal-budget training for three XCAT phase-edge protocols."""

import argparse
import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data as Data

from TransModels.LDMMorph import LDMMorph
from TransModels.LDMSemanticDiffeomorphic import LDMSemanticDiffeomorphic
from xcat_registration_runtime_v1 import (
    body_mask, extract_pair_scores, jacobian_values, load_ldm, masked_mse, ncc_loss,
    seed_everything,
)
from sey_allpairs_symmetric_common_v1 import field_rms_px, inverse_consistency
from utils.utils import MSE, SpatialTransform, smoothloss
from xcat_anatomy_metrics_v1 import anatomy_metrics, warp_binary_mask
from xcat_phase_graph_common_v1 import (
    SPLITS, XCATGraphSequenceDataset, bidirectional_reference_relations,
    collate_sequences, graph_audit, load_mask, reference_edges, sha256,
    sparse_relations,
)


def options():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=(
        "reference_only", "bidirectional_reference", "sparse_phase_graph"))
    parser.add_argument("--data_root", default="./xcat_data")
    parser.add_argument("--mask_root", default="./ldm/data/coronal_slice_npz")
    parser.add_argument("--ldm_config", required=True)
    parser.add_argument("--ldm_ckpt", required=True)
    parser.add_argument("--save_root", required=True)
    parser.add_argument("--max_steps", type=int, default=20000)
    parser.add_argument("--checkpoint_interval", type=int, default=500)
    parser.add_argument("--validation_interval", type=int, default=1000)
    parser.add_argument("--early_stop_patience", type=int, default=3)
    parser.add_argument("--early_stop_min_delta", type=float, default=1e-4)
    parser.add_argument("--log_interval", type=int, default=25)
    parser.add_argument("--bs", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20260808)
    parser.add_argument("--data_seed", type=int, default=20260809)
    parser.add_argument("--t_enc", type=int, default=1)
    parser.add_argument("--fg_thr", type=float, default=0.05)
    parser.add_argument("--beta", type=float, default=0.8)
    parser.add_argument("--smth_labda", type=float, default=0.4)
    parser.add_argument("--inverse_w", type=float, default=0.002)
    parser.add_argument("--closure_epsilon_px", type=float, default=0.05)
    parser.add_argument("--integration_steps", type=int, default=6)
    parser.add_argument("--velocity_limit", type=float, default=0.25)
    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--loss_type", choices=("ncc", "mse"), default="ncc")
    return parser.parse_args()


def append_csv(path, row):
    exists = path.is_file()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def freeze(model):
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)


def next_batch(iterator, loader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def sampled_directed_pairs(mode, rng):
    if mode == "reference_only":
        edges = reference_edges()
        return [edges[rng.randrange(len(edges))] for _ in range(4)]
    relations = (bidirectional_reference_relations() if mode == "bidirectional_reference"
                 else sparse_relations())
    output = []
    for _ in range(2):
        a, b = relations[rng.randrange(len(relations))]
        output.extend(((a, b), (b, a)))
    return output


def forward_pair(model, transform, source, target, scores):
    output = model(source, target, *scores)
    _, warped = transform(source, output["displacement"].permute(0, 2, 3, 1))
    return {**output, "warped": warped}


def base_loss(opt, output, target, foreground, ldm, target_latent, latent_mse):
    image = (ncc_loss(output["warped"], target, mask=foreground)
             if opt.loss_type == "ncc"
             else masked_mse(output["warped"], target, foreground))
    warped_latent = ldm.get_first_stage_encoding(ldm.encode_first_stage(output["warped"]))
    latent = latent_mse(warped_latent, target_latent)
    smooth = smoothloss(output["velocity"])
    return opt.beta * image + (1.0 - opt.beta) * latent + opt.smth_labda * smooth, {
        "image": image.detach(), "latent": latent.detach(), "smooth": smooth.detach()
    }


def oob_ratio(displacement):
    height, width = displacement.shape[-2:]
    yy = torch.linspace(-1, 1, height, device=displacement.device)
    xx = torch.linspace(-1, 1, width, device=displacement.device)
    y, x = torch.meshgrid(yy, xx, indexing="ij")
    gy = y[None] + displacement[:, 0]
    gx = x[None] + displacement[:, 1]
    return float(((gy.abs() > 1) | (gx.abs() > 1)).float().mean().item())


def masked_similarity(fixed, warped, mask_np):
    mask = torch.from_numpy(mask_np.astype(np.float32))[None, None].to(fixed.device)
    return (float(1.0 - ncc_loss(fixed, warped, mask=mask).item()),
            float(masked_mse(warped, fixed, mask).item()))


def summarize(rows):
    result = {"pairs": len(rows)}
    for key in rows[0]:
        if key in {"patient", "slice_id", "phase"}:
            continue
        values = [row[key] for row in rows if isinstance(row[key], (int, float))]
        if values:
            result[key] = float(np.mean(values))
    return result


def summarize_by_phase(rows):
    return [dict(phase=phase, **summarize([row for row in rows if row["phase"] == phase]))
            for phase in range(1, 10)]


@torch.no_grad()
def validate(opt, model, ldm, transform, loader, step):
    model.eval()
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all()
    validation_seed = opt.seed + 900000
    random.seed(validation_seed)
    np.random.seed(validation_seed)
    torch.manual_seed(validation_seed)
    torch.cuda.manual_seed_all(validation_seed)
    rows = []
    for images, patients, slices in loader:
        images = images.cuda().float()
        for item in range(images.shape[0]):
            patient, slice_id = int(patients[item]), int(slices[item])
            fixed = images[item:item+1, 0]
            shape = fixed.shape[-2:]
            fixed_masks = {organ: load_mask(opt.mask_root, patient, 0, slice_id, organ, shape)
                           for organ in ("heart", "liver")}
            for phase in range(1, 10):
                moving = images[item:item+1, phase]
                scores = extract_pair_scores(ldm, moving, fixed, opt.t_enc)
                output = forward_pair(model, transform, moving, fixed, scores)
                displacement, warped = output["displacement"], output["warped"]
                reverse_scores = extract_pair_scores(ldm, fixed, moving, opt.t_enc)
                reverse_output = forward_pair(model, transform, fixed, moving, reverse_scores)
                reverse = reverse_output["displacement"]
                source_mask = body_mask(moving, opt.fg_thr)
                target_mask = body_mask(fixed, opt.fg_thr)
                _, source_closure, target_closure, source_valid, target_valid = inverse_consistency(
                    displacement, reverse, source_mask, target_mask,
                    opt.closure_epsilon_px, overlap_aware=True, return_validity=True)
                inverse_rms = 0.5 * (field_rms_px(source_closure, mask=source_valid) +
                                     field_rms_px(target_closure, mask=target_valid))
                foreground = body_mask(fixed, opt.fg_thr)
                negative, folds, minimum = jacobian_values(displacement)[0]
                row = {
                    "patient": patient, "slice_id": slice_id, "phase": phase,
                    "foreground_ncc": float(1.0 - ncc_loss(fixed, warped, mask=foreground).item()),
                    "foreground_mse": float(masked_mse(warped, fixed, foreground).item()),
                    "foreground_ncc_before": float(1.0 - ncc_loss(fixed, moving, mask=foreground).item()),
                    "foreground_mse_before": float(masked_mse(moving, fixed, foreground).item()),
                    "inverse_rms_px": inverse_rms,
                    "neg_ratio": negative, "folds": folds, "min_jac": minimum,
                    "oob_ratio": oob_ratio(displacement),
                }
                for organ in ("heart", "liver"):
                    moving_mask = load_mask(opt.mask_root, patient, phase, slice_id, organ, shape)
                    warped_mask = warp_binary_mask(moving_mask, displacement, transform)
                    metrics = anatomy_metrics(warped_mask, fixed_masks[organ])
                    row.update({f"{organ}_{key}": value for key, value in metrics.items()})
                    before = anatomy_metrics(moving_mask, fixed_masks[organ])
                    row.update({f"{organ}_{key}_before": value for key, value in before.items()})
                    ncc, mse = masked_similarity(fixed, warped, fixed_masks[organ])
                    row[f"{organ}_ncc"], row[f"{organ}_mse"] = ncc, mse
                    ncc0, mse0 = masked_similarity(fixed, moving, fixed_masks[organ])
                    row[f"{organ}_ncc_before"], row[f"{organ}_mse_before"] = ncc0, mse0
                    row[f"{organ}_dice_gain"] = metrics["dice"] - before["dice"]
                    row[f"{organ}_assd_gain_px"] = before["assd_px"] - metrics["assd_px"]
                    row[f"{organ}_hd95_gain_px"] = before["hd95_px"] - metrics["hd95_px"]
                row["foreground_ncc_gain"] = row["foreground_ncc"] - row["foreground_ncc_before"]
                row["foreground_mse_gain"] = row["foreground_mse_before"] - row["foreground_mse"]
                rows.append(row)
    overall = summarize(rows)
    overall.update({"step": step, "mode": opt.mode})
    random.setstate(python_state)
    np.random.set_state(numpy_state)
    torch.set_rng_state(cpu_state)
    torch.cuda.set_rng_state_all(cuda_state)
    model.train()
    return overall, rows


def checkpoint_payload(opt, model, optimizer, step, validation):
    return {
        "version": "XCATPhaseGraphRegistrationV1.1",
        "mode": opt.mode,
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "architecture": {
            "use_ldm": True, "use_motion_film": False,
            "parameterization": "bounded_stationary_velocity",
            "integration": "scaling_and_squaring",
            "integration_steps": opt.integration_steps,
            "velocity_limit": opt.velocity_limit,
        },
        "split": {key: list(value) for key, value in SPLITS.items()},
        "graph": graph_audit()[opt.mode],
        "pairs_per_optimizer_step": 4,
        "ldm_checkpoint": opt.ldm_ckpt,
        "ldm_sha256": sha256(opt.ldm_ckpt),
        "ldm_config": opt.ldm_config,
        "validation": validation,
        "options": vars(opt),
    }


def main():
    opt = options()
    if opt.mode == "reference_only":
        print("[Note] inverse_w is frozen but inactive for reference_only")
    seed_everything(opt.seed)
    rng = random.Random(opt.data_seed)
    save_dir = Path(opt.save_root) / opt.mode
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "protocol.json").write_text(json.dumps({
        "mode": opt.mode, "graph": graph_audit()[opt.mode],
        "split": {key: list(value) for key, value in SPLITS.items()},
        "pairs_per_optimizer_step": 4,
        "initialization": "from_scratch_same_model_seed",
        "test_locked": True,
    }, indent=2), encoding="utf-8")

    train_set = XCATGraphSequenceDataset(opt.data_root, "train", flip=True)
    val_set = XCATGraphSequenceDataset(opt.data_root, "val", flip=False)
    train_loader = Data.DataLoader(train_set, batch_size=opt.bs, shuffle=True,
        num_workers=opt.num_workers, collate_fn=collate_sequences,
        generator=torch.Generator().manual_seed(opt.data_seed))
    val_loader = Data.DataLoader(val_set, batch_size=1, shuffle=False,
        num_workers=opt.num_workers, collate_fn=collate_sequences)
    iterator = iter(train_loader)

    ldm = load_ldm(opt.ldm_config, opt.ldm_ckpt)
    freeze(ldm)
    backbone = LDMMorph(256, 384, 640, 896, use_ldm=True, use_motion_film=False)
    model = LDMSemanticDiffeomorphic(
        backbone, integration_steps=opt.integration_steps,
        velocity_limit=opt.velocity_limit,
    ).cuda()
    transform = SpatialTransform().cuda().eval()
    freeze(transform)
    optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr)
    latent_mse = MSE().loss
    best_score = -float("inf")
    stale_validations = 0
    stop_reason = "maximum_steps"
    for step in range(1, opt.max_steps + 1):
        batch, iterator = next_batch(iterator, train_loader)
        images = batch[0].cuda().float()
        pairs = sampled_directed_pairs(opt.mode, rng)
        optimizer.zero_grad(set_to_none=True)
        losses, metric_rows = [], []
        outputs, source_masks, target_masks = [], [], []
        for source_phase, target_phase in pairs:
            source, target = images[:, source_phase], images[:, target_phase]
            foreground = body_mask(target, opt.fg_thr)
            scores = extract_pair_scores(ldm, source, target, opt.t_enc)
            output = forward_pair(model, transform, source, target, scores)
            with torch.no_grad():
                fixed_latent = ldm.get_first_stage_encoding(ldm.encode_first_stage(target))
            loss, metrics = base_loss(opt, output, target, foreground, ldm,
                                      fixed_latent, latent_mse)
            losses.append(loss)
            metric_rows.append(metrics)
            outputs.append(output)
            source_masks.append(body_mask(source, opt.fg_thr))
            target_masks.append(foreground)
        inverse = losses[0].new_tensor(0.0)
        inverse_rms = 0.0
        if opt.mode != "reference_only":
            inverse_terms, inverse_rms_terms = [], []
            for pair_index in (0, 2):
                term, source_closure, target_closure, source_valid, target_valid = inverse_consistency(
                    outputs[pair_index]["displacement"],
                    outputs[pair_index + 1]["displacement"],
                    source_masks[pair_index], target_masks[pair_index],
                    opt.closure_epsilon_px, overlap_aware=True,
                    return_validity=True)
                inverse_terms.append(term)
                inverse_rms_terms.append(0.5 * (
                    field_rms_px(source_closure, mask=source_valid) +
                    field_rms_px(target_closure, mask=target_valid)))
            inverse = torch.stack(inverse_terms).mean()
            inverse_rms = float(np.mean(inverse_rms_terms))
        total = torch.stack(losses).mean() + (
            0.0 if opt.mode == "reference_only" else opt.inverse_w * inverse)
        total.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), opt.grad_clip)
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError(f"non-finite gradient at step {step}")
        optimizer.step()

        if step == 1 or step % opt.log_interval == 0:
            record = {"step": step, "mode": opt.mode, "loss": float(total.item()),
                      "image_loss": float(torch.stack([row["image"] for row in metric_rows]).mean()),
                      "latent_loss": float(torch.stack([row["latent"] for row in metric_rows]).mean()),
                      "velocity_smooth": float(torch.stack([row["smooth"] for row in metric_rows]).mean()),
                      "inverse_loss": float(inverse.item()),
                      "inverse_rms_px": inverse_rms,
                      "gradient_norm": float(gradient_norm.item()), "edges": str(pairs)}
            append_csv(save_dir / "train_log.csv", record)
            print(record)

        validation = None
        if step % opt.validation_interval == 0 or step == opt.max_steps:
            validation, rows = validate(opt, model, ldm, transform, val_loader, step)
            score = 0.5 * (validation["heart_dice"] + validation["liver_dice"])
            if score > best_score + opt.early_stop_min_delta:
                best_score = score
                stale_validations = 0
                improved = True
            else:
                stale_validations += 1
                improved = False
            validation["selection_score"] = score
            validation["best_selection_score"] = best_score
            validation["stale_validations"] = stale_validations
            validation["selection_improved"] = improved
            append_csv(save_dir / "validation_log.csv", validation)
            with (save_dir / f"validation_step_{step:06d}.json").open("w") as handle:
                json.dump({"summary": validation, "by_phase": summarize_by_phase(rows),
                           "per_pair": rows}, handle, indent=2)
            if improved:
                torch.save(checkpoint_payload(opt, model, optimizer, step, validation),
                           save_dir / "best_val_anatomy.pth")
            print("[Validation]", validation)

        if step % opt.checkpoint_interval == 0 or step == opt.max_steps:
            torch.save(checkpoint_payload(opt, model, optimizer, step, validation),
                       save_dir / f"step_{step:06d}.pth")
        if validation is not None and stale_validations >= opt.early_stop_patience:
            stop_reason = f"no_selection_score_improvement_for_{stale_validations}_validations"
            print(f"[Early stop] step={step} reason={stop_reason}")
            break
    (save_dir / "training_complete.json").write_text(json.dumps({
        "mode": opt.mode, "stopped_step": step, "stop_reason": stop_reason,
        "best_selection_score": best_score,
        "selection_metric": "0.5*(heart_dice+liver_dice)",
        "validation_interval": opt.validation_interval,
        "patience": opt.early_stop_patience,
        "minimum_delta": opt.early_stop_min_delta,
        "primary_checkpoint": "best_val_anatomy.pth",
    }, indent=2), encoding="utf-8")
    print(f"[Done] {save_dir}")


if __name__ == "__main__":
    main()
