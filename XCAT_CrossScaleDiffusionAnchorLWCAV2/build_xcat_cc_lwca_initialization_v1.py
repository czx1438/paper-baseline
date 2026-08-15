#!/usr/bin/env python3
"""Create one bit-exact initialization shared by all five CC-LWCA groups."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from TransModels.LDMMorph import LDMMorph
from TransModels.XCATCorrespondenceConditionedLWCAV1 import (
    CorrespondenceConditionedDiffeomorphic,
    CorrespondenceConditionedLDMMorph,
)
from xcat_geometry_descriptor_common_v1 import sha256
from xcat_registration_runtime_v1 import seed_everything


def options():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent_descriptor_ckpt", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--reference_initial_checkpoint", required=True)
    parser.add_argument("--seed", type=int, default=20260808)
    parser.add_argument("--integration_steps", type=int, default=6)
    parser.add_argument("--velocity_limit", type=float, default=.25)
    return parser.parse_args()


def main():
    opt = options()
    output = Path(opt.output)
    parent_hash = sha256(opt.parent_descriptor_ckpt)
    contract = {
        "version": "XCATCrossScaleDiffusionAnchorLWCAExactInitializationV2.0",
        "seed": opt.seed,
        "fine_channels": int(torch.load(
            opt.parent_descriptor_ckpt, map_location="cpu"
        )["adapter_config"]["descriptor_channels"][0]),
        "integration_steps": opt.integration_steps,
        "velocity_limit": opt.velocity_limit,
        "parent_descriptor_sha256": parent_hash,
        "pair_score_channels": 256,
        "finest_query_source": "explicit_fixed_raw_ldm_plus_pair_swin_context",
        "context_query_zero_initialized": True,
        "training_origin": "random_step0_no_registration_continuation",
        "finest_kv_source": "explicit_moving_raw_ldm_at_correspondence_candidates",
        "pair_ldm_finest_bypass": False,
    }
    if output.is_file():
        existing = torch.load(output, map_location="cpu")
        for key, value in contract.items():
            if existing.get(key) != value:
                raise RuntimeError(f"existing shared initialization mismatches {key}")
        reused = True
    else:
        seed_everything(opt.seed)
        base = LDMMorph(256, 384, 640, 896, use_ldm=True, use_motion_film=False)
        wrapped = CorrespondenceConditionedLDMMorph(
            base, "original_lgca", pair_score_channels=256
        )
        model = CorrespondenceConditionedDiffeomorphic(
            wrapped, opt.integration_steps, opt.velocity_limit
        ).cpu()
        context_weight = model.backbone.finest_fusion.semantic_attention.context_query.weight
        if torch.count_nonzero(context_weight).item() != 0:
            raise RuntimeError("Swin context query projection is not exactly zero initialized")
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save({**contract, "model_state_dict": model.state_dict()}, output)
        reused = False

    reference_path = Path(opt.reference_initial_checkpoint)
    if not reference_path.is_file():
        raise FileNotFoundError(reference_path)
    candidate = torch.load(output, map_location="cpu")["model_state_dict"]
    reference_payload = torch.load(reference_path, map_location="cpu")
    reference = reference_payload["model_state_dict"]
    if tuple(candidate) != tuple(reference):
        raise RuntimeError("V2 and selected V1/V1.1 step-0 state keys differ")
    unequal = [key for key in candidate if not torch.equal(candidate[key], reference[key])]
    if unequal:
        raise RuntimeError(
            "V2 and selected V1/V1.1 step-0 are not bit-exact; first unequal "
            f"tensor={unequal[0]} total={len(unequal)}"
        )
    manifest = {
        **contract,
        "initial_checkpoint_sha256": sha256(output),
        "reference_initial_checkpoint": str(reference_path),
        "reference_initial_checkpoint_sha256": sha256(reference_path),
        "cross_version_step0_bit_exact": True,
        "compared_tensor_count": len(candidate),
        "reused": reused,
    }
    output.with_suffix(output.suffix + ".json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
