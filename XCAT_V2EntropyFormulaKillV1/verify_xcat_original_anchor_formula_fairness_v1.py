#!/usr/bin/env python3
import argparse
import hashlib
import json
from pathlib import Path

import torch

EXPECTED = {
    "graph_mode": "bidirectional_reference",
    "model_seed": 20260808,
    "data_seed": 20260809,
    "smth_labda": 0.4,
    "inverse_w": 0.002,
}


def read(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    options = payload.get("options", {})
    merged = dict(options)
    merged.update(payload)
    return merged


def state_hash(path):
    payload = torch.load(path, map_location="cpu")
    state = payload["model_state_dict"]
    digest = hashlib.sha256()
    for name in sorted(state):
        digest.update(name.encode("utf-8"))
        digest.update(state[name].detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", required=True)
    parser.add_argument("--original_initial", required=True)
    parser.add_argument("--candidate_initial", required=True)
    parser.add_argument("--anchor1", required=True)
    parser.add_argument("--anchor2", required=True)
    parser.add_argument("--hard_release")
    parser.add_argument("--absolute_weighting")
    opt = parser.parse_args()
    paths = {
        "original": opt.original,
        "anchor1": opt.anchor1,
        "anchor2": opt.anchor2,
        "hard_release": opt.hard_release,
        "absolute_weighting": opt.absolute_weighting,
    }
    reports = {}
    for name, path in paths.items():
        if path is None:
            continue
        p = read(path)
        for key, expected in EXPECTED.items():
            actual = p.get(key)
            if actual is not None and actual != expected:
                raise RuntimeError(f"{name}: {key} mismatch: {actual} != {expected}")
        reports[name] = {
            "method": p.get("method"),
            "anchor_mode": p.get("anchor_mode", "none"),
            "initial_checkpoint_file_sha256": p.get("initial_checkpoint_sha256"),
            **{key: p.get(key) for key in EXPECTED},
        }
    if reports["original"]["method"] != "original_lgca":
        raise RuntimeError("the Original reference is not original_lgca")
    original_state = state_hash(opt.original_initial)
    candidate_state = state_hash(opt.candidate_initial)
    if original_state != candidate_state:
        raise RuntimeError("Original and candidate step0 model tensors differ")
    print(json.dumps({
        "status": "passed",
        "interpretation": (
            "shared initialization/data/base-loss protocol passed; intended "
            "architecture and Anchor-formula differences remain experimental variables"
        ),
        "shared_model_state_dict_sha256": original_state,
        "model_state_dict_bit_exact": True,
        "runs": reports,
    }, indent=2))


if __name__ == "__main__":
    main()
