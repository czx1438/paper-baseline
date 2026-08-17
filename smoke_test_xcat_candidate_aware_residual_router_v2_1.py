#!/usr/bin/env python3
"""CPU smoke tests for Candidate-Aware Residual Router V2.1."""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from TransModels.XCATSpatialAdaptivePreserveCorrectV1 import (
    SpatialAdaptiveCorrectionOperator as V1Operator,
)
from TransModels.XCATCandidateAwareResidualRouterV2_1 import (
    CandidateAwareSpatialAdaptiveCorrectionOperator as V21Operator,
)


EXPECTED_V1_MODEL_SHA = "64de29b9ccab86341b636a6e62b5044beca92d3ce781312460cf14debfb0486e"
EXPECTED_V1_TRAIN_SHA = "faa9bd6443be2e38ecf0a1e7e5e5df6d1f24822058e12e5b2e95bbd796e62f35"
EXPECTED_ANCHOR_TRAIN_SHA = "028c4f8e70673a06a926c17963a7c84a4100be5e057cd342928c705c4e910b88"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def grad_norm(module):
    total = 0.0
    for p in module.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().double().square().sum())
    return total ** 0.5


def zero_grads(module):
    for p in module.parameters():
        p.grad = None


def compare_common_state(old, new):
    old_state = old.state_dict()
    new_state = new.state_dict()
    missing = [k for k in old_state if k not in new_state]
    assert not missing, missing[:5]
    max_err = 0.0
    for k, v in old_state.items():
        err = float((v - new_state[k]).abs().max())
        max_err = max(max_err, err)
    assert max_err == 0.0, max_err
    return max_err


def main():
    # Historical source lock. Runner also checks this before formal training.
    contracts = {
        "TransModels/XCATSpatialAdaptivePreserveCorrectV1.py": EXPECTED_V1_MODEL_SHA,
        "train_xcat_spatial_adaptive_preserve_correct_v1.py": EXPECTED_V1_TRAIN_SHA,
        "train_xcat_anchor_dose_shuffle_v1.py": EXPECTED_ANCHOR_TRAIN_SHA,
    }
    for path, wanted in contracts.items():
        actual = sha256(path)
        assert actual == wanted, (path, actual, wanted)
    print("[PASS] historical V1 source SHA contract")

    # Same seed + appended-new-modules rule must preserve every V1 parameter bit-exact.
    torch.manual_seed(20260808)
    old = V1Operator(
        decoder_channels=32,
        correction_channels=64,
        expert_count=4,
        router_hidden=32,
        router_cell_size_px=32,
    )
    torch.manual_seed(20260808)
    new = V21Operator(
        decoder_channels=32,
        correction_channels=64,
        expert_count=4,
        router_hidden=32,
        router_cell_size_px=32,
        candidate_rank=8,
    )
    compare_common_state(old, new)
    assert torch.count_nonzero(new.candidate_shared_score.weight) == 0
    assert torch.count_nonzero(new.candidate_shared_score.bias) == 0
    print("[PASS] common V1 initialization is bit-exact; candidate score zero-init")

    # Step0 function must be exactly the V1 function on the same decoder tensor.
    x = torch.randn(2, 32, 64, 64)
    old_control, old_probs, _ = old(x)
    new_control, new_probs, state_probs, delta_logits, audit = new(x)
    assert torch.equal(old_control, new_control)
    assert torch.equal(old_probs, new_probs)
    assert torch.equal(new_probs, state_probs)
    assert torch.count_nonzero(delta_logits) == 0
    assert float(audit["final_vs_state_router_l1"]) == 0.0
    assert float(audit["candidate_delta_logit_rms"]) == 0.0
    assert torch.allclose(new_probs.sum(dim=1), torch.ones_like(new_probs[:, 0]), atol=1e-7)
    print("[PASS] exact nested step0 fallback: V2.1 == V1")

    # Open only the historical correction-flow path identically in old/new.
    # Candidate score is still zero, so all COMMON gradients must remain identical.
    with torch.no_grad():
        weight = torch.linspace(
            -1e-4, 1e-4, old.correction_flow_head[-1].weight.numel()
        ).reshape_as(old.correction_flow_head[-1].weight)
        old.correction_flow_head[-1].weight.copy_(weight)
        new.correction_flow_head[-1].weight.copy_(weight)
        old.correction_flow_head[-1].bias.fill_(1e-5)
        new.correction_flow_head[-1].bias.fill_(1e-5)

    zero_grads(old)
    zero_grads(new)
    old_loss = old(x)[0].sum()
    new_loss = new(x)[0].sum()
    assert torch.allclose(old_loss, new_loss, atol=0.0, rtol=0.0)
    old_loss.backward()
    new_loss.backward()

    old_named = dict(old.named_parameters())
    new_named = dict(new.named_parameters())
    max_grad_err = 0.0
    for name, old_p in old_named.items():
        new_p = new_named[name]
        if old_p.grad is None and new_p.grad is None:
            continue
        assert old_p.grad is not None and new_p.grad is not None, name
        err = float((old_p.grad - new_p.grad).abs().max())
        max_grad_err = max(max_grad_err, err)
    assert max_grad_err < 1e-7, max_grad_err
    # The zero score head itself can now receive a gradient, but projections
    # cannot until the score head becomes nonzero.
    assert grad_norm(new.candidate_shared_score) > 0.0
    assert grad_norm(new.candidate_state_projection) == 0.0
    assert grad_norm(new.candidate_proposal_projection) == 0.0
    print("[PASS] common gradients match V1 while zero candidate score begins learning")

    # Once candidate score is nonzero, context/proposal projections must receive gradient
    # and the final routing must differ from state-only routing.
    with torch.no_grad():
        new.candidate_shared_score.weight.fill_(2e-3)
        new.candidate_shared_score.bias.zero_()
    zero_grads(new)
    control, probs, state_probs, delta_logits, audit = new(x)
    assert float(delta_logits.detach().abs().max()) > 0.0
    assert float(audit["final_vs_state_router_l1"]) > 0.0
    loss = control.sum()
    loss.backward()
    assert grad_norm(new.candidate_state_projection) > 0.0
    assert grad_norm(new.candidate_proposal_projection) > 0.0
    # Expert-common residual offsets are removed explicitly.
    assert torch.allclose(
        delta_logits.mean(dim=1), torch.zeros_like(delta_logits[:, 0]), atol=1e-7
    )
    print("[PASS] context×candidate residual becomes functional and trainable")

    # 8D proposal + full 8x8 outer interaction = 72 channels, matching diagnosis.
    assert new.candidate_interaction_channels == 72
    print("[PASS] 8 + 8x8 = 72 interaction-feature contract")
    print("[PASS] Candidate-Aware Residual Router V2.1 smoke complete")


if __name__ == "__main__":
    main()
