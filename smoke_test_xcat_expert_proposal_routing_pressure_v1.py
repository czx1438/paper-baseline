#!/usr/bin/env python3
"""CPU smoke tests for the proposal/routing-pressure audit math."""
from __future__ import annotations

import numpy as np
import torch

from xcat_expert_proposal_routing_pressure_common_v1 import (
    centered_expert_utility,
    expert_utility_metrics,
    feature_disagreement_map,
    fit_standardized_ridge,
    mix_expert_outputs,
    oof_loso_ridge_predictions,
    routing_pressure_from_logit_grad,
    soft_dice_loss,
    vector_disagreement_map,
)


def test_spatial_mixture_contract():
    torch.manual_seed(1)
    b, k, c, h, w = 1, 4, 3, 8, 8
    experts = torch.randn(b, k, c, h, w)
    probs = torch.full((b, k, 2, 2), 0.25)
    mixed = mix_expert_outputs(experts, probs)
    expected = experts.mean(dim=1)
    if not torch.allclose(mixed, expected, atol=1e-7, rtol=1e-6):
        raise AssertionError("uniform mixture contract failed")

    onehot = torch.zeros((b, k, 2, 2))
    onehot[:, 2] = 1.0
    selected = mix_expert_outputs(experts, onehot)
    if not torch.allclose(selected, experts[:, 2], atol=1e-7, rtol=1e-6):
        raise AssertionError("one-hot expert selection contract failed")


def test_disagreement_contract():
    base = torch.randn(1, 1, 5, 3, 3)
    identical = base.repeat(1, 4, 1, 1, 1)
    if float(feature_disagreement_map(identical).abs().max()) > 1e-7:
        raise AssertionError("identical expert features must have zero disagreement")
    vectors = torch.randn(1, 1, 2, 3, 3).repeat(1, 4, 1, 1, 1)
    if float(vector_disagreement_map(vectors).abs().max()) > 1e-7:
        raise AssertionError("identical expert vectors must have zero disagreement")


def test_privileged_logit_gradient_contract():
    torch.manual_seed(2)
    logits = torch.randn(1, 4, 2, 2, requires_grad=True)
    expert_scalar = torch.tensor([0.0, 1.0, 2.0, 3.0]).view(1, 4, 1, 1)
    probs = logits.softmax(dim=1)
    mixed = (probs * expert_scalar).sum(dim=1)
    loss = ((mixed - 2.6) ** 2).mean()
    grad = torch.autograd.grad(loss, logits)[0]
    utility = centered_expert_utility(grad)
    pressure = routing_pressure_from_logit_grad(grad)
    # Softmax gauge: expert-logit gradients sum to ~zero per cell.
    if float(grad.sum(dim=1).abs().max()) > 1e-6:
        raise AssertionError("softmax logit gradient must sum to zero across experts")
    if float(utility.sum(dim=1).abs().max()) > 1e-6:
        raise AssertionError("centered utility must sum to zero across experts")
    if not torch.isfinite(pressure).all() or float(pressure.max()) <= 0:
        raise AssertionError("privileged routing pressure must be finite and nonzero")


def test_soft_dice():
    target = torch.zeros(1, 1, 8, 8)
    target[..., 2:6, 2:6] = 1.0
    perfect = target.clone()
    wrong = torch.zeros_like(target)
    if float(soft_dice_loss(perfect, target)) > 1e-6:
        raise AssertionError("perfect soft Dice should have near-zero loss")
    if float(soft_dice_loss(wrong, target)) < 0.9:
        raise AssertionError("empty prediction should have high Dice loss")



def test_mean_loss_ridge_duplicate_invariance():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(80, 7))
    y = rng.normal(size=(80, 3))
    probe = rng.normal(size=(13, 7))
    base = fit_standardized_ridge(x, y, ridge_lambda=1e-2).predict(probe)
    repeated = fit_standardized_ridge(
        np.repeat(x, 4, axis=0),
        np.repeat(y, 4, axis=0),
        ridge_lambda=1e-2,
    ).predict(probe)
    if not np.allclose(base, repeated, atol=1e-10, rtol=1e-9):
        raise AssertionError(
            "mean-loss ridge must be invariant to exact row duplication; "
            "otherwise candidate Kx row expansion changes effective regularisation"
        )

def test_candidate_aware_loso_probe():
    rng = np.random.default_rng(3)
    groups = np.repeat(np.arange(6), 30)
    n = groups.size
    k = 4
    state = rng.normal(size=(n, 3))
    expert = rng.normal(size=(n, k, 5))
    # Target depends on candidate-specific proposal content, not state.
    target = expert[..., 0] + 0.25 * expert[..., 1]
    target = target - target.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(target, axis=1, keepdims=True)
    target = target / np.maximum(norm, 1e-8)
    oof = oof_loso_ridge_predictions(
        state, expert, target, groups, ridge_lambda=1e-2
    )
    state_metrics = expert_utility_metrics(oof["state_only"], target)
    cand_metrics = expert_utility_metrics(oof["candidate_aware"], target)
    if cand_metrics["mean_cell_cosine"] < 0.9:
        raise AssertionError(f"candidate-aware synthetic recovery too weak: {cand_metrics}")
    if cand_metrics["mean_cell_cosine"] <= state_metrics["mean_cell_cosine"] + 0.5:
        raise AssertionError(
            "candidate-aware probe must materially beat state-only on candidate-generated target"
        )


def main():
    test_spatial_mixture_contract()
    test_disagreement_contract()
    test_privileged_logit_gradient_contract()
    test_soft_dice()
    test_mean_loss_ridge_duplicate_invariance()
    test_candidate_aware_loso_probe()
    print("[PASS] spatial expert mixture contract")
    print("[PASS] expert disagreement contract")
    print("[PASS] privileged logit-gradient/utility contract")
    print("[PASS] soft Heart-Dice objective contract")
    print("[PASS] mean-loss ridge row-duplication invariance")
    print("[PASS] LOSO candidate-aware probe contract")


if __name__ == "__main__":
    main()
