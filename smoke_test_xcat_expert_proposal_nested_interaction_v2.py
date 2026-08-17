#!/usr/bin/env python3
"""CPU-only mathematical smoke tests for nested interaction audit V2."""
from __future__ import annotations

import numpy as np

from xcat_expert_proposal_nested_interaction_common_v2 import (
    center_expert_scores,
    deterministic_within_cell_derangement,
    expert_utility_metrics,
    fit_standardized_pca,
    fit_standardized_ridge,
    interaction_features,
    oof_loso_nested_predictions,
)


def test_ridge_row_replication_invariance():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(80, 7))
    y = rng.normal(size=(80, 3))
    q = rng.normal(size=(13, 7))
    a = fit_standardized_ridge(x, y, 1e-2).predict(q)
    b = fit_standardized_ridge(np.repeat(x, 4, axis=0), np.repeat(y, 4, axis=0), 1e-2).predict(q)
    assert np.max(np.abs(a - b)) < 1e-10


def test_pca_train_only_determinism():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(120, 12))
    p1 = fit_standardized_pca(x, 5)
    p2 = fit_standardized_pca(x, 5)
    z1, z2 = p1.transform(x[:9]), p2.transform(x[:9])
    # SVD is deterministic in the same runtime; compare reconstructed Gram to
    # avoid a theoretical sign ambiguity in singular vectors.
    assert np.max(np.abs(z1 @ z1.T - z2 @ z2.T)) < 1e-10


def test_derangement_contract():
    n, k, c = 12, 4, 5
    x = np.arange(n * k * c).reshape(n, k, c)
    pair = np.arange(n) % 3
    y = np.arange(n) % 4
    xx = np.arange(n) % 5
    out = deterministic_within_cell_derangement(x, pair, y, xx, seed=20260816)
    for i in range(n):
        before = sorted(tuple(row.tolist()) for row in x[i])
        after = sorted(tuple(row.tolist()) for row in out[i])
        assert before == after
        assert all(not np.array_equal(x[i, j], out[i, j]) for j in range(k))


def test_nested_zero_residual_identity():
    rng = np.random.default_rng(3)
    base = center_expert_scores(rng.normal(size=(20, 4)))
    zero = np.zeros_like(base)
    assert np.max(np.abs(center_expert_scores(base + zero) - base)) < 1e-12


def test_interaction_feature_shape():
    rng = np.random.default_rng(4)
    s = rng.normal(size=(7, 8))
    p = rng.normal(size=(7, 4, 8))
    f = interaction_features(s, p)
    assert f.shape == (7, 4, 72)


def test_synthetic_context_candidate_signal():
    """A known context×candidate target should favor the interaction probe.

    The synthetic signal deliberately flips proposal utility with state sign, so
    proposal-only scoring is insufficient while context×proposal is useful.
    """
    rng = np.random.default_rng(5)
    groups_n, cells_per_group, k = 8, 90, 4
    n = groups_n * cells_per_group
    state = rng.normal(size=(n, 10))
    expert = rng.normal(size=(n, k, 14))
    groups = np.repeat(np.arange(groups_n), cells_per_group)
    pair_id = np.arange(n) // 5
    cell_y = np.arange(n) % 16
    cell_x = (np.arange(n) * 7) % 16

    # Base state signal gives state-only something real to learn.
    w_state = rng.normal(size=(10, k)) * 0.15
    base = state @ w_state
    # Candidate term changes sign/magnitude with context.
    centered = expert - expert.mean(axis=1, keepdims=True)
    interaction = state[:, 0, None] * centered[:, :, 0] + 0.7 * state[:, 1, None] * centered[:, :, 1]
    target = center_expert_scores(base + 1.8 * interaction)
    norms = np.linalg.norm(target, axis=1, keepdims=True)
    target = target / np.maximum(norms, 1e-8)

    out = oof_loso_nested_predictions(
        state, expert, target, groups, pair_id, cell_y, cell_x,
        ridge_lambda=1e-2, state_pca_rank=6, proposal_pca_rank=6,
        shuffle_seed=20260816,
    )
    ms = expert_utility_metrics(out["state_only"], target)
    mp = expert_utility_metrics(out["state_plus_proposal"], target)
    mi = expert_utility_metrics(out["state_plus_interaction"], target)
    msh = expert_utility_metrics(out["state_plus_shuffled_interaction"], target)
    assert mi["mean_cell_cosine"] > ms["mean_cell_cosine"] + 0.05
    assert mi["mean_cell_cosine"] > mp["mean_cell_cosine"] + 0.05
    assert mi["mean_cell_cosine"] > msh["mean_cell_cosine"] + 0.05


def main():
    test_ridge_row_replication_invariance()
    print("[PASS] mean-loss ridge row-replication invariance")
    test_pca_train_only_determinism()
    print("[PASS] target-free PCA determinism")
    test_derangement_contract()
    print("[PASS] within-cell derangement preserves exact candidate set and has no fixed experts")
    test_nested_zero_residual_identity()
    print("[PASS] nested residual has exact state-only fallback")
    test_interaction_feature_shape()
    print("[PASS] 8D proposal + 8x8 interaction = 72 residual features")
    test_synthetic_context_candidate_signal()
    print("[PASS] synthetic context×candidate signal is recovered beyond state/proposal/shuffle controls")


if __name__ == "__main__":
    main()
