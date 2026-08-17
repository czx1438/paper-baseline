"""Pure NumPy helpers for nested candidate-interaction routing observability audit.

No project imports, no masks, no model weights.  The formal audit consumes the
frozen feature cache produced by XCATExpertProposalRoutingPressureAuditV1.0.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np


EPS = 1e-8


def rankdata_average(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return np.asarray([], dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    sx = x[order]
    ranks = np.empty(x.size, dtype=np.float64)
    i = 0
    while i < x.size:
        j = i + 1
        while j < x.size and sx[j] == sx[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if x.size < 3:
        return float("nan")
    x = x - x.mean()
    y = y - y.mean()
    sx = float(np.sqrt(np.dot(x, x)))
    sy = float(np.sqrt(np.dot(y, y)))
    if sx <= 1e-14 or sy <= 1e-14:
        return float("nan")
    return float(np.dot(x, y) / (sx * sy))


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if x.size < 3:
        return float("nan")
    return pearson(rankdata_average(x), rankdata_average(y))


def safe_mean(values: Sequence[float]) -> float:
    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else float("nan")


def center_expert_scores(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError("scores must be [N,K]")
    return scores - scores.mean(axis=1, keepdims=True)


def expert_utility_metrics(pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    pred = center_expert_scores(pred)
    target = center_expert_scores(target)
    if pred.shape != target.shape:
        raise ValueError("pred/target shape mismatch")
    n, k = pred.shape
    dot = (pred * target).sum(axis=1)
    pn = np.sqrt((pred * pred).sum(axis=1))
    tn = np.sqrt((target * target).sum(axis=1))
    valid = tn > 1e-12
    cos = np.full(n, np.nan, dtype=np.float64)
    valid_cos = valid & (pn > 1e-12)
    cos[valid_cos] = dot[valid_cos] / (pn[valid_cos] * tn[valid_cos])
    alignment = np.full(n, np.nan, dtype=np.float64)
    alignment[valid] = (dot[valid] > 0).astype(np.float64)
    top1 = np.full(n, np.nan, dtype=np.float64)
    top1[valid] = (
        np.argmax(pred[valid], axis=1) == np.argmax(target[valid], axis=1)
    ).astype(np.float64)
    return {
        "centered_pearson": pearson(pred.reshape(-1), target.reshape(-1)),
        "centered_spearman": spearman(pred.reshape(-1), target.reshape(-1)),
        "mean_cell_cosine": safe_mean(cos.tolist()),
        "positive_descent_alignment_fraction": safe_mean(alignment.tolist()),
        "top_expert_accuracy": safe_mean(top1.tolist()),
        "cells": int(n),
        "experts": int(k),
    }


@dataclass
class StandardizedRidge:
    mean_x: np.ndarray
    scale_x: np.ndarray
    mean_y: np.ndarray
    coef: np.ndarray
    ridge_lambda: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        z = (x - self.mean_x) / self.scale_x
        return z @ self.coef + self.mean_y


def fit_standardized_ridge(
    x: np.ndarray,
    y: np.ndarray,
    ridge_lambda: float = 1e-2,
) -> StandardizedRidge:
    """Ridge on mean squared error, so row replication does not alter lambda."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("x must be 2D")
    if y.ndim == 1:
        y = y[:, None]
    if y.ndim != 2 or y.shape[0] != x.shape[0]:
        raise ValueError("y must align with x")
    if x.shape[0] < 2:
        raise ValueError("need at least two rows")
    mean_x = x.mean(axis=0, keepdims=True)
    scale_x = x.std(axis=0, keepdims=True)
    scale_x[scale_x < 1e-8] = 1.0
    mean_y = y.mean(axis=0, keepdims=True)
    z = (x - mean_x) / scale_x
    yc = y - mean_y
    n = float(z.shape[0])
    xtx = (z.T @ z) / n
    xty = (z.T @ yc) / n
    reg = np.eye(xtx.shape[0], dtype=np.float64) * float(ridge_lambda)
    coef = np.linalg.solve(xtx + reg, xty)
    return StandardizedRidge(mean_x, scale_x, mean_y, coef, float(ridge_lambda))


@dataclass
class StandardizedPCA:
    mean_x: np.ndarray
    scale_x: np.ndarray
    components: np.ndarray

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        z = (x - self.mean_x) / self.scale_x
        return z @ self.components.T


def fit_standardized_pca(x: np.ndarray, rank: int) -> StandardizedPCA:
    """Target-free train-fold PCA after per-channel standardization."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError("PCA input must be [N,D] with N>=2")
    rank = int(rank)
    if rank <= 0 or rank > min(x.shape[0] - 1, x.shape[1]):
        raise ValueError(f"invalid PCA rank {rank} for {x.shape}")
    mean_x = x.mean(axis=0, keepdims=True)
    scale_x = x.std(axis=0, keepdims=True)
    scale_x[scale_x < 1e-8] = 1.0
    z = (x - mean_x) / scale_x
    # Only the right singular vectors are needed.  Sign ambiguity is harmless
    # because train/test use the same fitted components within each outer fold.
    _, _, vt = np.linalg.svd(z, full_matrices=False)
    components = vt[:rank].copy()
    return StandardizedPCA(mean_x, scale_x, components)


def centered_proposals(expert_features: np.ndarray) -> np.ndarray:
    expert_features = np.asarray(expert_features, dtype=np.float64)
    if expert_features.ndim != 3:
        raise ValueError("expert_features must be [N,K,C]")
    return expert_features - expert_features.mean(axis=1, keepdims=True)


def deterministic_within_cell_derangement(
    expert_features: np.ndarray,
    pair_id: np.ndarray,
    cell_y: np.ndarray,
    cell_x: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Within-cell cyclic derangement; preserves each cell's proposal set exactly.

    The non-zero shift is a deterministic hash of pair/cell coordinates.  It
    varies across cells so a globally fixed inverse expert permutation cannot
    trivially undo the control.
    """
    x = np.asarray(expert_features)
    pair_id = np.asarray(pair_id, dtype=np.int64)
    cell_y = np.asarray(cell_y, dtype=np.int64)
    cell_x = np.asarray(cell_x, dtype=np.int64)
    if x.ndim != 3:
        raise ValueError("expert_features must be [N,K,C]")
    n, k, _ = x.shape
    if k < 2:
        raise ValueError("need K>=2")
    if not (pair_id.shape == cell_y.shape == cell_x.shape == (n,)):
        raise ValueError("cell metadata shapes do not align")
    out = np.empty_like(x)
    for i in range(n):
        h = (
            int(seed) * 1000003
            + int(pair_id[i]) * 9176
            + int(cell_y[i]) * 131
            + int(cell_x[i]) * 17
        )
        shift = 1 + (h % (k - 1))
        out[i] = np.roll(x[i], shift=shift, axis=0)
    return out


def pca_project_expert_centered(
    pca: StandardizedPCA,
    centered: np.ndarray,
) -> np.ndarray:
    centered = np.asarray(centered, dtype=np.float64)
    n, k, c = centered.shape
    z = pca.transform(centered.reshape(n * k, c))
    return z.reshape(n, k, -1)


def proposal_only_features(proposal_pc: np.ndarray) -> np.ndarray:
    if proposal_pc.ndim != 3:
        raise ValueError("proposal_pc must be [N,K,R]")
    return np.asarray(proposal_pc, dtype=np.float64)


def interaction_features(state_pc: np.ndarray, proposal_pc: np.ndarray) -> np.ndarray:
    """Shared residual features [proposal, vec(state outer proposal)]."""
    state_pc = np.asarray(state_pc, dtype=np.float64)
    proposal_pc = np.asarray(proposal_pc, dtype=np.float64)
    if state_pc.ndim != 2 or proposal_pc.ndim != 3:
        raise ValueError("state/proposal PCA arrays have wrong ranks")
    n, k, rp = proposal_pc.shape
    if state_pc.shape[0] != n:
        raise ValueError("state/proposal row mismatch")
    rs = state_pc.shape[1]
    outer = (
        state_pc[:, None, :, None] * proposal_pc[:, :, None, :]
    ).reshape(n, k, rs * rp)
    return np.concatenate((proposal_pc, outer), axis=2)


def _fit_shared_scalar_residual(
    features_train: np.ndarray,
    residual_target_train: np.ndarray,
    features_test: np.ndarray,
    ridge_lambda: float,
) -> np.ndarray:
    n, k, d = features_train.shape
    if residual_target_train.shape != (n, k):
        raise ValueError("residual target mismatch")
    model = fit_standardized_ridge(
        features_train.reshape(n * k, d),
        residual_target_train.reshape(n * k, 1),
        ridge_lambda=ridge_lambda,
    )
    nt = features_test.shape[0]
    return model.predict(features_test.reshape(nt * k, d)).reshape(nt, k)


def oof_loso_nested_predictions(
    state: np.ndarray,
    expert_features: np.ndarray,
    target_utility: np.ndarray,
    groups: np.ndarray,
    pair_id: np.ndarray,
    cell_y: np.ndarray,
    cell_x: np.ndarray,
    ridge_lambda: float = 1e-2,
    state_pca_rank: int = 8,
    proposal_pca_rank: int = 8,
    shuffle_seed: int = 20260816,
) -> Dict[str, np.ndarray]:
    """Nested LOSO probes with a strict state-only fallback.

    Outputs:
      state_only
      state_plus_proposal
      state_plus_interaction
      state_plus_shuffled_interaction

    For each held logical slice:
    1) fit the original 32->K state-only ridge on the remaining slices;
    2) freeze that prediction as the baseline;
    3) fit a *shared scalar residual* to the remaining target residual;
    4) add the residual to the state prediction on the held slice.

    Candidate interaction uses target-free train-fold PCA and explicit bilinear
    state x proposal features.  The shuffled control has exactly the same
    feature dimension and fitting protocol, but the expert proposal assigned to
    each expert is deranged independently within each cell.
    """
    state = np.asarray(state, dtype=np.float64)
    expert_features = np.asarray(expert_features, dtype=np.float64)
    target = center_expert_scores(np.asarray(target_utility, dtype=np.float64))
    groups = np.asarray(groups)
    pair_id = np.asarray(pair_id)
    cell_y = np.asarray(cell_y)
    cell_x = np.asarray(cell_x)
    if state.ndim != 2 or expert_features.ndim != 3 or target.ndim != 2:
        raise ValueError("invalid array ranks")
    n, k, c = expert_features.shape
    if state.shape[0] != n or target.shape != (n, k) or groups.shape != (n,):
        raise ValueError("probe arrays do not align")
    if pair_id.shape != (n,) or cell_y.shape != (n,) or cell_x.shape != (n,):
        raise ValueError("cell metadata does not align")

    pred_state = np.full_like(target, np.nan)
    pred_proposal = np.full_like(target, np.nan)
    pred_interaction = np.full_like(target, np.nan)
    pred_shuffled = np.full_like(target, np.nan)

    centered = centered_proposals(expert_features)
    shuffled = deterministic_within_cell_derangement(
        centered, pair_id, cell_y, cell_x, seed=shuffle_seed
    )

    unique_groups = np.unique(groups)
    if unique_groups.size < 2:
        raise ValueError("LOSO requires >=2 groups")

    for held in unique_groups:
        train = groups != held
        test = groups == held
        if not train.any() or not test.any():
            raise RuntimeError("invalid LOSO split")

        # Baseline state-only model exactly matches the V1 diagnostic family.
        state_model = fit_standardized_ridge(
            state[train], target[train], ridge_lambda=ridge_lambda
        )
        base_train = center_expert_scores(state_model.predict(state[train]))
        base_test = center_expert_scores(state_model.predict(state[test]))
        pred_state[test] = base_test
        residual_train = target[train] - base_train

        # PCA is fit on outer-training mask-free features only; never on target.
        state_pca = fit_standardized_pca(state[train], rank=state_pca_rank)
        state_train_pc = state_pca.transform(state[train])
        state_test_pc = state_pca.transform(state[test])

        proposal_pca = fit_standardized_pca(
            centered[train].reshape(-1, c), rank=proposal_pca_rank
        )
        prop_train_pc = pca_project_expert_centered(proposal_pca, centered[train])
        prop_test_pc = pca_project_expert_centered(proposal_pca, centered[test])
        shuf_train_pc = pca_project_expert_centered(proposal_pca, shuffled[train])
        shuf_test_pc = pca_project_expert_centered(proposal_pca, shuffled[test])

        # Proposal-only nested residual: controls whether raw candidate content
        # helps without state x candidate interaction.
        prop_resid_test = _fit_shared_scalar_residual(
            proposal_only_features(prop_train_pc), residual_train,
            proposal_only_features(prop_test_pc), ridge_lambda,
        )
        pred_proposal[test] = center_expert_scores(base_test + prop_resid_test)

        # Actual interaction-aware candidate residual.
        int_resid_test = _fit_shared_scalar_residual(
            interaction_features(state_train_pc, prop_train_pc), residual_train,
            interaction_features(state_test_pc, prop_test_pc), ridge_lambda,
        )
        pred_interaction[test] = center_expert_scores(base_test + int_resid_test)

        # Same parameter count / protocol, but wrong within-cell candidate-to-
        # expert assignment.  This controls for added residual capacity.
        shuf_resid_test = _fit_shared_scalar_residual(
            interaction_features(state_train_pc, shuf_train_pc), residual_train,
            interaction_features(state_test_pc, shuf_test_pc), ridge_lambda,
        )
        pred_shuffled[test] = center_expert_scores(base_test + shuf_resid_test)

    outputs = {
        "state_only": pred_state,
        "state_plus_proposal": pred_proposal,
        "state_plus_interaction": pred_interaction,
        "state_plus_shuffled_interaction": pred_shuffled,
    }
    for name, value in outputs.items():
        if not np.isfinite(value).all():
            raise RuntimeError(f"{name} OOF prediction contains non-finite values")
    return outputs


def cluster_bootstrap_mean(
    values: Sequence[float],
    clusters: Sequence[int],
    seed: int,
    draws: int = 4000,
) -> Dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    clusters = np.asarray(clusters)
    valid = np.isfinite(values)
    values, clusters = values[valid], clusters[valid]
    unique = np.unique(clusters)
    if values.size == 0 or unique.size == 0:
        return {
            "estimate": float("nan"), "ci95_low": float("nan"),
            "ci95_high": float("nan"), "pairs": 0, "clusters": 0,
        }
    estimate = float(values.mean())
    by_cluster = {c: values[clusters == c] for c in unique}
    rng = np.random.default_rng(int(seed))
    samples = np.empty(int(draws), dtype=np.float64)
    for b in range(int(draws)):
        picked = rng.choice(unique, size=unique.size, replace=True)
        assembled = np.concatenate([by_cluster[c] for c in picked])
        samples[b] = np.nanmean(assembled)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return {
        "estimate": estimate,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "pairs": int(values.size),
        "clusters": int(unique.size),
        "bootstrap_draws": int(draws),
    }
