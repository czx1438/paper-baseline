"""Pure helpers for the XCAT expert-proposal / privileged-routing-pressure audit.

This module intentionally has no project imports.  The CPU smoke test can
therefore validate the mathematically important pieces without loading the LDM,
descriptor stack, or XCAT data.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


EPS = 1e-8


def native_vector_field(field: torch.Tensor) -> torch.Tensor:
    """Convert normalized [dy, dx] vectors to native-pixel units.

    The registration project uses align_corners=True coordinates and stores
    displacement/velocity as BCHW with channel 0=dy and channel 1=dx.
    """
    if field.ndim != 4 or field.shape[1] != 2:
        raise ValueError(f"field must be [B,2,H,W], got {tuple(field.shape)}")
    height, width = field.shape[-2:]
    out = field.clone()
    out[:, 0] *= max(height - 1, 1) / 2.0
    out[:, 1] *= max(width - 1, 1) / 2.0
    return out


def soft_dice_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Differentiable foreground Dice loss for privileged diagnostic pressure."""
    if pred.shape != target.shape:
        raise ValueError(f"soft Dice shape mismatch: {tuple(pred.shape)} vs {tuple(target.shape)}")
    pred = pred.float()
    target = target.float()
    dims = tuple(range(1, pred.ndim))
    inter = (pred * target).sum(dim=dims)
    denom = pred.sum(dim=dims) + target.sum(dim=dims)
    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


def normalize_probabilities(probs: torch.Tensor, dim: int = 1) -> torch.Tensor:
    probs = probs.clamp_min(0.0)
    return probs / probs.sum(dim=dim, keepdim=True).clamp_min(EPS)


def upsample_router_probs(probs_low: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    if probs_low.ndim != 4:
        raise ValueError("probs_low must be [B,K,Hr,Wr]")
    probs = F.interpolate(probs_low, size=size, mode="bilinear", align_corners=True)
    return normalize_probabilities(probs, dim=1)


def mix_expert_outputs(
    expert_outputs: torch.Tensor,
    probs_low: torch.Tensor,
) -> torch.Tensor:
    """Spatially mix [B,K,C,H,W] expert outputs using low-grid probabilities."""
    if expert_outputs.ndim != 5:
        raise ValueError("expert_outputs must be [B,K,C,H,W]")
    batch, experts, _, height, width = expert_outputs.shape
    if probs_low.shape[:2] != (batch, experts):
        raise ValueError(
            f"router/expert shape mismatch: experts={tuple(expert_outputs.shape)}, "
            f"router={tuple(probs_low.shape)}"
        )
    probs = upsample_router_probs(probs_low, (height, width))
    return (probs[:, :, None] * expert_outputs).sum(dim=1)


def feature_disagreement_map(expert_features_low: torch.Tensor) -> torch.Tensor:
    """RMS disagreement across expert and channel dimensions per coarse cell.

    Args:
        expert_features_low: [B,K,C,Hr,Wr]
    Returns:
        [B,Hr,Wr]
    """
    if expert_features_low.ndim != 5:
        raise ValueError("expert_features_low must be [B,K,C,Hr,Wr]")
    centered = expert_features_low - expert_features_low.mean(dim=1, keepdim=True)
    return centered.square().mean(dim=(1, 2)).clamp_min(0.0).sqrt()


def vector_disagreement_map(expert_vectors_low: torch.Tensor) -> torch.Tensor:
    """RMS disagreement for [B,K,D,Hr,Wr] functional candidate vectors."""
    if expert_vectors_low.ndim != 5:
        raise ValueError("expert_vectors_low must be [B,K,D,Hr,Wr]")
    centered = expert_vectors_low - expert_vectors_low.mean(dim=1, keepdim=True)
    return centered.square().mean(dim=(1, 2)).clamp_min(0.0).sqrt()


def routing_pressure_from_logit_grad(logit_grad: torch.Tensor) -> torch.Tensor:
    """Per-cell RMS magnitude of privileged loss gradient wrt expert logits."""
    if logit_grad.ndim != 4:
        raise ValueError("logit_grad must be [B,K,Hr,Wr]")
    centered = logit_grad - logit_grad.mean(dim=1, keepdim=True)
    return centered.square().mean(dim=1).clamp_min(0.0).sqrt()


def centered_expert_utility(logit_grad: torch.Tensor) -> torch.Tensor:
    """Negative loss gradient (descent utility), centered over experts.

    Softmax logits are invariant to a common additive offset. Centering makes
    that gauge freedom explicit and is numerically useful for probe targets.
    """
    if logit_grad.ndim != 4:
        raise ValueError("logit_grad must be [B,K,Hr,Wr]")
    utility = -logit_grad
    return utility - utility.mean(dim=1, keepdim=True)


def average_pool_expert_features(
    expert_outputs: torch.Tensor,
    low_hw: Tuple[int, int],
) -> torch.Tensor:
    """Pool [B,K,C,H,W] to [B,K,C,Hr,Wr] without mixing experts."""
    if expert_outputs.ndim != 5:
        raise ValueError("expert_outputs must be [B,K,C,H,W]")
    batch, experts, channels, height, width = expert_outputs.shape
    flat = expert_outputs.reshape(batch * experts, channels, height, width)
    pooled = F.adaptive_avg_pool2d(flat, low_hw)
    return pooled.reshape(batch, experts, channels, *low_hw)


def average_pool_expert_vectors(
    expert_vectors: torch.Tensor,
    low_hw: Tuple[int, int],
) -> torch.Tensor:
    """Pool [B,K,D,H,W] to [B,K,D,Hr,Wr]."""
    return average_pool_expert_features(expert_vectors, low_hw)


def rankdata_average(values: np.ndarray) -> np.ndarray:
    """Average-tie ranks, implemented without SciPy."""
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return np.asarray([], dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks = np.empty(x.size, dtype=np.float64)
    i = 0
    while i < x.size:
        j = i + 1
        while j < x.size and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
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


def top_bottom_quartile_difference(signal: np.ndarray, response: np.ndarray) -> float:
    """Within-sample response(top signal quartile)-response(bottom quartile)."""
    signal = np.asarray(signal, dtype=np.float64).reshape(-1)
    response = np.asarray(response, dtype=np.float64).reshape(-1)
    valid = np.isfinite(signal) & np.isfinite(response)
    signal, response = signal[valid], response[valid]
    if signal.size < 8:
        return float("nan")
    q25, q75 = np.quantile(signal, [0.25, 0.75])
    lo = response[signal <= q25]
    hi = response[signal >= q75]
    if lo.size == 0 or hi.size == 0:
        return float("nan")
    return float(hi.mean() - lo.mean())


def top_quartile_pressure_capture(signal: np.ndarray, pressure: np.ndarray) -> float:
    """Fraction of nonnegative pressure captured by the top signal quartile."""
    signal = np.asarray(signal, dtype=np.float64).reshape(-1)
    pressure = np.asarray(pressure, dtype=np.float64).reshape(-1)
    valid = np.isfinite(signal) & np.isfinite(pressure)
    signal, pressure = signal[valid], np.maximum(pressure[valid], 0.0)
    if signal.size < 8:
        return float("nan")
    total = pressure.sum()
    if total <= 1e-14:
        return float("nan")
    q75 = np.quantile(signal, 0.75)
    return float(pressure[signal >= q75].sum() / total)


def _safe_mean(values: Sequence[float]) -> float:
    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else float("nan")


def cluster_bootstrap_mean(
    values: Sequence[float],
    clusters: Sequence[int],
    seed: int,
    draws: int = 4000,
) -> Dict[str, float]:
    """Cluster bootstrap a macro mean, resampling logical-slice clusters."""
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
    rng = np.random.default_rng(int(seed))
    samples = np.empty(int(draws), dtype=np.float64)
    by_cluster = {c: values[clusters == c] for c in unique}
    for b in range(int(draws)):
        picked = rng.choice(unique, size=unique.size, replace=True)
        # Equal cluster multiplicity followed by pair macro mean, matching the
        # project's clustered bootstrap convention for logical slices.
        assembled = np.concatenate([by_cluster[c] for c in picked])
        samples[b] = np.nanmean(assembled)
    low, high = np.quantile(samples, [0.025, 0.975])
    return {
        "estimate": estimate,
        "ci95_low": float(low),
        "ci95_high": float(high),
        "pairs": int(values.size),
        "clusters": int(unique.size),
        "bootstrap_draws": int(draws),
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
    """Fixed-lambda standardized ridge; supports scalar or multi-output y."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("x must be 2D")
    if y.ndim == 1:
        y = y[:, None]
    if y.ndim != 2 or y.shape[0] != x.shape[0]:
        raise ValueError("y must align with x")
    if x.shape[0] < 2:
        raise ValueError("need at least two training rows")
    mean_x = x.mean(axis=0, keepdims=True)
    scale_x = x.std(axis=0, keepdims=True)
    scale_x[scale_x < 1e-8] = 1.0
    mean_y = y.mean(axis=0, keepdims=True)
    z = (x - mean_x) / scale_x
    yc = y - mean_y
    # Define ridge on the *mean* squared error rather than the unnormalised
    # sum. This is important here because the candidate-aware shared scorer
    # has K times as many scalar training rows as the state-only multi-output
    # probe. Normalising by N keeps the pre-registered lambda comparable
    # across the two probes instead of implicitly weakening candidate ridge
    # regularisation by a factor of K.
    n = float(z.shape[0])
    xtx = (z.T @ z) / n
    xty = (z.T @ yc) / n
    reg = np.eye(xtx.shape[0], dtype=np.float64) * float(ridge_lambda)
    coef = np.linalg.solve(xtx + reg, xty)
    return StandardizedRidge(
        mean_x=mean_x,
        scale_x=scale_x,
        mean_y=mean_y,
        coef=coef,
        ridge_lambda=float(ridge_lambda),
    )


def center_expert_scores(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError("scores must be [N,K]")
    return scores - scores.mean(axis=1, keepdims=True)


def expert_utility_metrics(pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    """Evaluate predicted expert-utility vectors at each coarse cell."""
    pred = center_expert_scores(pred)
    target = center_expert_scores(target)
    if pred.shape != target.shape:
        raise ValueError("pred/target utility shape mismatch")
    n, k = pred.shape
    flat_p, flat_t = pred.reshape(-1), target.reshape(-1)
    # Cosine and dot-product descent alignment are calculated per cell.
    dot = (pred * target).sum(axis=1)
    pn = np.sqrt((pred * pred).sum(axis=1))
    tn = np.sqrt((target * target).sum(axis=1))
    valid_cos = (pn > 1e-12) & (tn > 1e-12)
    cos = np.full(n, np.nan, dtype=np.float64)
    cos[valid_cos] = dot[valid_cos] / (pn[valid_cos] * tn[valid_cos])
    valid_target = tn > 1e-12
    top1 = np.full(n, np.nan, dtype=np.float64)
    top1[valid_target] = (
        np.argmax(pred[valid_target], axis=1)
        == np.argmax(target[valid_target], axis=1)
    ).astype(np.float64)
    alignment = np.full(n, np.nan, dtype=np.float64)
    alignment[valid_target] = (dot[valid_target] > 0).astype(np.float64)
    return {
        "centered_pearson": pearson(flat_p, flat_t),
        "centered_spearman": spearman(flat_p, flat_t),
        "mean_cell_cosine": _safe_mean(cos.tolist()),
        "positive_descent_alignment_fraction": _safe_mean(alignment.tolist()),
        "top_expert_accuracy": _safe_mean(top1.tolist()),
        "cells": int(n),
        "experts": int(k),
    }


def build_candidate_shared_features(
    state: np.ndarray,
    expert_features: np.ndarray,
) -> np.ndarray:
    """Build [N,K,32+64+64] features for a shared per-expert scorer.

    state:           [N,S]
    expert_features: [N,K,C]
    """
    state = np.asarray(state, dtype=np.float64)
    expert_features = np.asarray(expert_features, dtype=np.float64)
    if state.ndim != 2 or expert_features.ndim != 3:
        raise ValueError("state/expert feature dimensions are malformed")
    if state.shape[0] != expert_features.shape[0]:
        raise ValueError("state/expert row count mismatch")
    n, k, _ = expert_features.shape
    mean = expert_features.mean(axis=1, keepdims=True)
    diff = expert_features - mean
    state_rep = np.repeat(state[:, None, :], k, axis=1)
    return np.concatenate((state_rep, expert_features, diff), axis=2)


def oof_loso_ridge_predictions(
    state: np.ndarray,
    expert_features: np.ndarray,
    target_utility: np.ndarray,
    groups: np.ndarray,
    ridge_lambda: float = 1e-2,
) -> Dict[str, np.ndarray]:
    """Leave-one-logical-slice-out state-only and candidate-aware ridge probes.

    The state-only probe is multi-output 32->K, matching a linearized
    state-only expert head.  The candidate-aware probe is a shared scalar ridge
    over [state, Y_k, Y_k-mean(Y)] for every expert, matching the proposed
    shared-score architectural inductive bias.
    """
    state = np.asarray(state, dtype=np.float64)
    expert_features = np.asarray(expert_features, dtype=np.float64)
    target = np.asarray(target_utility, dtype=np.float64)
    groups = np.asarray(groups)
    if state.ndim != 2 or expert_features.ndim != 3 or target.ndim != 2:
        raise ValueError("invalid probe array ranks")
    n, k, _ = expert_features.shape
    if state.shape[0] != n or target.shape != (n, k) or groups.shape[0] != n:
        raise ValueError("probe arrays do not align")
    pred_state = np.full_like(target, np.nan, dtype=np.float64)
    pred_candidate = np.full_like(target, np.nan, dtype=np.float64)
    candidate_features = build_candidate_shared_features(state, expert_features)

    unique_groups = np.unique(groups)
    if unique_groups.size < 2:
        raise ValueError("LOSO requires at least two logical-slice groups")
    for held in unique_groups:
        train = groups != held
        test = groups == held
        if not bool(train.any()) or not bool(test.any()):
            raise RuntimeError("invalid LOSO split")

        state_model = fit_standardized_ridge(
            state[train], target[train], ridge_lambda=ridge_lambda
        )
        pred_state[test] = state_model.predict(state[test])

        x_train = candidate_features[train].reshape(-1, candidate_features.shape[-1])
        y_train = target[train].reshape(-1, 1)
        x_test = candidate_features[test].reshape(-1, candidate_features.shape[-1])
        cand_model = fit_standardized_ridge(x_train, y_train, ridge_lambda=ridge_lambda)
        pred_candidate[test] = cand_model.predict(x_test).reshape(-1, k)

    if not np.isfinite(pred_state).all() or not np.isfinite(pred_candidate).all():
        raise RuntimeError("OOF prediction contains non-finite values")
    return {"state_only": pred_state, "candidate_aware": pred_candidate}
