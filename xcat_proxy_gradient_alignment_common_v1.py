"""Math helpers for XCAT V2.1 proxy-gradient alignment diagnostics.

This module is intentionally independent of the registration project so its
losses/alignment statistics can be smoke-tested without loading the LDM stack.
All anatomy masks remain outside this module; the caller decides which tensor
is a privileged reference and which losses are mask-free proxies.
"""
from __future__ import annotations

from typing import Dict, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F


EPS = 1e-8


def _as_bchw(x: torch.Tensor, name: str) -> torch.Tensor:
    if not torch.is_tensor(x):
        raise TypeError(f"{name} must be a torch.Tensor")
    if x.ndim != 4:
        raise ValueError(f"{name} must be BCHW, got {tuple(x.shape)}")
    if not torch.is_floating_point(x):
        x = x.float()
    return x


def _weight_like(mask: torch.Tensor | None, reference: torch.Tensor) -> torch.Tensor:
    reference = _as_bchw(reference, "reference")
    if mask is None:
        return torch.ones(
            (reference.shape[0], 1, reference.shape[-2], reference.shape[-1]),
            device=reference.device,
            dtype=reference.dtype,
        )
    if not torch.is_tensor(mask):
        mask = torch.as_tensor(mask, device=reference.device)
    if mask.ndim == 2:
        mask = mask[None, None]
    elif mask.ndim == 3:
        mask = mask[:, None]
    if mask.ndim != 4:
        raise ValueError(f"mask must be HW/BHW/BCHW, got {tuple(mask.shape)}")
    if mask.shape[0] not in (1, reference.shape[0]):
        raise ValueError("mask batch dimension is incompatible with reference")
    if mask.shape[1] not in (1, reference.shape[1]):
        raise ValueError("mask channel dimension is incompatible with reference")
    if tuple(mask.shape[-2:]) != tuple(reference.shape[-2:]):
        raise ValueError("mask spatial shape is incompatible with reference")
    return mask.to(device=reference.device, dtype=reference.dtype).clamp_min(0.0)


def masked_mean(value: torch.Tensor, mask: torch.Tensor | None, eps: float = EPS) -> torch.Tensor:
    value = _as_bchw(value, "value")
    weight = _weight_like(mask, value)
    if weight.shape[1] == 1 and value.shape[1] != 1:
        weight = weight.expand(-1, value.shape[1], -1, -1)
    denom = weight.sum().clamp_min(eps)
    return (value * weight).sum() / denom


def _reflect_pad_1(x: torch.Tensor) -> torch.Tensor:
    mode = "reflect" if x.shape[-2] > 1 and x.shape[-1] > 1 else "replicate"
    return F.pad(x, (1, 1, 1, 1), mode=mode)


def image_gradients(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable Sobel x/y gradients for BCHW tensors."""
    x = _as_bchw(x, "x")
    c = x.shape[1]
    kx = x.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
    ky = kx.t().contiguous()
    kx = kx.view(1, 1, 3, 3).repeat(c, 1, 1, 1)
    ky = ky.view(1, 1, 3, 3).repeat(c, 1, 1, 1)
    xp = _reflect_pad_1(x)
    gx = F.conv2d(xp, kx, groups=c)
    gy = F.conv2d(xp, ky, groups=c)
    return gx, gy


def ngf_loss(
    fixed: torch.Tensor,
    warped: torch.Tensor,
    mask: torch.Tensor | None = None,
    eta: float = 0.01,
) -> torch.Tensor:
    """Sign-invariant normalized-gradient-field distance.

    Uses the augmented-inner-product form
      1 - ((<gf, gw> + eta^2)^2 /
           ((||gf||^2 + eta^2)(||gw||^2 + eta^2))).
    """
    fixed = _as_bchw(fixed, "fixed")
    warped = _as_bchw(warped, "warped")
    if fixed.shape != warped.shape:
        raise ValueError("fixed/warped shape mismatch")
    if eta <= 0:
        raise ValueError("eta must be positive")
    fx, fy = image_gradients(fixed)
    wx, wy = image_gradients(warped)
    eta2 = float(eta) ** 2
    dot = fx * wx + fy * wy
    denom = (fx.square() + fy.square() + eta2) * (wx.square() + wy.square() + eta2)
    score = (dot + eta2).square() / denom.clamp_min(EPS)
    return masked_mean(1.0 - score, mask)


def multiscale_ngf_loss(
    fixed: torch.Tensor,
    warped: torch.Tensor,
    mask: torch.Tensor | None = None,
    scales: Sequence[int] = (1, 2, 4),
    eta: float = 0.01,
) -> torch.Tensor:
    """Equal-weight multi-scale NGF using average pooling at integer scales."""
    fixed = _as_bchw(fixed, "fixed")
    warped = _as_bchw(warped, "warped")
    clean_scales = tuple(int(s) for s in scales)
    if not clean_scales or any(s < 1 for s in clean_scales):
        raise ValueError("scales must be positive integers")
    weight = _weight_like(mask, fixed)
    terms = []
    for scale in clean_scales:
        if scale == 1:
            f_s, w_s, m_s = fixed, warped, weight
        else:
            if fixed.shape[-2] < scale or fixed.shape[-1] < scale:
                raise ValueError(f"scale={scale} exceeds image shape {tuple(fixed.shape[-2:])}")
            f_s = F.avg_pool2d(fixed, kernel_size=scale, stride=scale)
            w_s = F.avg_pool2d(warped, kernel_size=scale, stride=scale)
            m_s = F.avg_pool2d(weight, kernel_size=scale, stride=scale)
        terms.append(ngf_loss(f_s, w_s, m_s, eta=eta))
    return torch.stack(terms).mean()


def gradient_weighted_ncc_loss(
    fixed: torch.Tensor,
    warped: torch.Tensor,
    mask: torch.Tensor | None = None,
    alpha: float = 1.0,
) -> torch.Tensor:
    """Global weighted NCC where weights emphasize fixed-image gradient geometry.

    The weighting is mask-free with respect to anatomy: it depends only on the
    fixed intensity image and the caller-provided intensity/body domain mask.
    """
    fixed = _as_bchw(fixed, "fixed")
    warped = _as_bchw(warped, "warped")
    if fixed.shape != warped.shape:
        raise ValueError("fixed/warped shape mismatch")
    if alpha < 0:
        raise ValueError("alpha must be non-negative")
    base_weight = _weight_like(mask, fixed)
    gx, gy = image_gradients(fixed)
    grad_mag = torch.sqrt(gx.square() + gy.square() + 1e-12).mean(dim=1, keepdim=True)
    denom = (grad_mag * base_weight).sum() / base_weight.sum().clamp_min(EPS)
    normalized = grad_mag / denom.detach().clamp_min(EPS)
    weight = base_weight * (1.0 + float(alpha) * normalized)
    if fixed.shape[1] != 1:
        weight_c = weight.expand(-1, fixed.shape[1], -1, -1)
    else:
        weight_c = weight
    total_w = weight_c.sum().clamp_min(EPS)
    mean_f = (weight_c * fixed).sum() / total_w
    mean_w = (weight_c * warped).sum() / total_w
    df = fixed - mean_f
    dw = warped - mean_w
    cov = (weight_c * df * dw).sum()
    var_f = (weight_c * df.square()).sum()
    var_w = (weight_c * dw.square()).sum()
    corr = cov / torch.sqrt((var_f * var_w).clamp_min(EPS))
    return 1.0 - corr


def ssim_loss(
    fixed: torch.Tensor,
    warped: torch.Tensor,
    mask: torch.Tensor | None = None,
    window: int = 11,
    data_range: float | None = None,
) -> torch.Tensor:
    """Differentiable local SSIM loss (1-SSIM), averaged in the body domain."""
    fixed = _as_bchw(fixed, "fixed")
    warped = _as_bchw(warped, "warped")
    if fixed.shape != warped.shape:
        raise ValueError("fixed/warped shape mismatch")
    window = int(window)
    if window < 3 or window % 2 == 0:
        raise ValueError("SSIM window must be an odd integer >=3")
    pad = window // 2
    mu_f = F.avg_pool2d(fixed, window, stride=1, padding=pad)
    mu_w = F.avg_pool2d(warped, window, stride=1, padding=pad)
    var_f = F.avg_pool2d(fixed.square(), window, stride=1, padding=pad) - mu_f.square()
    var_w = F.avg_pool2d(warped.square(), window, stride=1, padding=pad) - mu_w.square()
    cov = F.avg_pool2d(fixed * warped, window, stride=1, padding=pad) - mu_f * mu_w
    if data_range is None:
        dr = (fixed.detach().amax() - fixed.detach().amin()).clamp_min(1e-3)
    else:
        if data_range <= 0:
            raise ValueError("data_range must be positive")
        dr = fixed.new_tensor(float(data_range))
    c1 = (0.01 * dr).square()
    c2 = (0.03 * dr).square()
    numerator = (2.0 * mu_f * mu_w + c1) * (2.0 * cov + c2)
    denominator = (mu_f.square() + mu_w.square() + c1) * (var_f + var_w + c2)
    ssim_map = numerator / denominator.clamp_min(EPS)
    return masked_mean(1.0 - ssim_map, mask)


def _shift2d(x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    if abs(dy) > 1 or abs(dx) > 1 or (dy == 0 and dx == 0):
        raise ValueError("MIND2D shifts are restricted to the 8-neighborhood")
    h, w = x.shape[-2:]
    padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
    y0 = 1 + int(dy)
    x0 = 1 + int(dx)
    return padded[..., y0:y0 + h, x0:x0 + w]


def mind2d_descriptor(x: torch.Tensor, patch: int = 3) -> torch.Tensor:
    """A compact 2D MIND-style 8-neighbor self-similarity descriptor.

    This is deliberately named MIND2D rather than MIND-SSC: it is the 2D
    self-similarity analogue used by this diagnostic, with 8 immediate offsets,
    local patch SSD, per-pixel variance normalization, and exponential coding.
    """
    x = _as_bchw(x, "x")
    patch = int(patch)
    if patch < 1 or patch % 2 == 0:
        raise ValueError("MIND2D patch must be a positive odd integer")
    offsets = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    distances = []
    for dy, dx in offsets:
        shifted = _shift2d(x, dy, dx)
        diff2 = (x - shifted).square().mean(dim=1, keepdim=True)
        if patch > 1:
            diff2 = F.avg_pool2d(diff2, patch, stride=1, padding=patch // 2)
        distances.append(diff2)
    dist = torch.cat(distances, dim=1)
    dist = dist - dist.amin(dim=1, keepdim=True)
    variance = dist.mean(dim=1, keepdim=True).clamp_min(1e-6)
    desc = torch.exp(-dist / variance)
    return desc / desc.amax(dim=1, keepdim=True).clamp_min(EPS)


def mind2d_loss(
    fixed: torch.Tensor,
    warped: torch.Tensor,
    mask: torch.Tensor | None = None,
    patch: int = 3,
) -> torch.Tensor:
    fixed_desc = mind2d_descriptor(fixed, patch=patch)
    warped_desc = mind2d_descriptor(warped, patch=patch)
    per_pixel = (fixed_desc - warped_desc).abs().mean(dim=1, keepdim=True)
    return masked_mean(per_pixel, mask)


def center_expert_gradient(gradient: torch.Tensor) -> torch.Tensor:
    if gradient.ndim != 4:
        raise ValueError(f"gradient must be [B,K,H,W], got {tuple(gradient.shape)}")
    return gradient - gradient.mean(dim=1, keepdim=True)


def _rankdata_average(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    sorted_values = values[order]
    i = 0
    while i < values.size:
        j = i + 1
        while j < values.size and sorted_values[j] == sorted_values[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * ((i + 1) + j)
        i = j
    return ranks


def spearman(values_a: Iterable[float], values_b: Iterable[float]) -> float:
    a = np.asarray(list(values_a), dtype=np.float64).reshape(-1)
    b = np.asarray(list(values_b), dtype=np.float64).reshape(-1)
    finite = np.isfinite(a) & np.isfinite(b)
    a, b = a[finite], b[finite]
    if a.size < 3:
        return float("nan")
    ra, rb = _rankdata_average(a), _rankdata_average(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.sqrt(np.dot(ra, ra) * np.dot(rb, rb))
    if denom <= 0:
        return float("nan")
    return float(np.dot(ra, rb) / denom)


def gradient_alignment_metrics(
    proxy_gradient: torch.Tensor,
    reference_gradient: torch.Tensor,
    body_valid_low: torch.Tensor,
) -> Dict[str, float]:
    """Compare proxy and privileged gradients in the identifiable logit subspace.

    Positive dot product means a gradient-descent step on the proxy has negative
    first-order change in the privileged reference loss.
    """
    gp = center_expert_gradient(proxy_gradient.detach().float())
    gr = center_expert_gradient(reference_gradient.detach().float())
    if gp.shape != gr.shape:
        raise ValueError("proxy/reference gradient shape mismatch")
    if gp.shape[0] != 1:
        raise ValueError("formal diagnostic expects batch size 1")
    valid = body_valid_low
    if not torch.is_tensor(valid):
        valid = torch.as_tensor(valid, device=gp.device)
    if valid.ndim == 2:
        valid = valid[None, None]
    elif valid.ndim == 3:
        valid = valid[:, None]
    if valid.ndim != 4 or valid.shape[0] != 1 or valid.shape[1] != 1:
        raise ValueError(f"body_valid_low must be [1,1,h,w], got {tuple(valid.shape)}")
    if tuple(valid.shape[-2:]) != tuple(gp.shape[-2:]):
        raise ValueError("body_valid_low spatial shape mismatch")
    valid_hw = valid[0, 0].bool()
    if not bool(valid_hw.any()):
        raise ValueError("no valid router cells")

    # [N,K], one row per valid spatial cell.
    p = gp[0].permute(1, 2, 0)[valid_hw]
    r = gr[0].permute(1, 2, 0)[valid_hw]
    p_norm = torch.linalg.vector_norm(p, dim=1)
    r_norm = torch.linalg.vector_norm(r, dim=1)
    p_thr = max(float(p_norm.max()) * 1e-6, 1e-14)
    r_thr = max(float(r_norm.max()) * 1e-6, 1e-14)
    ref_active = r_norm > r_thr
    proxy_active = p_norm > p_thr
    both = ref_active & proxy_active

    p_flat = p.reshape(-1)
    r_flat = r.reshape(-1)
    dot = torch.dot(p_flat, r_flat)
    norm_p = torch.linalg.vector_norm(p_flat)
    norm_r = torch.linalg.vector_norm(r_flat)
    global_cos = dot / (norm_p * norm_r).clamp_min(1e-20)

    cell_dot = (p * r).sum(dim=1)
    cell_cos = cell_dot / (p_norm * r_norm).clamp_min(1e-20)
    if bool(both.any()):
        c = cell_cos[both]
        weighted = (c * r_norm[both]).sum() / r_norm[both].sum().clamp_min(1e-20)
        cell_mean = float(c.mean())
        cell_median = float(c.median())
        cell_weighted = float(weighted)
        cell_positive = float((cell_dot[both] > 0).float().mean())
        sp = spearman(
            p[both].detach().cpu().numpy().reshape(-1),
            r[both].detach().cpu().numpy().reshape(-1),
        )
    else:
        cell_mean = cell_median = cell_weighted = cell_positive = float("nan")
        sp = float("nan")

    if bool(ref_active.any()):
        positive_ref = float((cell_dot[ref_active] > 0).float().mean())
        proxy_on_ref = float(proxy_active[ref_active].float().mean())
    else:
        positive_ref = proxy_on_ref = float("nan")

    return {
        "global_cosine": float(global_cos),
        "global_dot": float(dot),
        "predicted_reference_delta_per_unit_proxy_step": float(-dot),
        "cell_cosine_mean_active_both": cell_mean,
        "cell_cosine_median_active_both": cell_median,
        "cell_cosine_refnorm_weighted_active_both": cell_weighted,
        "cell_positive_fraction_active_both": cell_positive,
        "positive_descent_fraction_ref_active": positive_ref,
        "proxy_nonzero_fraction_ref_active": proxy_on_ref,
        "spearman_active_both": sp,
        "body_cells": int(valid_hw.sum()),
        "reference_active_fraction": float(ref_active.float().mean()),
        "proxy_active_fraction": float(proxy_active.float().mean()),
        "active_both_fraction": float(both.float().mean()),
        "reference_grad_rms": float(torch.sqrt(r.square().mean())),
        "proxy_grad_rms": float(torch.sqrt(p.square().mean())),
        "gradient_rms_ratio_proxy_over_reference": float(
            torch.sqrt(p.square().mean()) / torch.sqrt(r.square().mean()).clamp_min(1e-20)
        ),
        "expert_sum_abs_reference_max": float(gr.sum(dim=1).abs().max()),
        "expert_sum_abs_proxy_max": float(gp.sum(dim=1).abs().max()),
    }


def cluster_bootstrap_mean(
    values: Sequence[float],
    groups: Sequence[int],
    seed: int,
    draws: int = 2000,
) -> Dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    groups = np.asarray(groups)
    finite = np.isfinite(values)
    values, groups = values[finite], groups[finite]
    if values.size == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0, "clusters": 0}
    unique = np.unique(groups)
    if unique.size == 0:
        raise ValueError("no bootstrap groups")
    rng = np.random.default_rng(int(seed))
    samples = np.empty(int(draws), dtype=np.float64)
    group_values = {g: values[groups == g] for g in unique}
    for i in range(int(draws)):
        picked = rng.choice(unique, size=unique.size, replace=True)
        merged = np.concatenate([group_values[g] for g in picked])
        samples[i] = merged.mean()
    return {
        "mean": float(values.mean()),
        "ci_low": float(np.quantile(samples, 0.025)),
        "ci_high": float(np.quantile(samples, 0.975)),
        "n": int(values.size),
        "clusters": int(unique.size),
    }


def paired_cluster_bootstrap_difference(
    values_a: Sequence[float],
    values_b: Sequence[float],
    groups: Sequence[int],
    seed: int,
    draws: int = 2000,
) -> Dict[str, float]:
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    groups = np.asarray(groups)
    if a.shape != b.shape or a.shape != groups.shape:
        raise ValueError("paired arrays/groups must have identical shape")
    finite = np.isfinite(a) & np.isfinite(b)
    diff = a[finite] - b[finite]
    group_f = groups[finite]
    return cluster_bootstrap_mean(diff, group_f, seed=seed, draws=draws)
