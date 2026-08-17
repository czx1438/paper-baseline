"""Tensor helpers for Current-Expert Privileged Routing Oracle V1.

This module deliberately has no project-specific imports so the synthetic smoke
can run outside the full LDMMorph repository.
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F


def soft_dice(warped: torch.Tensor, fixed: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dims = tuple(range(1, warped.ndim))
    intersection = (warped * fixed).sum(dim=dims)
    denominator = warped.sum(dim=dims) + fixed.sum(dim=dims)
    return ((2.0 * intersection + eps) / (denominator + eps)).mean()


def tv2d(x: torch.Tensor) -> torch.Tensor:
    terms = []
    if x.shape[-2] > 1:
        terms.append((x[..., 1:, :] - x[..., :-1, :]).abs().mean())
    if x.shape[-1] > 1:
        terms.append((x[..., :, 1:] - x[..., :, :-1]).abs().mean())
    return torch.stack(terms).mean() if terms else x.new_zeros(())


def probs_from_logits(logits_low: torch.Tensor, height: int, width: int):
    probs_low = logits_low.softmax(dim=1)
    probs_high = F.interpolate(
        probs_low, size=(int(height), int(width)), mode="bilinear", align_corners=True
    )
    probs_high = probs_high.clamp_min(0.0)
    probs_high = probs_high / probs_high.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return probs_low, probs_high


def logits_from_probs(probs_low: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    logits = probs_low.clamp_min(eps).log()
    # Softmax is invariant to a per-pixel constant. Centering improves numeric scale.
    return logits - logits.mean(dim=1, keepdim=True)


def routing_stats(probs: torch.Tensor) -> Dict[str, torch.Tensor]:
    usage = probs.mean(dim=(0, 2, 3))
    entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=1).mean()
    return {
        "usage": usage.detach(),
        "entropy": entropy.detach(),
        "max_probability": probs.detach().amax(dim=1).mean(),
        "spatial_std": probs.detach().std(dim=(-2, -1), unbiased=False).mean(),
        "tv": tv2d(probs.detach()),
    }
