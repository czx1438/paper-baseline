#!/usr/bin/env python3
"""Synthetic contracts for Current-Expert Privileged Routing Oracle V1."""
from __future__ import annotations

import torch

from xcat_current_expert_privileged_routing_oracle_common_v1 import (
    logits_from_probs,
    probs_from_logits,
    routing_stats,
    soft_dice,
)


def main():
    torch.manual_seed(7)

    # 1) learned-probability -> logits -> softmax replay must be exact enough.
    learned = torch.rand(1, 4, 4, 4)
    learned = learned / learned.sum(dim=1, keepdim=True)
    logits = logits_from_probs(learned)
    replay, high = probs_from_logits(logits, 16, 16)
    assert float((replay - learned).abs().max()) < 2e-6
    assert float((high.sum(dim=1) - 1.0).abs().max()) < 2e-6

    # 2) A learnable router should increase a differentiable Dice objective in
    # a simple two-region toy problem. Four experts emit scalar values; the
    # target wants expert0 on the left and expert3 on the right.
    target = torch.zeros(1, 1, 16, 16)
    target[..., :, :8] = 0.2
    target[..., :, 8:] = 0.8
    experts = torch.stack([
        torch.full_like(target, 0.2),
        torch.full_like(target, 0.35),
        torch.full_like(target, 0.65),
        torch.full_like(target, 0.8),
    ], dim=1)  # [1,4,1,H,W]

    route = torch.zeros(1, 4, 4, 4, requires_grad=True)
    opt = torch.optim.Adam([route], lr=0.3)
    with torch.no_grad():
        p0, p0h = probs_from_logits(route, 16, 16)
        pred0 = (p0h[:, :, None] * experts).sum(dim=1)
        initial = float(soft_dice(pred0, target))
    for _ in range(60):
        opt.zero_grad(set_to_none=True)
        _, ph = probs_from_logits(route, 16, 16)
        pred = (ph[:, :, None] * experts).sum(dim=1)
        loss = 1.0 - soft_dice(pred, target)
        loss.backward()
        assert torch.isfinite(route.grad).all()
        opt.step()
    with torch.no_grad():
        pl, ph = probs_from_logits(route, 16, 16)
        pred = (ph[:, :, None] * experts).sum(dim=1)
        final = float(soft_dice(pred, target))
        stats = routing_stats(pl)
    assert final > initial + 0.02, (initial, final)
    assert float(stats["spatial_std"]) > 0.01

    print("[PASS] learned probability/logit replay")
    print("[PASS] privileged routing logits receive useful gradients")
    print("[PASS] optimized routing develops spatial variation")
    print(f"[Toy soft Dice] {initial:.6f} -> {final:.6f}")


if __name__ == "__main__":
    main()
