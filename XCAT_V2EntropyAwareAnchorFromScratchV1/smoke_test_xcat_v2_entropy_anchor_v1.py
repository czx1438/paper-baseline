#!/usr/bin/env python3
"""Unit checks for detached entropy-aware native-pixel Anchor 2.0."""
import torch

from train_xcat_cc_lwca_v1 import anchor_loss_native


def payload(probability, offset):
    batch, candidates, height, width = probability.shape
    return {
        "probability": probability,
        "expected_offset": offset,
        "candidate_valid": torch.ones(batch, candidates, height, width, dtype=torch.bool),
    }


def main():
    prediction = torch.zeros(1, 2, 16, 16, requires_grad=True)
    with torch.no_grad():
        prediction[:, 0].fill_(5.0 * 2.0 / 15.0)
        prediction[:, 1].fill_(5.0 * 2.0 / 15.0)
    offset = torch.ones(1, 2, 4, 4, requires_grad=True)
    uniform = torch.full((1, 9, 4, 4), 1.0 / 9.0, requires_grad=True)
    foreground = torch.ones(1, 1, 16, 16, dtype=torch.bool)
    exact = anchor_loss_native(prediction, payload(uniform, offset), foreground)
    assert float(exact["unweighted_loss"]) < 2e-6
    assert float(exact["weighted_loss"]) < 2e-6
    assert abs(float(exact["descriptor_reliability_mean"]) - 1.0 / 9.0) < 1e-6

    shifted = torch.zeros(1, 2, 16, 16, requires_grad=True)
    audit = anchor_loss_native(shifted, payload(uniform, offset), foreground)
    audit["loss"].backward()
    assert shifted.grad is not None and torch.isfinite(shifted.grad).all()
    assert float(shifted.grad.abs().sum()) > 0
    assert uniform.grad is None and offset.grad is None

    probability = torch.full((1, 9, 4, 4), 1.0 / 9.0)
    probability[:, :, :, :2] = 0.0
    probability[:, 0, :, :2] = 1.0
    target = torch.zeros(1, 2, 4, 4)
    target[:, 1, :, 2:] = 2.0
    selective = anchor_loss_native(
        torch.zeros(1, 2, 16, 16, requires_grad=True),
        payload(probability, target), foreground,
    )
    assert float(selective["weighted_loss"]) < float(selective["unweighted_loss"])
    assert float(selective["descriptor_entropy_q90"]) > float(selective["descriptor_entropy_q20"])
    assert float(selective["high_entropy_anchor_epe"]) > float(selective["low_entropy_anchor_epe"])
    print({
        "native_unit_match": float(exact["loss"]),
        "uniform_reliability": float(exact["descriptor_reliability_mean"]),
        "weighted_epe": float(selective["weighted_loss"]),
        "unweighted_epe": float(selective["unweighted_loss"]),
        "target_and_reliability_detached": True,
    })


if __name__ == "__main__":
    main()
