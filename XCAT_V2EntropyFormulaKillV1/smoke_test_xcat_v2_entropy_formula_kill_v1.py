#!/usr/bin/env python3
import torch

from train_xcat_cc_lwca_v1 import anchor_loss_native


def case(probability, prediction_px):
    height = width = 16
    displacement = torch.zeros(1, 2, height, width, requires_grad=True)
    with torch.no_grad():
        displacement[:, 0] = prediction_px * 2.0 / (height - 1)
    correspondence = {
        "expected_offset": torch.zeros(1, 2, 4, 4),
        "candidate_valid": torch.ones(1, 9, 4, 4, dtype=torch.bool),
        "probability": probability,
    }
    foreground = torch.ones(1, 1, height, width)
    return displacement, correspondence, foreground


def main():
    probability = torch.zeros(1, 9, 4, 4)
    probability[:, 0, :, :2] = 1.0
    probability[:, :, :, 2:] = 1.0 / 9.0
    displacement, correspondence, foreground = case(probability, 5.0)

    baseline = anchor_loss_native(
        displacement, correspondence, foreground, anchor_mode="unweighted"
    )
    calibration_mean = float(baseline["descriptor_reliability_mean"])
    hard = anchor_loss_native(
        displacement, correspondence, foreground,
        anchor_mode="hard_release", hard_entropy_threshold=1.0,
    )
    absolute = anchor_loss_native(
        displacement, correspondence, foreground,
        anchor_mode="absolute_weighting",
        reliability_reference_mean=calibration_mean,
    )
    assert abs(float(hard["loss"]) - 5.0) < 1e-4
    assert 0.0 < float(hard["hard_retained_fraction"]) < 1.0
    assert abs(float(absolute["loss"]) - 5.0) < 1e-4
    assert float(absolute["fixed_denominator_loss"]) < float(absolute["unweighted_loss"])
    hard["loss"].backward(retain_graph=True)
    assert torch.isfinite(displacement.grad).all()
    low_entropy_gradient = displacement.grad[:, :, :, :4].abs().sum()
    high_entropy_gradient = displacement.grad[:, :, :, -4:].abs().sum()
    assert float(low_entropy_gradient) > 0
    assert float(high_entropy_gradient) == 0.0

    easy_probability = torch.zeros(1, 9, 4, 4)
    easy_probability[:, 0] = 1.0
    difficult_probability = torch.full((1, 9, 4, 4), 1.0 / 9.0)
    easy_d, easy_c, easy_f = case(easy_probability, 5.0)
    difficult_d, difficult_c, difficult_f = case(difficult_probability, 5.0)
    frozen_reference = 0.5
    easy = anchor_loss_native(
        easy_d, easy_c, easy_f, anchor_mode="absolute_weighting",
        reliability_reference_mean=frozen_reference,
    )["loss"]
    difficult = anchor_loss_native(
        difficult_d, difficult_c, difficult_f, anchor_mode="absolute_weighting",
        reliability_reference_mean=frozen_reference,
    )["loss"]
    assert float(difficult) < float(easy)
    assert abs(float(difficult / easy) - 1.0 / 9.0) < 1e-5

    uniform = torch.full((1, 9, 4, 4), 1.0 / 9.0)
    displacement2, correspondence2, foreground2 = case(uniform, 5.0)
    empty = anchor_loss_native(
        displacement2, correspondence2, foreground2,
        anchor_mode="hard_release", hard_entropy_threshold=1.0,
    )
    assert float(empty["loss"]) == 0.0
    empty["loss"].backward()
    assert torch.isfinite(displacement2.grad).all()
    assert float(displacement2.grad.abs().sum()) == 0.0
    print("XCAT entropy formula kill smoke checks passed")


if __name__ == "__main__":
    main()
