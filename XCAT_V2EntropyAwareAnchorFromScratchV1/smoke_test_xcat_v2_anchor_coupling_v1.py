"""CPU contracts for detached correspondence-to-DVF anchor coupling."""
import torch

from train_xcat_cc_lwca_v1 import anchor_loss_native


def main():
    prediction = torch.zeros(1, 2, 16, 16, requires_grad=True)
    expected = torch.ones(1, 2, 4, 4, requires_grad=True)
    correspondence = {
        "expected_offset": expected,
        "candidate_valid": torch.ones(1, 9, 4, 4, dtype=torch.bool),
    }
    foreground = torch.ones(1, 1, 16, 16, dtype=torch.bool)
    audit = anchor_loss_native(prediction, correspondence, foreground)
    loss = audit["loss"]
    # Grid 4->16 scales one feature pixel by (16-1)/(4-1)=5 native pixels.
    assert abs(float(loss) - 50.0 ** .5) < 1e-5
    assert abs(float(audit["target_magnitude"]) - 50.0 ** .5) < 1e-5
    assert abs(float(audit["valid_fraction_image"]) - 121.0 / 256.0) < 1e-6
    assert float(audit["prediction_magnitude"]) < 2e-6
    loss.backward()
    assert prediction.grad is not None and torch.isfinite(prediction.grad).all()
    assert float(prediction.grad.abs().sum()) > 0
    assert expected.grad is None

    # Five native pixels on a 16-pixel align_corners grid are 10/15 normalized.
    matched = torch.full((1, 2, 16, 16), 10.0 / 15.0, requires_grad=True)
    matched_audit = anchor_loss_native(matched, correspondence, foreground)
    assert float(matched_audit["loss"]) < 2e-6
    assert abs(float(matched_audit["prediction_magnitude"]) - 50.0 ** .5) < 1e-5
    old = torch.tensor(2.0, requires_grad=True)
    control = old + 0.0 * loss.detach()
    anchor = old + .01 * loss
    assert float(control) == 2.0 and float(anchor) > float(control)
    print("XCAT V2 anchor coupling checks passed", {
        "feature_to_native_scale": 5.0,
        "target_detached": True,
        "prediction_gradient_nonzero": True,
        "correspondence_gradient_absent": True,
        "nonzero_normalized_prediction_matches_pixel_target": True,
        "control_loss_exact": float(control),
        "anchor_loss": float(anchor),
    })


if __name__ == "__main__":
    main()
