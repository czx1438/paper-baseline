"""CPU contracts for detached correspondence-to-DVF anchor coupling."""
import torch

from train_xcat_anchor_dose_shuffle_v1 import anchor_loss_native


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

    ramp = torch.zeros(1, 2, 4, 4, requires_grad=True)
    ramp.data[:, 0] = torch.arange(4).view(1, 4, 1)
    ramp.data[:, 1] = torch.arange(4).view(1, 1, 4)
    ramp_corr = {
        "expected_offset": ramp,
        "candidate_valid": torch.ones(1, 9, 4, 4, dtype=torch.bool),
    }
    correct_ramp = anchor_loss_native(
        prediction, ramp_corr, foreground, target_mode="correct"
    )
    shuffled_ramp = anchor_loss_native(
        prediction, ramp_corr, foreground, target_mode="spatial_shift",
        shift_fraction=.25,
    )
    assert float(shuffled_ramp["shuffle_shift_y_px"]) == 4.0
    assert float(shuffled_ramp["shuffle_shift_x_px"]) == 4.0
    assert not torch.equal(
        correct_ramp["loss"].detach(), shuffled_ramp["loss"].detach()
    )
    assert ramp.grad is None

    # V3-era shared runtimes omit candidate_valid from the payload. Rebuilding
    # it from center+lattice must be exactly equivalent to an explicit mask.
    from xcat_cc_lwca_common_v1 import candidate_validity
    reconstructed = {
        "expected_offset": ramp,
        "center": torch.zeros(1, 2, 4, 4),
        "lattice": torch.tensor([
            [dy, dx]
            for dy in (-1.0, 0.0, 1.0)
            for dx in (-1.0, 0.0, 1.0)
        ]),
    }
    explicit = dict(reconstructed)
    explicit["candidate_valid"] = candidate_validity(
        reconstructed["center"], reconstructed["lattice"]
    )
    rebuilt_audit = anchor_loss_native(
        prediction, reconstructed, foreground, target_mode="correct"
    )
    explicit_audit = anchor_loss_native(
        prediction, explicit, foreground, target_mode="correct"
    )
    assert torch.equal(rebuilt_audit["loss"], explicit_audit["loss"])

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
        "structured_spatial_shift_control": True,
        "candidate_valid_reconstruction_exact": True,
    })


if __name__ == "__main__":
    main()
