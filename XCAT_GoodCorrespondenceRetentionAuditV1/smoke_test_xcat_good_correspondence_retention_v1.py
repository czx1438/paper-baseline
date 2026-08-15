#!/usr/bin/env python3
"""Pure numerical smoke tests for Good Correspondence Retention V1."""
import numpy as np
import torch

from audit_xcat_good_correspondence_retention_v1 import (
    BAD_THRESHOLD_PX,
    GOOD_THRESHOLD_PX,
    boundary_error_map,
    displacement_to_pixels,
    group_metrics,
)


def main():
    displacement = torch.zeros(1, 2, 16, 16)
    displacement[:, 0] = 5.0 * 2.0 / 15.0
    displacement[:, 1] = -3.0 * 2.0 / 15.0
    pixels = displacement_to_pixels(displacement)
    assert torch.allclose(pixels[:, 0], torch.full_like(pixels[:, 0], 5.0))
    assert torch.allclose(pixels[:, 1], torch.full_like(pixels[:, 1], -3.0))

    moving = np.zeros((16, 16), bool)
    moving[5:11, 5:11] = True
    zero = torch.zeros(1, 2, 16, 16)
    error, valid = boundary_error_map(moving, zero)
    assert valid.all()
    assert np.allclose(error[5, 5:11], 0.0)

    oob = torch.zeros_like(zero)
    oob[:, 1] = 30.0
    error_oob, valid_oob = boundary_error_map(moving, oob)
    assert not valid_oob.any()
    assert np.isfinite(error_oob).all() and float(error_oob.mean()) > 15.0

    descriptor = np.asarray([[.5, 1.5, 9.0, 12.0]], np.float32)
    model = np.asarray([[1.0, 3.0, 7.0, 13.0]], np.float32)
    good = descriptor < GOOD_THRESHOLD_PX
    bad = descriptor > BAD_THRESHOLD_PX
    g = group_metrics(descriptor, model, good, "good")
    b = group_metrics(descriptor, model, bad, "bad")
    assert g["points"] == 2 and abs(g["preserved_or_rescued_fraction"] - .5) < 1e-8
    assert b["points"] == 2 and abs(b["improved_fraction"] - .5) < 1e-8
    assert abs(b["preserved_or_rescued_fraction"] - .5) < 1e-8
    print("Good Correspondence Retention numerical smoke checks passed")


if __name__ == "__main__":
    main()
