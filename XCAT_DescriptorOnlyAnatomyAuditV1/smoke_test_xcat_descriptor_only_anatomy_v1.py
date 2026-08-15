#!/usr/bin/env python3
"""Coordinate, direction, MAP and endpoint contracts for descriptor anatomy audit."""
import numpy as np
import torch

from audit_xcat_descriptor_only_anatomy_v1 import (
    boundary_endpoint, endpoint_hit, map_offset, native_offset, normalized_offset,
)


def main():
    center = torch.zeros(1, 2, 4, 4)
    lattice = torch.tensor([[-1., 0.], [0., 0.], [1., 0.]])
    probability = torch.zeros(1, 3, 4, 4); probability[:, 2] = 1
    payload = {"center": center, "lattice": lattice, "probability": probability}
    mapped = map_offset(payload)
    assert torch.allclose(mapped[:, 0], torch.ones_like(mapped[:, 0]))
    native = native_offset(mapped, (16, 16))
    assert abs(float(native[:, 0].mean()) - 5.0) < 1e-6
    normalized = normalized_offset(native)
    assert abs(float(normalized[:, 0].mean()) - 10.0 / 15.0) < 1e-6

    fixed = np.zeros((16, 16), bool); fixed[5:11, 5:11] = True
    moving = np.zeros((16, 16), bool); moving[7:13, 5:11] = True
    offset = torch.zeros(1, 2, 16, 16); offset[:, 0] = 2
    hit = endpoint_hit(fixed, moving, offset)
    boundary = boundary_endpoint(fixed, moving, offset)
    assert hit["hit_rate_all"] == 1.0
    assert boundary["mean_px"] < 1e-6 and boundary["p95_px"] < 1e-6
    print("XCAT descriptor-only anatomy checks passed", {
        "feature_4_to_native_16_scale": 5.0,
        "fixed_to_moving_direction": True,
        "map_candidate": [1.0, 0.0],
        "heart_hit_rate": hit["hit_rate_all"],
        "boundary_endpoint_mean_px": boundary["mean_px"],
    })


if __name__ == "__main__":
    main()
