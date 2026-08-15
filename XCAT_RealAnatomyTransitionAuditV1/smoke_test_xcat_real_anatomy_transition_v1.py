#!/usr/bin/env python3
import numpy as np
import torch

from audit_xcat_real_descriptor_registration_transition_v1 import (
    boundary_error_map,
    surface,
    transition_metrics,
)
from utils.utils import SpatialTransform


def main():
    fixed = np.zeros((16, 16), bool)
    fixed[4:12, 4:12] = True
    moving = np.zeros((16, 16), bool)
    moving[4:12, 6:14] = True
    query = surface(fixed)
    zero = torch.zeros(1, 2, 16, 16)
    positive = zero.clone(); positive[:, 1] = 2.0
    negative = zero.clone(); negative[:, 1] = -2.0
    error, valid = boundary_error_map(moving, zero)
    positive_error, _ = boundary_error_map(moving, positive)
    negative_error, _ = boundary_error_map(moving, negative)
    assert np.isfinite(error).all() and valid.all()
    assert positive_error[query].mean() < error[query].mean()
    assert positive_error[query].mean() < negative_error[query].mean()
    oob = zero.clone(); oob[:, 1] = 20.0
    oob_error, oob_valid = boundary_error_map(moving, oob)
    assert not oob_valid.any() and float(oob_error.mean()) > float(error.mean())

    descriptor = np.asarray([1.0, 1.5, 3.0, 4.0], np.float32)
    registration = np.asarray([1.0, 3.0, 1.0, 4.5], np.float32)
    if torch.cuda.is_available():
        transform = SpatialTransform().cuda().eval()
        source = torch.from_numpy(moving.astype(np.float32))[None, None].cuda()
        normalized = positive.cuda().clone()
        normalized[:, 0] *= 2.0 / 15.0
        normalized[:, 1] *= 2.0 / 15.0
        _, warped = transform(source, normalized.permute(0, 2, 3, 1))
        warped = warped[0, 0].detach().cpu().numpy() >= .5
        dice = 2.0 * (warped & fixed).sum() / (warped.sum() + fixed.sum())
        assert dice > .999, dice

    report = transition_metrics(descriptor, registration)
    assert report["descriptor_anatomy_compatible_points"] == 2
    assert report["descriptor_anatomy_incompatible_points"] == 2
    assert abs(report["preserved_rate_given_descriptor_compatible"] - .5) < 1e-8
    assert abs(report["lost_rate_given_descriptor_compatible"] - .5) < 1e-8
    assert abs(report["recovered_rate_given_descriptor_incompatible"] - .5) < 1e-8
    assert abs(report["unresolved_rate_given_descriptor_incompatible"] - .5) < 1e-8
    assert abs(sum(report[key] for key in report if key.startswith("all_point_fraction_")) - 1) < 1e-8
    no_compatible = transition_metrics(
        np.asarray([3.0, 4.0]), np.asarray([1.0, 5.0])
    )
    assert np.isnan(no_compatible["preserved_rate_given_descriptor_compatible"])
    assert np.isnan(no_compatible["lost_rate_given_descriptor_compatible"])
    print("Real-XCAT anatomy transition smoke checks passed", flush=True)


if __name__ == "__main__":
    main()
