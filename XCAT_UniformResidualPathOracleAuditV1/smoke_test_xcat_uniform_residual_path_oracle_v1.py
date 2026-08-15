#!/usr/bin/env python3
import numpy as np
import torch

from audit_xcat_uniform_residual_path_oracle_v1 import (
    ALPHAS,
    jacobian_metrics,
    normalized_field,
)


def main():
    descriptor = torch.zeros(1, 2, 16, 16)
    v2 = torch.zeros_like(descriptor)
    v2[:, 1] = 4.0
    fields = [descriptor + alpha * (v2 - descriptor) for alpha in ALPHAS]
    expected_dx = [0.0, 1.0, 2.0, 3.0, 4.0]
    for field, expected in zip(fields, expected_dx):
        assert torch.allclose(field[:, 1], torch.full_like(field[:, 1], expected))
        topology = jacobian_metrics(field)
        assert topology["neg_ratio"] == 0.0
        assert abs(topology["min_jac"] - 1.0) < 1e-7
    normalized = normalized_field(fields[2])
    assert abs(float(normalized[0, 1, 0, 0]) - 4.0 / 15.0) < 1e-7

    values = np.asarray([.7, .8, .8, .75, .7])
    assert int(np.argmax(values)) == 1
    assert ALPHAS[int(np.argmax(values))] == .25
    print("Uniform residual path oracle smoke checks passed", flush=True)


if __name__ == "__main__":
    main()
