#!/usr/bin/env python3
import numpy as np

from audit_xcat_residual_adaptive_trust_anchor_v1 import (
    LAMBDA_BASE,
    LAMBDA_STRONG,
    distribution,
    tie_safe_roc_auc,
)


def main():
    labels = np.asarray([True, True, False, False])
    residual = np.asarray([1.0, 2.0, 8.0, 9.0])
    assert tie_safe_roc_auc(labels, -residual) == 1.0
    assert tie_safe_roc_auc(labels, residual) == 0.0
    assert tie_safe_roc_auc(labels, np.ones(4)) == 0.5

    tau = np.median(residual)
    trust = np.exp(-np.square(residual / tau))
    weight = LAMBDA_BASE + (LAMBDA_STRONG - LAMBDA_BASE) * trust
    assert trust[0] > trust[-1]
    assert weight[0] > weight[-1]
    assert np.all(weight >= LAMBDA_BASE)
    assert np.all(weight <= LAMBDA_STRONG)
    stats = distribution(residual)
    assert stats["points"] == 4 and stats["median"] == 5.0
    print("Residual-adaptive trust diagnostic smoke test passed")


if __name__ == "__main__":
    main()
