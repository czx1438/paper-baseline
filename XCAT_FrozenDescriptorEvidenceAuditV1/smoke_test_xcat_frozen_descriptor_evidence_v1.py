#!/usr/bin/env python3
import numpy as np

from audit_xcat_frozen_descriptor_evidence_v1 import (
    average_precision,
    exact_quintiles,
    roc_auc,
    signal_metrics,
)


def main():
    labels = np.asarray([True, True, False, False])
    perfect = np.asarray([4.0, 3.0, 2.0, 1.0])
    assert roc_auc(labels, perfect) == 1.0
    assert average_precision(labels, perfect) == 1.0
    assert roc_auc(labels, np.ones(4)) == .5

    bins = exact_quintiles(np.arange(23, dtype=np.float32))
    assert len(bins) == 5
    assert sum(map(len, bins)) == 23
    assert max(map(len, bins)) - min(map(len, bins)) <= 1

    epe = np.asarray([.5, 1.5, 3.0, 7.0, 9.0, 12.0])
    risk = np.asarray([0., 1., 2., 3., 4., 5.])
    metrics = signal_metrics(epe, risk)
    assert metrics["good_auroc"] == 1.0
    assert metrics["bad_auroc"] == 1.0
    assert metrics["risk_quintiles"][0]["mean_risk"] < metrics["risk_quintiles"][-1]["mean_risk"]
    print("Frozen descriptor evidence numerical smoke test passed")


if __name__ == "__main__":
    main()
