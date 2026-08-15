#!/usr/bin/env python3
import numpy as np

from train_audit_xcat_entropy_cycle_reliability_v1 import (
    FEATURES_2, FEATURES_3, SPLITS, average_precision, calibration, roc_auc,
)


def main():
    assert FEATURES_2 == ("entropy_normalized", "log1p_cycle_px")
    assert FEATURES_3[-1] == "scale2_edge_risk"
    assert SPLITS == {"train": (171, 342), "val": (342, 513), "test": (513, 684)}
    covered = [set(range(*SPLITS[name])) for name in ("train", "val", "test")]
    assert all(len(part) == 171 for part in covered)
    assert not (covered[0] & covered[1] or covered[0] & covered[2] or covered[1] & covered[2])

    y = np.asarray([0, 0, 1, 1], bool)
    perfect = np.asarray([0.1, 0.2, 0.8, 0.9])
    assert abs(roc_auc(y, perfect) - 1.0) < 1e-12
    assert abs(average_precision(y, perfect) - 1.0) < 1e-12
    report = calibration(y, perfect)
    assert 0 <= report["brier"] <= 1 and 0 <= report["ece10"] <= 1
    print("Entropy/Cycle reliability smoke checks passed", flush=True)


if __name__ == "__main__":
    main()
