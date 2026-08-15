#!/usr/bin/env python3
import numpy as np

from audit_xcat_anchor_dose_shuffle_good_mid_bad_v1 import group_metrics


def main():
    descriptor = np.asarray([1.0, 3.0, 7.0, 9.0, 12.0])
    model = np.asarray([1.5, 1.5, 9.0, 7.0, 1.5])
    good = descriptor < 2.0
    mid = (descriptor >= 2.0) & (descriptor <= 8.0)
    bad = descriptor > 8.0
    g = group_metrics(descriptor, model, good, "good")
    m = group_metrics(descriptor, model, mid, "mid")
    b = group_metrics(descriptor, model, bad, "bad")
    assert g["preserved_or_rescued_fraction"] == 1.0
    assert m["improved_fraction"] == 0.5
    assert m["to_good_fraction"] == 0.5
    assert m["to_bad_fraction"] == 0.5
    assert b["improved_fraction"] == 1.0
    assert b["preserved_or_rescued_fraction"] == 1.0
    assert b["rescued_to_good_fraction"] == 0.5
    print("Good/Mid/Bad numerical smoke test passed")


if __name__ == "__main__":
    main()
