#!/usr/bin/env python3
import numpy as np

from audit_xcat_preserve_vs_correct_utility_v1 import (
    UTILITY_MARGIN_PX, auroc, average_precision, utility_contingency,
)


def classify(descriptor, v2):
    delta = descriptor - v2
    if delta >= UTILITY_MARGIN_PX:
        return "correct"
    if delta <= -UTILITY_MARGIN_PX:
        return "preserve"
    return "ambiguous"


def main():
    assert classify(12.0, 4.0) == "correct"
    assert classify(10.0, 15.0) == "preserve"
    assert classify(3.1, 3.2) == "ambiguous"
    assert classify(1.5, .3) == "correct"
    score = np.asarray([0.0, 0.2, 0.8, 1.0])
    label = np.asarray([0, 0, 1, 1])
    assert abs(auroc(score, label) - 1.0) < 1e-12
    assert abs(average_precision(score, label) - 1.0) < 1e-12
    rows = [
        {"large_motion": 0, "expected_quality": "good", "expected_utility_class": "preserve"},
        {"large_motion": 0, "expected_quality": "good", "expected_utility_class": "correct"},
        {"large_motion": 1, "expected_quality": "bad", "expected_utility_class": "preserve"},
        {"large_motion": 1, "expected_quality": "bad", "expected_utility_class": "correct"},
        {"large_motion": 1, "expected_quality": "mid", "expected_utility_class": "ambiguous"},
    ]
    table = utility_contingency(rows, "expected")
    assert table["bad"]["preserve_fraction"] == .5
    assert table["bad"]["correct_fraction"] == .5
    print("Preserve-vs-Correct utility smoke checks passed")


if __name__ == "__main__":
    main()
