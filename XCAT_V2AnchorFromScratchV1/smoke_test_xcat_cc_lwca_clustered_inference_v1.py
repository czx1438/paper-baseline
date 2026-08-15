"""Dependency-light contract test for logical-slice clustered inference."""
from __future__ import annotations

from summarize_xcat_cc_lwca_v1 import cluster_bootstrap


def main():
    keys = [(2, logical_slice, phase) for logical_slice in range(4) for phase in range(1, 4)]
    reference = {
        key: {"heart_dice": .50 + .01 * key[1], "heart_assd_px": 3.0}
        for key in keys
    }
    candidate = {
        key: {"heart_dice": reference[key]["heart_dice"] + .02,
              "heart_assd_px": 2.8}
        for key in keys
    }
    dice = cluster_bootstrap(candidate, reference, keys, "heart_dice", 2000, 17)
    assd = cluster_bootstrap(candidate, reference, keys, "heart_assd_px", 2000, 19)
    assert abs(dice["mean_benefit"] - .02) < 1e-9
    assert abs(assd["mean_benefit"] - .2) < 1e-9
    assert dice["clusters"] == 4 and dice["pairs"] == 12
    assert dice["ci95_low"] > 0 and assd["ci95_low"] > 0
    assert dice["positive_cluster_fraction"] == 1.0
    print("XCAT clustered paired inference checks passed", {
        "clusters": dice["clusters"], "pairs": dice["pairs"],
        "dice_benefit": dice["mean_benefit"],
        "assd_benefit": assd["mean_benefit"],
    })


if __name__ == "__main__":
    main()
