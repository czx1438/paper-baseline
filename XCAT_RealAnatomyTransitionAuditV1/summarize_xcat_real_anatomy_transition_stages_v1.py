#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


KEYS = (
    "lost_rate_given_descriptor_compatible",
    "recovered_rate_given_descriptor_incompatible",
    "mean_anatomy_gain_px",
    "heart_dice_gain_vs_descriptor_macro",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step2500", required=True)
    parser.add_argument("--step5000", required=True)
    parser.add_argument("--output", required=True)
    opt = parser.parse_args()
    reports = {
        "2500": json.loads(Path(opt.step2500).read_text(encoding="utf-8")),
        "5000": json.loads(Path(opt.step5000).read_text(encoding="utf-8")),
    }
    for step, report in reports.items():
        if int(report["step"]) != int(step):
            raise RuntimeError(f"Stage summary mismatch: {step} vs {report.get('step')}")
    consistency = {}
    for model in ("v2", "anchor1", "strong"):
        consistency[model] = {}
        for group in ("overall", "large_motion_q4"):
            consistency[model][group] = {}
            for key in KEYS:
                values = {
                    step: reports[step]["summaries"][model][group][key]
                    for step in reports
                }
                consistency[model][group][key] = values

    contrasts = {}
    for contrast in ("anchor1_vs_v2", "strong_vs_anchor1"):
        contrasts[contrast] = {}
        for metric in (
            "lost_rate_given_descriptor_compatible",
            "recovered_rate_given_descriptor_incompatible",
            "heart_dice_gain_vs_descriptor",
        ):
            estimates = {
                step: reports[step]["paired_model_contrasts"][contrast][metric]["estimate"]
                for step in reports
            }
            signs = [0 if value == 0 else (1 if value > 0 else -1) for value in estimates.values()]
            contrasts[contrast][metric] = {
                "estimates": estimates,
                "direction_consistent_across_2500_5000": signs[0] == signs[1],
            }
    output = {
        "version": "XCATRealDescriptorRegistrationAnatomyTransitionStageSummaryV1.1",
        "required_stages_present": True,
        "stage_results": consistency,
        "paired_contrast_direction_consistency": contrasts,
        "interpretation_rule": "A mechanism is not called stable from only one stage.",
    }
    Path(opt.output).write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
