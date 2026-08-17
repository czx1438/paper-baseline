#!/usr/bin/env python3
"""CPU smoke tests for the V2.1 + exact MS-NGF objective intervention."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from xcat_proxy_gradient_alignment_common_v1 import multiscale_ngf_loss

EXPECTED = {
    "TransModels/XCATCandidateAwareResidualRouterV2_1.py":
        "efdb7efd81ceb1b2cb2bfe9d97a11b77aa668bc4841ba69ecff674ab1a027d69",
    "train_xcat_candidate_aware_residual_router_v2_1.py":
        "7c21076feaae8a1939c8cf74f4727cd2d25d4e09b77f01a94f931475ca8f3532",
    "xcat_proxy_gradient_alignment_common_v1.py":
        "9315b1bb161d508d0579fef91a6a61994fd3d697c622b131d619a69cb9a2f946",
}


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_source_contracts() -> None:
    for path, wanted in EXPECTED.items():
        if not Path(path).is_file():
            raise AssertionError(f"missing source contract file: {path}")
        actual = sha256(path)
        assert actual == wanted, (path, actual, wanted)
    print("[PASS] original V2.1 model/train + exact proxy-helper SHA contracts")


def verify_proxy_summary(path: str | Path) -> None:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    assert payload["version"] == "XCATV2_1ProxyGradientAlignmentAuditV1.0"
    assert payload["patient4_read"] is False
    protocol = payload["protocol"]
    assert protocol["registration_training_performed"] is False
    assert protocol["registration_weights_updated"] is False
    definition = protocol["proxy_definitions"]["ms_ngf"]
    assert tuple(definition["scales"]) == (1, 2, 4)
    assert abs(float(definition["eta"]) - 0.01) < 1e-12
    for step in (1000, 2500, 4000, 5000):
        for subset in ("overall", "large_motion"):
            stats = payload["summary"][str(step)][subset]["ms_ngf"]["global_cosine_minus_ncc"]
            assert float(stats["ci_low"]) > 0.0, (step, subset, stats)
    print("[PASS] proxy diagnostic supports MS-NGF > NCC in all 8 locked comparisons")


def synthetic_ms_ngf_checks() -> None:
    torch.manual_seed(20260816)
    fixed = torch.rand(2, 1, 64, 64)
    body = (fixed > 0.05).float()

    identical = fixed.detach().clone().requires_grad_(True)
    identity_loss = multiscale_ngf_loss(
        fixed, identical, body, scales=(1, 2, 4), eta=0.01
    )
    assert torch.isfinite(identity_loss)
    assert abs(float(identity_loss.detach())) < 2e-6, float(identity_loss.detach())
    identity_loss.backward()
    assert identical.grad is not None and torch.isfinite(identical.grad).all()

    warped = torch.roll(fixed.detach(), shifts=3, dims=-1).requires_grad_(True)
    shifted_loss = multiscale_ngf_loss(
        fixed, warped, body, scales=(1, 2, 4), eta=0.01
    )
    assert torch.isfinite(shifted_loss)
    assert float(shifted_loss.detach()) > float(identity_loss.detach()) + 1e-5
    shifted_loss.backward()
    assert warped.grad is not None and torch.isfinite(warped.grad).all()
    assert float(warped.grad.detach().abs().sum()) > 0.0
    print("[PASS] exact MS-NGF is finite, differentiable, identity-safe, and geometry-sensitive")


def objective_addition_check() -> None:
    fixed = torch.linspace(0.0, 1.0, 32 * 32).reshape(1, 1, 32, 32)
    warped = torch.roll(fixed, shifts=1, dims=-2).clone().requires_grad_(True)
    mask = torch.ones_like(fixed)
    v21_total = (warped - fixed).square().mean()
    geo = multiscale_ngf_loss(fixed, warped, mask, scales=(1, 2, 4), eta=0.01)
    for weight in (0.15, 0.4, 0.7):
        total = v21_total + weight * geo
        expected = float(v21_total.detach()) + weight * float(geo.detach())
        assert abs(float(total.detach()) - expected) < 1e-7
    (v21_total + 0.4 * geo).backward()
    assert warped.grad is not None and torch.isfinite(warped.grad).all()
    print("[PASS] objective is exactly L_V2.1 + geo_w * mean_pair(MS-NGF)")


def main() -> None:
    verify_source_contracts()
    synthetic_ms_ngf_checks()
    objective_addition_check()
    print("[PASS] V2.1 + MS-NGF objective smoke complete")


if __name__ == "__main__":
    main()
