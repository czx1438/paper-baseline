"""Minimal diffeomorphic wrapper for an LDM-Morph registration backbone."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from TransModels.ReliabilityRoutedDiffeomorphic import ScalingAndSquaring


class LDMSemanticDiffeomorphic(nn.Module):
    """Interpret the backbone output as velocity and exponentiate it."""

    def __init__(
        self,
        backbone: nn.Module,
        integration_steps: int = 6,
        velocity_limit: float = 0.25,
    ):
        super().__init__()
        if velocity_limit <= 0:
            raise ValueError("velocity_limit must be positive")
        self.backbone = backbone
        self.integrator = ScalingAndSquaring(integration_steps)
        self.velocity_limit = float(velocity_limit)

    def forward(
        self,
        moving: torch.Tensor,
        fixed: torch.Tensor,
        *scores: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        raw = self.backbone(moving, fixed, *scores)
        velocity = raw[0] if isinstance(raw, (tuple, list)) else raw
        velocity = self.velocity_limit * torch.tanh(
            velocity / self.velocity_limit
        )
        displacement = self.integrator(velocity)
        return {
            "displacement": displacement,
            "velocity": velocity,
        }

