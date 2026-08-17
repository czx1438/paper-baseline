"""Candidate-aware residual spatial router for XCAT preservation/correction.

V2.1 scientific contract
------------------------
This module changes only the *router decision rule* inside the already-audited
Spatial-Adaptive Preserve/Correct V1 correction branch.

Everything upstream of the routing decision stays conceptually identical:
  decoder feature -> correction stem -> K full-resolution 3x3 experts.

The original V1 state-only router is preserved as a baseline:
  z_state_k(x) = Router_state(context(x)).

A new shared candidate residual scorer then evaluates the proposal produced by
expert k in the current context:
  proposal_k = pool(E_k(correction_repr))
  proposal_centered_k = proposal_k - mean_j proposal_j
  s = P_state(router_state)
  q_k = P_prop(proposal_centered_k)
  phi_k = [q_k, vec(s outer q_k)]
  delta_z_k = SharedScore(phi_k)
  z_final_k = z_state_k + centered(delta_z_k)
  p_final = softmax(z_final)

The shared score head is zero-initialized. Therefore at step 0,
  delta_z == 0,
  p_final == p_state,
and the complete registration function is exactly the same as V1 (up to
floating-point arithmetic). This creates a strict residual/nested experiment:
if candidate information is useless, the new branch can remain zero.

No anatomy mask is consumed anywhere in this module.
"""
from __future__ import annotations

from typing import Dict, Optional, Type

import torch
import torch.nn as nn
import torch.nn.functional as F


EXPERIMENT_VERSION = "XCATCandidateAwareResidualRouterV2.1"


def _tv2d(x: torch.Tensor) -> torch.Tensor:
    terms = []
    if x.shape[-2] > 1:
        terms.append((x[..., 1:, :] - x[..., :-1, :]).abs().mean())
    if x.shape[-1] > 1:
        terms.append((x[..., :, 1:] - x[..., :, :-1]).abs().mean())
    return torch.stack(terms).mean() if terms else x.new_zeros(())


def _entropy_from_probs(probs_low: torch.Tensor) -> torch.Tensor:
    return -(probs_low * probs_low.clamp_min(1e-8).log()).sum(dim=1).mean()


class CandidateAwareSpatialAdaptiveCorrectionOperator(nn.Module):
    """V1 correction expert bank + nested context×candidate residual router.

    IMPORTANT initialization ordering:
    all V1 modules are constructed first, in the same order as
    SpatialAdaptiveCorrectionOperator V1. Candidate-specific modules are
    appended only afterwards. With the same random seed, every historical V1
    tensor therefore receives the same initialization as V1 before the new
    branch consumes any RNG state.
    """

    def __init__(
        self,
        decoder_channels: int = 32,
        correction_channels: int = 64,
        expert_count: int = 4,
        router_hidden: int = 32,
        router_cell_size_px: int = 32,
        candidate_rank: int = 8,
    ) -> None:
        super().__init__()
        if decoder_channels <= 0 or correction_channels <= 0:
            raise ValueError("feature channel counts must be positive")
        if expert_count < 2:
            raise ValueError("expert_count must be at least 2")
        if router_cell_size_px < 1:
            raise ValueError("router_cell_size_px must be positive")
        if candidate_rank < 1:
            raise ValueError("candidate_rank must be positive")

        self.decoder_channels = int(decoder_channels)
        self.correction_channels = int(correction_channels)
        self.expert_count = int(expert_count)
        self.router_hidden = int(router_hidden)
        self.router_cell_size_px = int(router_cell_size_px)
        self.candidate_rank = int(candidate_rank)

        # ------------------------------------------------------------------
        # Historical V1 modules. DO NOT reorder these without intentionally
        # changing the common-parameter initialization trajectory.
        # ------------------------------------------------------------------
        self.correction_stem = nn.Sequential(
            nn.Conv2d(self.decoder_channels, self.correction_channels, 3, padding=1),
            nn.PReLU(self.correction_channels),
            nn.Conv2d(self.correction_channels, self.correction_channels, 3, padding=1),
            nn.PReLU(self.correction_channels),
        )

        self.router_context = nn.Sequential(
            nn.Conv2d(
                self.decoder_channels + self.correction_channels,
                self.router_hidden,
                kernel_size=1,
            ),
            nn.PReLU(self.router_hidden),
        )
        self.router_body = nn.Sequential(
            nn.Conv2d(self.router_hidden, self.router_hidden, 3, padding=1),
            nn.PReLU(self.router_hidden),
        )
        self.router_logits = nn.Conv2d(self.router_hidden, self.expert_count, 1)
        nn.init.zeros_(self.router_logits.weight)
        nn.init.zeros_(self.router_logits.bias)

        self.experts = nn.ModuleList([
            nn.Conv2d(
                self.correction_channels,
                self.correction_channels,
                kernel_size=3,
                padding=1,
                bias=True,
            )
            for _ in range(self.expert_count)
        ])
        self.post_mix_act = nn.PReLU(self.correction_channels)

        self.correction_flow_head = nn.Sequential(
            nn.Conv2d(self.correction_channels, 32, 3, padding=1),
            nn.PReLU(32),
            nn.Conv2d(32, 2, 3, padding=1),
        )
        last = self.correction_flow_head[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

        # ------------------------------------------------------------------
        # V2.1 candidate-aware residual branch. These modules are deliberately
        # appended *after* all V1 modules.
        # ------------------------------------------------------------------
        self.candidate_state_projection = nn.Conv2d(
            self.router_hidden, self.candidate_rank, kernel_size=1, bias=True
        )
        self.candidate_proposal_projection = nn.Conv2d(
            self.correction_channels, self.candidate_rank, kernel_size=1, bias=True
        )

        # Diagnostic V2 used [proposal_pc, vec(state_pc outer proposal_pc)].
        # We mirror that exact feature family with learned 1x1 projections.
        interaction_channels = self.candidate_rank + self.candidate_rank ** 2
        self.candidate_shared_score = nn.Conv2d(
            interaction_channels, 1, kernel_size=1, bias=True
        )
        nn.init.zeros_(self.candidate_shared_score.weight)
        nn.init.zeros_(self.candidate_shared_score.bias)

    @property
    def candidate_interaction_channels(self) -> int:
        return self.candidate_rank + self.candidate_rank ** 2

    def _candidate_residual_logits(
        self,
        router_state_low: torch.Tensor,
        expert_outputs: torch.Tensor,
        low_hw,
    ):
        """Return centered candidate residual logits and diagnostics.

        Shapes:
          router_state_low: [B,32,h,w]
          expert_outputs:   [B,K,64,H,W]
          proposal_low:     [B,K,64,h,w]
          state_proj:       [B,R,h,w]
          proposal_proj:    [B,K,R,h,w]
          outer:            [B,K,R,R,h,w]
          residual_logits:  [B,K,h,w]
        """
        if expert_outputs.ndim != 5:
            raise ValueError("expert_outputs must be [B,K,C,H,W]")
        batch, experts, channels, height, width = expert_outputs.shape
        if experts != self.expert_count or channels != self.correction_channels:
            raise ValueError(
                f"expert output shape mismatch: {tuple(expert_outputs.shape)}"
            )
        if tuple(router_state_low.shape[-2:]) != tuple(low_hw):
            raise ValueError("router state low-grid shape mismatch")

        # Same candidate representation used by the diagnostic: average-pooled
        # raw expert output before post_mix_act/correction_flow_head.
        flat = expert_outputs.reshape(batch * experts, channels, height, width)
        proposal_low = F.adaptive_avg_pool2d(flat, low_hw).reshape(
            batch, experts, channels, low_hw[0], low_hw[1]
        )
        proposal_centered = proposal_low - proposal_low.mean(dim=1, keepdim=True)

        state_proj = self.candidate_state_projection(router_state_low)
        proposal_proj = self.candidate_proposal_projection(
            proposal_centered.reshape(
                batch * experts, channels, low_hw[0], low_hw[1]
            )
        ).reshape(
            batch, experts, self.candidate_rank, low_hw[0], low_hw[1]
        )

        # Full low-rank bilinear outer interaction (R x R), not merely an
        # additive concatenation. This is the key correction to the failed V1
        # linear candidate probe, where the shared context term canceled out.
        outer = (
            state_proj[:, None, :, None]
            * proposal_proj[:, :, None, :]
        )  # [B,K,R,R,h,w]
        outer = outer.reshape(
            batch,
            experts,
            self.candidate_rank ** 2,
            low_hw[0],
            low_hw[1],
        )
        features = torch.cat((proposal_proj, outer), dim=2)
        score = self.candidate_shared_score(
            features.reshape(
                batch * experts,
                self.candidate_interaction_channels,
                low_hw[0],
                low_hw[1],
            )
        ).reshape(batch, experts, low_hw[0], low_hw[1])

        # Softmax is invariant to an expert-common offset. Center explicitly so
        # the residual has an identifiable zero-sum meaning and cleaner logs.
        delta_logits = score - score.mean(dim=1, keepdim=True)

        diagnostics = {
            "candidate_state_projection_rms": state_proj.detach().square().mean().sqrt(),
            "candidate_proposal_projection_rms": proposal_proj.detach().square().mean().sqrt(),
            "candidate_interaction_feature_rms": features.detach().square().mean().sqrt(),
            "candidate_delta_logit_rms": delta_logits.detach().square().mean().sqrt(),
            "candidate_delta_logit_abs_mean": delta_logits.detach().abs().mean(),
            "candidate_delta_logit_max_abs": delta_logits.detach().abs().amax(),
        }
        return delta_logits, diagnostics

    def forward(self, decoder_feature: torch.Tensor):
        if decoder_feature.ndim != 4:
            raise ValueError("decoder_feature must be BCHW")
        if decoder_feature.shape[1] != self.decoder_channels:
            raise ValueError(
                f"decoder feature has {decoder_feature.shape[1]} channels; "
                f"expected {self.decoder_channels}"
            )
        _, _, height, width = decoder_feature.shape

        correction_repr = self.correction_stem(decoder_feature)
        context = self.router_context(torch.cat((decoder_feature, correction_repr), dim=1))

        low_h = max(int(round(height / float(self.router_cell_size_px))), 1)
        low_w = max(int(round(width / float(self.router_cell_size_px))), 1)
        low_hw = (low_h, low_w)
        context_low = F.adaptive_avg_pool2d(context, low_hw)
        router_state_low = self.router_body(context_low)

        # Historical V1 state-only logits are preserved verbatim.
        state_logits_low = self.router_logits(router_state_low)
        state_probs_low = state_logits_low.softmax(dim=1)

        expert_outputs = torch.stack(
            [expert(correction_repr) for expert in self.experts], dim=1
        )  # [B,K,C,H,W]

        delta_logits_low, candidate_audit = self._candidate_residual_logits(
            router_state_low, expert_outputs, low_hw
        )
        final_logits_low = state_logits_low + delta_logits_low
        probs_low = final_logits_low.softmax(dim=1)

        probs = F.interpolate(
            probs_low, size=(height, width), mode="bilinear", align_corners=True
        )
        probs = probs.clamp_min(0.0)
        probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-8)

        mixed = (probs[:, :, None] * expert_outputs).sum(dim=1)
        mixed = self.post_mix_act(mixed)
        correction_control = self.correction_flow_head(mixed)

        usage = probs_low.mean(dim=(0, 2, 3))
        state_usage = state_probs_low.mean(dim=(0, 2, 3))
        entropy = _entropy_from_probs(probs_low)
        state_entropy = _entropy_from_probs(state_probs_low)

        audit = {
            "router_usage": usage.detach(),
            "state_router_usage": state_usage.detach(),
            "router_entropy": entropy.detach(),
            "router_max_probability": probs_low.detach().amax(dim=1).mean(),
            "router_spatial_std": probs_low.detach().std(dim=(-2, -1), unbiased=False).mean(),
            "router_tv": _tv2d(probs_low.detach()),
            "state_router_entropy": state_entropy.detach(),
            "state_router_max_probability": state_probs_low.detach().amax(dim=1).mean(),
            "state_router_spatial_std": state_probs_low.detach().std(
                dim=(-2, -1), unbiased=False
            ).mean(),
            "state_router_tv": _tv2d(state_probs_low.detach()),
            # L1 is summed over experts per cell. 0 means candidate branch has
            # no functional routing effect; maximum is 2 for distributions.
            "final_vs_state_router_l1": (
                probs_low.detach() - state_probs_low.detach()
            ).abs().sum(dim=1).mean(),
            "correction_repr_rms": correction_repr.detach().square().mean().sqrt(),
            "mixed_repr_rms": mixed.detach().square().mean().sqrt(),
            "correction_control_rms": correction_control.detach().square().mean().sqrt(),
            "router_low_h": correction_control.new_tensor(float(low_h)),
            "router_low_w": correction_control.new_tensor(float(low_w)),
            **candidate_audit,
        }
        return (
            correction_control,
            probs_low,
            state_probs_low,
            delta_logits_low,
            audit,
        )


class CandidateAwarePreserveCorrectDiffeomorphicV2_1(nn.Module):
    """V1 registration model with only the routing decision upgraded."""

    NEW_STATE_PREFIXES = ("adaptive_correction.",)

    def __init__(
        self,
        backbone: nn.Module,
        integration_steps: int = 6,
        velocity_limit: float = 0.25,
        correction_channels: int = 64,
        expert_count: int = 4,
        router_hidden: int = 32,
        router_cell_size_px: int = 32,
        candidate_rank: int = 8,
        integrator_cls: Optional[Type[nn.Module]] = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.velocity_limit = float(velocity_limit)
        if self.velocity_limit <= 0:
            raise ValueError("velocity_limit must be positive")
        if integrator_cls is None:
            from TransModels.ReliabilityRoutedDiffeomorphic import ScalingAndSquaring
            integrator_cls = ScalingAndSquaring
        self.integrator = integrator_cls(int(integration_steps))
        self.adaptive_correction = CandidateAwareSpatialAdaptiveCorrectionOperator(
            decoder_channels=32,
            correction_channels=correction_channels,
            expert_count=expert_count,
            router_hidden=router_hidden,
            router_cell_size_px=router_cell_size_px,
            candidate_rank=candidate_rank,
        )

        if not hasattr(self.backbone, "backbone"):
            raise TypeError("correspondence backbone must expose .backbone (LDMMorph)")
        ldmmorph = self.backbone.backbone
        if not hasattr(ldmmorph, "reg_head"):
            raise TypeError("LDMMorph backbone must expose reg_head")
        self._decoder_feature = None
        self._reg_head_hook = ldmmorph.reg_head.register_forward_pre_hook(
            self._capture_decoder_feature
        )

    def _capture_decoder_feature(self, module, inputs):
        del module
        if len(inputs) != 1:
            raise RuntimeError("reg_head pre-hook expected exactly one decoder tensor")
        feature = inputs[0]
        if feature.ndim != 4 or feature.shape[1] != 32:
            raise RuntimeError(
                f"unexpected decoder feature before reg_head: {tuple(feature.shape)}"
            )
        self._decoder_feature = feature

    @staticmethod
    def _extract_raw_velocity(raw):
        return raw[0] if isinstance(raw, (tuple, list)) else raw

    def _bounded_residual_velocity(
        self, base_velocity: torch.Tensor, correction_control: torch.Tensor
    ) -> torch.Tensor:
        if base_velocity.shape != correction_control.shape:
            raise ValueError("base/correction velocity shape mismatch")
        a = torch.tanh(correction_control)
        delta = a * self.velocity_limit - a.abs() * base_velocity
        final = base_velocity + delta
        if not torch.is_grad_enabled():
            if float(final.detach().abs().max()) > self.velocity_limit + 1e-5:
                raise RuntimeError("bounded residual velocity contract failed")
        return delta

    @property
    def finest_fusion(self):
        return self.backbone.finest_fusion

    def forward(
        self,
        moving,
        fixed,
        *scores,
        correspondence=None,
        moving_semantic=None,
        fixed_semantic=None,
    ) -> Dict[str, torch.Tensor]:
        self._decoder_feature = None
        raw = self.backbone(
            moving,
            fixed,
            *scores,
            correspondence=correspondence,
            moving_semantic=moving_semantic,
            fixed_semantic=fixed_semantic,
        )
        raw_base_velocity = self._extract_raw_velocity(raw)
        decoder_feature = self._decoder_feature
        self._decoder_feature = None
        if decoder_feature is None:
            raise RuntimeError("reg_head pre-hook did not capture decoder feature")

        base_velocity = self.velocity_limit * torch.tanh(
            raw_base_velocity / self.velocity_limit
        )
        base_displacement = self.integrator(base_velocity)

        (
            correction_control,
            router_probs_low,
            state_router_probs_low,
            candidate_delta_logits_low,
            routing_audit,
        ) = self.adaptive_correction(decoder_feature)
        correction_velocity = self._bounded_residual_velocity(
            base_velocity, correction_control
        )
        final_velocity = base_velocity + correction_velocity
        displacement = self.integrator(final_velocity)

        routing_audit = {
            **routing_audit,
            "base_velocity_rms": base_velocity.detach().square().mean().sqrt(),
            "correction_velocity_rms": correction_velocity.detach().square().mean().sqrt(),
            "final_velocity_rms": final_velocity.detach().square().mean().sqrt(),
            "correction_to_base_rms_ratio": (
                correction_velocity.detach().square().mean().sqrt()
                / base_velocity.detach().square().mean().sqrt().clamp_min(1e-8)
            ),
            "velocity_near_limit_fraction": (
                final_velocity.detach().abs() >= .98 * self.velocity_limit
            ).float().mean(),
        }
        return {
            "velocity": final_velocity,
            "displacement": displacement,
            "base_velocity": base_velocity,
            "base_displacement": base_displacement,
            "correction_velocity": correction_velocity,
            "correction_control": correction_control,
            "router_probs_low": router_probs_low,
            "state_router_probs_low": state_router_probs_low,
            "candidate_delta_logits_low": candidate_delta_logits_low,
            "routing_audit": routing_audit,
        }


def parameter_count(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def candidate_parameter_count(
    module: CandidateAwarePreserveCorrectDiffeomorphicV2_1,
) -> int:
    op = module.adaptive_correction
    parts = (
        op.candidate_state_projection,
        op.candidate_proposal_projection,
        op.candidate_shared_score,
    )
    return int(sum(parameter_count(part) for part in parts))


def correction_parameter_count(
    module: CandidateAwarePreserveCorrectDiffeomorphicV2_1,
) -> int:
    return parameter_count(module.adaptive_correction)
