"""CC-LWCA with a frozen cross-scale diffusion correspondence anchor."""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from xcat_cc_lwca_common_v1 import METHODS


SWIN_QUERY_METHODS = frozenset((
    "v2_swin_context_r1",
    "v2_swin_context_r0",
    "v2_swin_context_r1_shuffle",
))


def sample_at_offset(feature: torch.Tensor, offset: torch.Tensor):
    """Sample feature at x + (dy,dx) for every Fixed-grid location x."""
    if feature.shape[0] != offset.shape[0] or offset.shape[1] != 2:
        raise ValueError("feature/offset batch contract mismatch")
    height, width = offset.shape[-2:]
    if feature.shape[-2:] != (height, width):
        raise ValueError(
            "sampled feature and displacement must use the same spatial grid"
        )
    yy = torch.linspace(-1, 1, height, device=feature.device, dtype=feature.dtype)
    xx = torch.linspace(-1, 1, width, device=feature.device, dtype=feature.dtype)
    grid_y, grid_x = torch.meshgrid(yy, xx, indexing="ij")
    grid = torch.stack((grid_x, grid_y), dim=-1)[None].expand(feature.shape[0], -1, -1, -1).clone()
    grid[..., 0] += offset[:, 1] * (2.0 / max(width - 1, 1))
    grid[..., 1] += offset[:, 0] * (2.0 / max(height - 1, 1))
    valid = (
        (grid[..., 0] >= -1) & (grid[..., 0] <= 1)
        & (grid[..., 1] >= -1) & (grid[..., 1] <= 1)
    )
    sampled = F.grid_sample(feature, grid, mode="bilinear", padding_mode="zeros",
                            align_corners=True)
    return sampled, valid[:, None]


class SemanticCandidateAttention(nn.Module):
    """Fixed raw LDM supplies Q; correspondence-sampled Moving raw LDM supplies K/V."""

    def __init__(self, semantic_channels=128, context_channels=64,
                 fusion_channels=64, heads=4):
        super().__init__()
        if fusion_channels % heads:
            raise ValueError("fusion_channels must be divisible by heads")
        self.fusion_channels = int(fusion_channels)
        self.heads = int(heads)
        self.head_dim = self.fusion_channels // self.heads
        self.query = nn.Conv2d(int(semantic_channels), self.fusion_channels, 1, bias=False)
        self.context_query = nn.Conv2d(
            int(context_channels), self.fusion_channels, 1, bias=False
        )
        nn.init.zeros_(self.context_query.weight)
        self.key = nn.Conv2d(int(semantic_channels), self.fusion_channels, 1, bias=False)
        self.value = nn.Conv2d(int(semantic_channels), self.fusion_channels, 1, bias=False)
        self.posterior_scale_raw = nn.Parameter(torch.tensor(0.54132485))
        self.relative_bias = nn.Parameter(torch.zeros(self.heads, 9))

    def _relative_bias(self, lattice: torch.Tensor) -> torch.Tensor:
        indices = ((lattice[:, 0].to(torch.long) + 1) * 3
                   + lattice[:, 1].to(torch.long) + 1)
        if bool(((indices < 0) | (indices >= 9)).any()):
            raise ValueError("CC-LWCA V1 supports only residual radius zero or one")
        return self.relative_bias[:, indices]

    def forward(self, fixed_semantic: torch.Tensor, moving_semantic: torch.Tensor,
                pair_swin: torch.Tensor, payload: Dict[str, torch.Tensor],
                use_swin_context: bool):
        center = payload["center"]
        probability = payload["probability"].clamp_min(1e-8)
        lattice = payload["lattice"]
        if probability.shape[1] != lattice.shape[0]:
            raise ValueError("posterior/lattice candidate mismatch")
        if fixed_semantic.shape != moving_semantic.shape:
            raise ValueError("explicit Fixed/Moving semantic streams must align")
        if pair_swin.shape[-2:] != fixed_semantic.shape[-2:]:
            raise ValueError("pair-Swin and raw LDM semantics must share one finest grid")
        batch, _, height, width = fixed_semantic.shape
        if center.shape[-2:] != (height, width):
            raise ValueError("correspondence center does not align with finest context")
        fixed_query_native = self.query(fixed_semantic)
        context_query_native = self.context_query(pair_swin)
        if not use_swin_context:
            context_query_native = torch.zeros_like(context_query_native)
        query_native = fixed_query_native + context_query_native
        query = query_native.view(
            batch, self.heads, self.head_dim, height, width
        )
        key_native, value_native = self.key(moving_semantic), self.value(moving_semantic)
        keys, values, valids = [], [], []
        for delta in lattice:
            candidate = center.clone()
            candidate[:, 0] += delta[0]
            candidate[:, 1] += delta[1]
            key, valid_key = sample_at_offset(key_native, candidate)
            value, valid_value = sample_at_offset(value_native, candidate)
            if not torch.equal(valid_key, valid_value):
                raise RuntimeError("K/V sampling validity mismatch")
            keys.append(key.view(batch, self.heads, self.head_dim, height, width))
            values.append(value.view(batch, self.heads, self.head_dim, height, width))
            valids.append(valid_key & valid_value)
        keys = torch.stack(keys, dim=2)
        values = torch.stack(values, dim=2)
        valid = torch.stack(valids, dim=2)[:, 0]
        semantic_logits = (
            (query[:, :, None] * keys).sum(3) * (self.head_dim ** -0.5)
        )
        posterior_scale = F.softplus(self.posterior_scale_raw)
        geometry_logits = posterior_scale * probability[:, None].log()
        semantic_valid = semantic_logits.masked_select(
            valid[:, None].expand_as(semantic_logits)
        )
        geometry_valid = geometry_logits.masked_select(
            valid[:, None].expand_as(geometry_logits)
        )
        semantic_std = (
            semantic_valid.detach().std(unbiased=False)
            if semantic_valid.numel() > 1 else semantic_logits.new_zeros(())
        )
        geometry_std = (
            geometry_valid.detach().std(unbiased=False)
            if geometry_valid.numel() > 1 else semantic_logits.new_zeros(())
        )
        logits = semantic_logits + geometry_logits
        logits = logits + self._relative_bias(lattice)[None, :, :, None, None]
        logits = logits.masked_fill(valid[:, None] <= 0, -1e4)
        attention = logits.softmax(2)
        any_valid = (valid.sum(1, keepdim=True) > 0).to(attention.dtype)
        attention = attention * any_valid[:, None]
        message = (attention[:, :, :, None] * values).sum(2).reshape(
            batch, self.fusion_channels, height, width
        )
        return message, {
            "posterior_scale": posterior_scale.detach(),
            "fixed_query_norm": fixed_query_native.detach().square().mean().sqrt(),
            "context_query_norm": context_query_native.detach().square().mean().sqrt(),
            "context_to_fixed_query_ratio": (
                context_query_native.detach().square().mean().sqrt()
                / fixed_query_native.detach().square().mean().sqrt().clamp_min(1e-8)
            ),
            "semantic_logit_std": semantic_std,
            "geometry_logit_std": geometry_std,
            "geometry_to_semantic_std_ratio": geometry_std / semantic_std.clamp_min(1e-8),
            "valid_fraction": valid.detach().float().mean(),
            "valid_candidates_per_pixel": valid.detach().float().sum(1).mean(),
            "no_valid_pixel_fraction": (valid.detach().sum(1) == 0).float().mean(),
            # `valid` is boolean; constructing this scalar from `valid` would
            # silently cast every positive candidate count to True (=1).
            "candidate_count": semantic_logits.new_tensor(float(valid.shape[1])),
            "attention_entropy": -(
                attention.detach() * attention.detach().clamp_min(1e-8).log()
            ).sum(2).mean(),
        }


class CorrespondenceConditionedFinestFusion(nn.Module):
    """True finest-LWCA replacement for unified modes; exact old path for Original."""

    def __init__(self, base_lwca: nn.Module, pair_score_channels=256,
                 pair_channels=64, fusion_channels=64, heads=4):
        super().__init__()
        if pair_score_channels % 4:
            raise ValueError("pair score channels must split into MA,MB,FA,FB")
        self.base_lwca = base_lwca
        moving_channels = pair_score_channels // 2
        self.semantic_attention = SemanticCandidateAttention(
            moving_channels, pair_channels, fusion_channels, heads
        )
        self.global_fuse = nn.Sequential(
            nn.Conv2d(pair_channels + fusion_channels, fusion_channels, 1), nn.PReLU(),
            nn.Conv2d(fusion_channels, fusion_channels, 3, padding=1),
        )
        self.latent_fuse = nn.Sequential(
            nn.Conv2d(moving_channels + fusion_channels, fusion_channels, 1), nn.PReLU(),
            nn.Conv2d(fusion_channels, fusion_channels, 3, padding=1),
        )
        self._method = "original_lgca"
        self._payload = None
        self._moving_semantic = None
        self._fixed_semantic = None
        self._call_index = 0
        self._cached_second = None
        self._audit = {}

    def set_pair_context(self, method: str, payload, moving_semantic=None,
                         fixed_semantic=None):
        if method not in METHODS:
            raise ValueError(f"unknown CC-LWCA method: {method}")
        if method != "original_lgca":
            if payload is None:
                raise ValueError("unified CC-LWCA requires correspondence payload")
            if moving_semantic is None or fixed_semantic is None:
                raise ValueError(
                    "unified CC-LWCA requires explicit Moving/Fixed semantics"
                )
            if moving_semantic.shape != fixed_semantic.shape:
                raise ValueError("explicit Moving/Fixed semantic shapes differ")
        self._method = method
        self._payload = payload
        self._moving_semantic = moving_semantic
        self._fixed_semantic = fixed_semantic
        self._call_index = 0
        self._cached_second = None
        self._audit = {}

    def clear_pair_context(self, verify_calls=True):
        if verify_calls and self._call_index != 2:
            raise RuntimeError(f"finest fusion expected two calls, got {self._call_index}")
        self._payload = None
        self._moving_semantic = None
        self._fixed_semantic = None
        self._cached_second = None

    @property
    def audit(self):
        return self._audit

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        if self._method == "original_lgca":
            self._call_index += 1
            native = self.base_lwca(x, y)
            self._audit = {
                "message_norm": native.new_zeros(()),
                "global_skip_norm": native.detach().square().mean().sqrt(),
                "latent_skip_norm": native.detach().square().mean().sqrt(),
                "valid_fraction": native.new_ones(()),
                "valid_candidates_per_pixel": native.new_zeros(()),
                "no_valid_pixel_fraction": native.new_zeros(()),
                "candidate_count": native.new_zeros(()),
                "attention_entropy": native.new_zeros(()),
                "posterior_scale": F.softplus(
                    self.semantic_attention.posterior_scale_raw.detach()
                ),
                "semantic_logit_std": native.new_zeros(()),
                "geometry_logit_std": native.new_zeros(()),
                "geometry_to_semantic_std_ratio": native.new_zeros(()),
                "fixed_query_norm": native.new_zeros(()),
                "context_query_norm": native.new_zeros(()),
                "context_to_fixed_query_ratio": native.new_zeros(()),
                "old_lwca_called": native.new_ones(()),
            }
            return native
        if self._call_index == 0:
            # Original call order is lwca1(swin_pair, ldm_pair).
            swin_pair = x
            if self._fixed_semantic.shape[-2:] != swin_pair.shape[-2:]:
                raise ValueError(
                    "raw Fixed LDM semantics and finest Swin context must use "
                    "the same spatial grid"
                )
            message, attention_audit = self.semantic_attention(
                self._fixed_semantic, self._moving_semantic, swin_pair,
                self._payload, self._method in SWIN_QUERY_METHODS
            )
            global_skip = self.global_fuse(torch.cat((swin_pair, message), dim=1))
            latent_skip = self.latent_fuse(
                torch.cat((self._fixed_semantic, message), dim=1)
            )
            self._cached_second = latent_skip
            self._call_index = 1
            self._audit = {
                **attention_audit,
                "message_norm": message.detach().square().mean().sqrt(),
                "global_skip_norm": global_skip.detach().square().mean().sqrt(),
                "latent_skip_norm": latent_skip.detach().square().mean().sqrt(),
                "old_lwca_called": global_skip.new_zeros(()),
            }
            return global_skip
        if self._call_index == 1:
            if self._cached_second is None:
                raise RuntimeError("unified latent skip was not cached")
            self._call_index = 2
            return self._cached_second
        raise RuntimeError("finest fusion called more than twice")


class CorrespondenceConditionedLDMMorph(nn.Module):
    def __init__(self, backbone: nn.Module, method: str, pair_score_channels=256):
        super().__init__()
        if method not in METHODS:
            raise ValueError(f"unknown method: {method}")
        if not hasattr(backbone, "lwca1"):
            raise TypeError("LDMMorph backbone must expose lwca1")
        backbone.lwca1 = CorrespondenceConditionedFinestFusion(
            backbone.lwca1, pair_score_channels=pair_score_channels
        )
        self.backbone = backbone
        self.method = method

    @property
    def finest_fusion(self):
        return self.backbone.lwca1

    def forward(self, moving, fixed, *scores, correspondence=None,
                moving_semantic=None, fixed_semantic=None):
        if len(scores) != 4:
            raise ValueError("LDMMorph requires four paired LDM scores")
        module = self.finest_fusion
        module.set_pair_context(
            self.method, correspondence, moving_semantic, fixed_semantic
        )
        try:
            output = self.backbone(moving, fixed, *scores)
        except Exception:
            module.clear_pair_context(verify_calls=False)
            raise
        module.clear_pair_context(verify_calls=True)
        return output


class CorrespondenceConditionedDiffeomorphic(nn.Module):
    def __init__(self, backbone: CorrespondenceConditionedLDMMorph,
                 integration_steps=6, velocity_limit=.25):
        super().__init__()
        from TransModels.ReliabilityRoutedDiffeomorphic import ScalingAndSquaring
        self.backbone = backbone
        self.integrator = ScalingAndSquaring(int(integration_steps))
        self.velocity_limit = float(velocity_limit)
        if self.velocity_limit <= 0:
            raise ValueError("velocity_limit must be positive")

    def forward(self, moving, fixed, *scores, correspondence=None,
                moving_semantic=None, fixed_semantic=None):
        raw = self.backbone(
            moving, fixed, *scores, correspondence=correspondence,
            moving_semantic=moving_semantic, fixed_semantic=fixed_semantic,
        )
        velocity = raw[0] if isinstance(raw, (tuple, list)) else raw
        velocity = self.velocity_limit * torch.tanh(velocity / self.velocity_limit)
        return {"velocity": velocity, "displacement": self.integrator(velocity)}


def parameter_count(module: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in module.parameters()
                   if parameter.requires_grad))
