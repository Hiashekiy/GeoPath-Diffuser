"""Portal Latent DiT: branch B of the two-stage design (spec §5).

A separate, independently trained diffusion model over **Portal latents**

    U_0 = [u_1, ..., u_N] in R^{N x 2},   u_i in the unit disk,

whose affine decoding ``p_i = c_i + B_i u_i`` lands inside the Portal ellipse
``E_i`` and therefore inside ``C_i n C_{i+1}`` (the geometric safety argument,
spec §8).

Reuse boundary (spec §5.4 / §12.4): the shared DiT building blocks are reused
verbatim -- :class:`~gp_diffuser.models.conditional_dit.DiTBlock` (self-attention,
cross-attention, AdaLN-Zero modulation, MLP), :class:`Attention`,
:class:`TimestepEmbedder`, :class:`StartGoalEncoder` and :func:`sincos_1d`.  What
is NEW and independent is everything that defines the state: the 2 -> hidden
state projection, the Portal-ellipse condition encoder, the Portal order
encoding, the output head and the checkpoint identity.  Branch A is never
imported into a training graph here, and this module never reads map features
(spec §5.3: no Occupancy / SDF / MapConditionEncoder output).

Portal tokens are fully connected through self-attention: the model may trade one
Portal against another, which is what the final polyline needs.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .condition_encoders import StartGoalEncoder, TimestepEmbedder, sincos_1d
from .conditional_dit import DiTBlock

__all__ = ["PORTAL_ARCHITECTURE_VERSION", "PortalLatentDiT"]

PORTAL_ARCHITECTURE_VERSION = "portal_latent_dit_v1"


class PortalLatentDiT(nn.Module):
    """``U_t [B,N,2]`` + Portal ellipses + S/G (+ heading) -> ``x0_hat [B,N,2]``.

    ``x0`` prediction is used throughout branch B (spec §5.4 / §7.1): the head
    predicts the CLEAN Portal latent, and the DDIM update rebuilds ``eps`` from
    it.  The model has no fixed ``N``: the number of Portals is a runtime
    property of the geometry (``N = K - 1``), so only the token count of the
    self-attention changes.
    """

    architecture_version = PORTAL_ARCHITECTURE_VERSION

    def __init__(self, hidden_dim: int = 384, depth: int = 12, num_heads: int = 6,
                 mlp_ratio: float = 4.0, ellipse_feature_dim: int = 6,
                 dropout: float = 0.0, max_portals: int = 512):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.depth = int(depth)
        self.num_heads = int(num_heads)
        self.mlp_ratio = float(mlp_ratio)
        self.ellipse_feature_dim = int(ellipse_feature_dim)
        self.max_portals = int(max_portals)
        self.dropout = nn.Dropout(float(dropout)) if float(dropout) > 0 else nn.Identity()

        self.state_embed = nn.Linear(2, self.hidden_dim)
        self.ellipse_embed = nn.Sequential(
            nn.Linear(self.ellipse_feature_dim, self.hidden_dim), nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim))
        self.t_embedder = TimestepEmbedder(self.hidden_dim)
        self.start_goal = StartGoalEncoder(self.hidden_dim)
        self.blocks = nn.ModuleList([
            DiTBlock(self.hidden_dim, self.num_heads, self.mlp_ratio)
            for _ in range(self.depth)])
        # Branch B has no safety-feature branch at all: drop the block's unused
        # Safety-Cross-Attention and its gate so the checkpoint contains exactly
        # the parameters that are trained (spec §12.4: nothing silently shared).
        for block in self.blocks:
            del block.safety_cross_attn
            block.safety_gate = None
        self.final_norm = nn.LayerNorm(self.hidden_dim, elementwise_affine=True, eps=1e-6)
        self.head = nn.Linear(self.hidden_dim, 2)
        # AdaLN-Zero + zero head: the untrained model predicts exactly U_0 = 0,
        # i.e. the Portal CENTRES (the geometry's own "straight" prior)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    # ------------------------------------------------------------- conditions
    def portal_position(self, count: int, device=None,
                        dtype=torch.float32) -> torch.Tensor:
        """``[count, D]`` order encoding of the Portal sequence."""
        return sincos_1d(int(count), self.hidden_dim, device=device, dtype=dtype)

    def build_condition(self, ellipse_feature: torch.Tensor,
                        start_goal: torch.Tensor,
                        heading: Optional[torch.Tensor] = None,
                        heading_valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``[B,N,6]`` + S/G (+heading) -> condition memory ``[B,N+2,D]``.

        The first ``N`` tokens are the Portal ellipses (feature MLP + order
        encoding); the last two are the start and goal tokens, which carry the
        fixed endpoints the diffusion state never predicts (spec §6.4).
        """
        if ellipse_feature.dim() != 3:
            raise ValueError("ellipse_feature must be [B,N,F], got %s"
                             % (tuple(ellipse_feature.shape),))
        N = int(ellipse_feature.shape[1])
        if N > self.max_portals:
            raise ValueError("N=%d exceeds max_portals=%d" % (N, self.max_portals))
        tokens = self.ellipse_embed(ellipse_feature)
        tokens = tokens + self.portal_position(N, device=tokens.device,
                                               dtype=tokens.dtype)[None]
        sg = self.start_goal(start_goal, heading, heading_valid)
        return torch.cat([tokens, sg], dim=1)

    def build_condition_kv(self, condition: torch.Tensor) -> List[tuple]:
        """Per-block K/V of the condition memory (frozen across DDIM steps)."""
        return [b.map_cross_attn.project_kv(condition) for b in self.blocks]

    # ---------------------------------------------------------------- forward
    def forward(self, u_t: torch.Tensor, t: torch.Tensor,
                ellipse_feature: Optional[torch.Tensor] = None,
                start_goal: Optional[torch.Tensor] = None,
                heading: Optional[torch.Tensor] = None,
                heading_valid: Optional[torch.Tensor] = None,
                condition: Optional[torch.Tensor] = None,
                condition_kv: Optional[List[tuple]] = None) -> torch.Tensor:
        """``u_t [B,N,2]`` + timestep -> predicted clean Portal latent ``[B,N,2]``."""
        if u_t.dim() != 3 or u_t.shape[-1] != 2:
            raise ValueError("u_t must be [B,N,2], got %s" % (tuple(u_t.shape),))
        if condition is None and condition_kv is None:
            if ellipse_feature is None or start_goal is None:
                raise ValueError("provide ellipse_feature + start_goal, or condition")
            condition = self.build_condition(ellipse_feature, start_goal, heading,
                                             heading_valid)
        if condition is not None and condition.shape[1] != u_t.shape[1] + 2:
            raise ValueError("condition must have N+2 tokens, got %d for N=%d"
                             % (condition.shape[1], u_t.shape[1]))
        N = int(u_t.shape[1])
        x = self.state_embed(u_t) + self.portal_position(N, device=u_t.device,
                                                        dtype=u_t.dtype)[None]
        c = self.t_embedder(t)
        for i, block in enumerate(self.blocks):
            x = block(x, c, condition, None, None,
                      map_kv=None if condition_kv is None else condition_kv[i])
            x = self.dropout(x)
        return self.head(self.final_norm(x))

    # -------------------------------------------------------------- reporting
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def config_dict(self) -> Dict:
        return {
            "architecture_version": PORTAL_ARCHITECTURE_VERSION,
            "backbone": "portal_latent_dit",
            "state": "portal_latent",           # U in the unit disk, [N,2]
            "prediction_type": "x0",
            "hidden_dim": self.hidden_dim,
            "depth": self.depth,
            "num_heads": self.num_heads,
            "mlp_ratio": self.mlp_ratio,
            "ellipse_feature_dim": self.ellipse_feature_dim,
            "max_portals": self.max_portals,
            "conditions": ["portal_ellipse_feature", "start_goal", "heading"],
            "map_features": False,              # spec §5.3: no map, ever
            "parameters": self.num_parameters(),
        }
