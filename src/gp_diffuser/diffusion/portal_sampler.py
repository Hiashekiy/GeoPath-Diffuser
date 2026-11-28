"""DDIM sampler for branch B (Portal latent diffusion, spec §5.2 / §5.5).

The state is the Portal latent ``U_t [B,N,2]``; the model predicts ``x0`` and the
DDIM update rebuilds ``eps`` from ``(U_t, x0_hat)`` exactly like the branch-A
sampler (same maths, independent model and checkpoint).  After the reverse
process:

1. radial projection into the open unit disk   ``||u_i|| <= 1 - eps``,
2. affine decode ``p_i = c_i + B_i u_i``,
3. polyline ``[S, p_1, ..., p_N, G]`` with the fixed endpoints,
4. optional geometric certificate (per-segment half-space check, spec §8).

Branch B starts from its OWN Gaussian noise: no branch-A state is ever fed in
(spec §3.3 / §15.4).
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np
import torch

from ..safety.portal_geometry import PortalSet, path_safety_certificate
from .sampler_conditional_dit import ddim_step, pick_times

__all__ = ["PortalSampler", "decode_portal_path", "project_unit_disk_torch"]


def project_unit_disk_torch(latents: torch.Tensor, epsilon: float = 1.0e-3
                            ) -> torch.Tensor:
    """Differentiable-free radial projection ``u -> u * min(1, (1-eps)/||u||)``."""
    norm = torch.linalg.norm(latents, dim=-1, keepdim=True)
    scale = torch.clamp((1.0 - float(epsilon)) / norm.clamp_min(1e-12), max=1.0)
    return latents * scale


def decode_portal_path(centers: torch.Tensor, matrices: torch.Tensor,
                       latents: torch.Tensor, start_goal: torch.Tensor
                       ) -> torch.Tensor:
    """``[B,N,2]`` latents -> polyline ``[B,N+2,2]`` = ``[S, p_1..p_N, G]``."""
    points = centers + torch.einsum("bnij,bnj->bni", matrices, latents)
    return torch.cat([start_goal[:, 0:1], points, start_goal[:, 1:2]], dim=1)


class PortalSampler:
    """DDIM reverse process over Portal latents with affine decoding."""

    def __init__(self, model, schedule, device: str = "cpu", cfg: Optional[dict] = None):
        self.model = model
        self.schedule = schedule
        self.device = device
        self.cfg = dict(cfg or {})
        sampling = dict(self.cfg.get("portal_sampling") or {})
        self.steps = int(sampling.get("steps", schedule.num_timesteps))
        self.disk_epsilon = float(sampling.get("disk_epsilon", 1.0e-3))
        self.certificate_tol = float(sampling.get("certificate_tol_scene", 1.0e-6))

    @torch.no_grad()
    def sample(self, centers: torch.Tensor, matrices: torch.Tensor,
               features: torch.Tensor, start_goal: torch.Tensor,
               heading: Optional[torch.Tensor] = None,
               heading_valid: Optional[torch.Tensor] = None,
               steps: Optional[int] = None, seed: Optional[int] = None,
               project: bool = True, regions: Optional[List[List[Dict]]] = None,
               progress: Optional[torch.Tensor] = None) -> Dict:
        """Sample ``U_0``, decode the path and (optionally) certify it.

        ``regions[b]`` is the ordered convex-region list of sample ``b`` (needed
        only for the certificate).  ``centers/matrices/features`` are the Portal
        condition of the SAME geometry branch B was trained on.
        """
        if seed is not None:
            torch.manual_seed(int(seed))
        centers = centers.to(self.device).float()
        matrices = matrices.to(self.device).float()
        features = features.to(self.device).float()
        start_goal = start_goal.to(self.device).float()
        if heading is not None:
            heading = heading.to(self.device).float()
        if heading_valid is not None:
            heading_valid = heading_valid.to(self.device).float()
        B, N, _ = centers.shape

        t_all = time.perf_counter()
        condition = self.model.build_condition(features, start_goal, heading,
                                               heading_valid)
        condition_kv = self.model.build_condition_kv(condition)

        steps = int(steps or self.steps)
        times = pick_times(int(self.schedule.num_timesteps), steps) \
            or list(range(int(self.schedule.num_timesteps)))
        reverse = list(reversed(times))
        sqrt_ab = self.schedule.sqrt_alphas_cumprod.to(self.device).float()
        sqrt_1ma = self.schedule.sqrt_one_minus_alphas_cumprod.to(self.device).float()

        u = torch.randn(B, N, 2, device=self.device, dtype=torch.float32)
        for i, t_cur in enumerate(reverse):
            t_prev = reverse[i + 1] if i + 1 < len(reverse) else -1
            t_tensor = torch.full((B,), int(t_cur), device=self.device,
                                  dtype=torch.long)
            pred = self.model(u_t=u, t=t_tensor, condition=condition,
                              condition_kv=condition_kv)
            if int(t_prev) < 0:
                u = pred                       # last step: x0_hat IS the sample
                break
            u = ddim_step(u, pred, sqrt_ab, sqrt_1ma, int(t_cur), int(t_prev))

        raw = u
        if project:
            u = project_unit_disk_torch(u, self.disk_epsilon)
        path = decode_portal_path(centers, matrices, u, start_goal)

        certificates: List[Dict] = []
        if regions is not None:
            for b in range(B):
                portal_set = PortalSet(
                    centers=centers[b].detach().cpu().numpy(),
                    matrices=matrices[b].detach().cpu().numpy(),
                    features=features[b].detach().cpu().numpy(),
                    progress=(np.zeros(N) if progress is None
                              else progress[b].detach().cpu().numpy()),
                    residuals=np.zeros(N), intersection_area=np.zeros(N),
                    regions=list(regions[b]) if b < len(regions) else [])
                certificates.append(path_safety_certificate(
                    path[b].detach().cpu().numpy(), portal_set,
                    tol=self.certificate_tol))
        return {
            "latents": u,
            "latents_raw": raw,
            "points": path[:, 1:-1],
            "path": path,
            "certificates": certificates,
            "steps": len(reverse),
            "timing_s": time.perf_counter() - t_all,
        }
