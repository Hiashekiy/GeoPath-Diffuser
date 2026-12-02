"""Frozen path-progress correspondence and squared-hinge ellipse guidance."""
from dataclasses import dataclass

import numpy as np
import torch

from ..safety.bspline_sample_constraints import uniform_arc_length_params


@dataclass(frozen=True)
class EllipseTube:
    basis: torch.Tensor           # [B,M,C]
    centers: torch.Tensor         # [B,M,2,2], two centers per sample
    whitening: torch.Tensor       # [B,M,2,2,2], diag(1/a,1/b) @ R.T
    log_weights: torch.Tensor      # [B,M,2]
    valid: torch.Tensor           # [B,M]
    temperature: float


def build_ellipse_tube(codec, reference_controls, ellipses, valid, anchors,
                       num_samples=256, lookup_points=1024, temperature=0.02):
    """Map frozen B-spline arc-length fractions onto ordered ellipse stations."""
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("ellipse temperature must be positive and finite")
    if anchors.ndim != 1 or len(anchors) != ellipses.shape[1] or len(anchors) < 2:
        raise ValueError("ellipse tube requires at least two aligned anchors")
    if not bool(torch.isfinite(anchors).all() and (anchors.diff() > 0).all()):
        raise ValueError("ellipse anchors must be finite and strictly increasing")
    arcs = [uniform_arc_length_params(codec, q, num_samples, lookup_points)
            for q in reference_controls.detach().cpu().numpy()]
    basis = ellipses.new_tensor(np.stack([arc["basis"] for arc in arcs]))
    progress = ellipses.new_tensor(np.stack([arc["sample_progress"] for arc in arcs]))
    anchors = anchors.to(ellipses)
    right = torch.searchsorted(anchors, progress).clamp(1, len(anchors) - 1)
    left = right - 1
    blend = ((progress - anchors[left]) / (anchors[right] - anchors[left])).clamp(0, 1)
    pair = torch.stack((left, right), dim=-1)
    batch = torch.arange(len(ellipses), device=ellipses.device)[:, None, None]
    weights = torch.stack((1 - blend, blend), dim=-1) * valid[batch, pair]
    total = weights.sum(dim=-1, keepdim=True)
    # An invalid station never causes a jump to a nonadjacent ellipse. A sample
    # with no active neighbor contributes zero and is reported as uncovered.
    fallback = weights.new_tensor([1, 0])
    weights = torch.where(total > 0, weights / total.clamp_min(torch.finfo(weights.dtype).tiny),
                          fallback)
    geometry = ellipses[batch, pair]
    identity = geometry.new_tensor([0, 0, 1, 1, 1, 0])
    geometry = torch.where(valid[batch, pair][..., None], geometry, identity)
    theta = 0.5 * torch.atan2(geometry[..., 5], geometry[..., 4])
    c, s = theta.cos(), theta.sin()
    rotation_t = torch.stack((c, s, -s, c), dim=-1).unflatten(-1, (2, 2))
    whitening = rotation_t / geometry[..., 2:4, None]
    return EllipseTube(basis, geometry[..., :2], whitening, weights.log(),
                       total.squeeze(-1) > 0, float(temperature))


def ellipse_tube_values(controls, tube, rho, *, with_grad=False):
    """Return loss, signed excess, and optionally the analytic control gradient."""
    basis = tube.basis.to(controls)
    whitening = tube.whitening.to(controls)
    points = basis @ controls
    offsets = points[:, :, None, :] - tube.centers.to(controls)
    local = (whitening @ offsets.unsqueeze(-1)).squeeze(-1)
    distance = (local.square().sum(dim=-1) + 1e-12).sqrt()
    logits = tube.log_weights.to(controls) - (distance - rho) / tube.temperature
    raw = -tube.temperature * torch.logsumexp(logits, dim=-1)
    excess = torch.where(tube.valid, raw.relu(), 0.0)
    loss = 0.5 * excess.square().mean(dim=1)
    if not with_grad:
        return loss, raw, None
    distance_grad = (whitening.transpose(-1, -2) @ local.unsqueeze(-1)).squeeze(-1)
    distance_grad = distance_grad / distance.unsqueeze(-1)
    point_grad = (logits.softmax(dim=-1).unsqueeze(-1) * distance_grad).sum(dim=-2)
    gradient = basis.transpose(-1, -2) @ (point_grad * excess.unsqueeze(-1))
    return loss, raw, gradient / basis.shape[1]


def contraction_at_sigma(sigma, sigma_geometry, sigma_final, rho_start=1.5,
                         rho_final=1.0, gamma=1.5):
    """Return clipped noise-scale progress and its contraction threshold."""
    span = sigma_geometry - sigma_final
    progress = float(np.clip((sigma_geometry - sigma) / span, 0, 1)) if span > 0 else 1.0
    return progress, rho_final + (rho_start - rho_final) * (1 - progress) ** gamma
