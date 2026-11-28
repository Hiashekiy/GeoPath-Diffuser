"""Branch B losses (spec §7).

    L_B = L_x0 + lambda_p L_phys + lambda_t L_turn + lambda_k L_curv

* ``L_x0``  : MSE between the predicted clean Portal latent and the GT one.
* ``L_phys``: the AFFINE-DECODED Portal points vs the GT Portal points, in
  scene units divided by ``s_scene`` -- no hard disk projection here, so the
  gradient of the physical error is not cut (spec §7.2).
* ``L_turn``: ``mean_i (1 - d_i^T d_{i+1})`` on the decoded polyline.
* ``L_curv``: discrete curvature against a reference point spacing.

Branch B adds NO obstacle / corridor loss: its safety comes from the Portal
decoding geometry, not from learning to avoid obstacles (spec §7.5).
"""
from __future__ import annotations

from typing import Dict, Optional

import torch

__all__ = ["DEFAULT_PORTAL_LOSS_WEIGHTS", "portal_x0_loss", "portal_physical_loss",
           "portal_turn_loss", "portal_curvature_loss", "portal_total_loss"]

DEFAULT_PORTAL_LOSS_WEIGHTS: Dict[str, float] = {
    "lambda_p": 1.0,
    "lambda_t": 0.05,
    "lambda_k": 0.01,
}


def portal_x0_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """``mean[(U0_hat - U0_gt)^2]`` per sample -> ``[B]``."""
    if pred.shape != target.shape:
        raise ValueError("portal latent shapes differ: %s vs %s"
                         % (tuple(pred.shape), tuple(target.shape)))
    return ((pred - target) ** 2).mean(dim=(1, 2))


def portal_physical_loss(pred_points: torch.Tensor, gt_points: torch.Tensor,
                         scene_scale: float = 32.0,
                         sample_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """``(1/N) sum_i ||p_hat_i - p_i^gt||^2 / s_scene^2`` per sample."""
    if pred_points.shape != gt_points.shape:
        raise ValueError("portal point shapes differ: %s vs %s"
                         % (tuple(pred_points.shape), tuple(gt_points.shape)))
    scale = max(float(scene_scale), 1e-9)
    per = ((pred_points - gt_points) ** 2).sum(dim=-1).mean(dim=1) / (scale ** 2)
    if sample_mask is not None:
        per = per * sample_mask.to(per.dtype)
    return per


def _segment_directions(path: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    vectors = path[:, 1:] - path[:, :-1]
    return vectors, vectors / vectors.norm(dim=-1, keepdim=True).clamp_min(eps)


def portal_turn_loss(path: torch.Tensor) -> torch.Tensor:
    """``mean_i (1 - d_i^T d_{i+1})`` per sample -> ``[B]``."""
    if path.shape[1] < 3:
        return path.reshape(path.shape[0], -1).sum(dim=1) * 0.0
    _vectors, directions = _segment_directions(path)
    dots = (directions[:, :-1] * directions[:, 1:]).sum(dim=-1)
    return (1.0 - dots).mean(dim=1)


def portal_curvature_loss(path: torch.Tensor, reference_spacing: Optional[torch.Tensor] = None,
                          eps: float = 1e-6) -> torch.Tensor:
    """``mean_i (kappa_i d_ref)^2`` per sample -> ``[B]``.

    ``kappa_i = |d_i x d_{i+1}| / l_i`` with ``l_i`` the mean length of the two
    adjacent segments.  The cross product form (instead of
    ``2 sin(theta/2)`` with ``theta = arccos(d_i . d_{i+1})``) is deliberately
    used: ``arccos`` has an infinite derivative at ``dot = 1``, which made the
    first training step produce non-finite gradients on perfectly straight GT
    Portal sequences.  ``|cross| = sin(theta)`` is smooth everywhere and differs
    from ``2 sin(theta/2)`` only at second order in ``theta``.

    ``reference_spacing`` is the GT mean adjacent-point spacing (detached), which
    makes the penalty scale free: curvature below ``1/d_ref`` is cheap.
    """
    if path.shape[1] < 3:
        return path.reshape(path.shape[0], -1).sum(dim=1) * 0.0
    vectors, directions = _segment_directions(path, eps=eps)
    first, second = directions[:, :-1], directions[:, 1:]
    cross = (first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]).abs()
    length = 0.5 * (vectors.norm(dim=-1)[:, :-1] + vectors.norm(dim=-1)[:, 1:])
    kappa = cross / length.clamp_min(eps)
    if reference_spacing is None:
        reference = vectors.norm(dim=-1).mean(dim=1, keepdim=True)
    else:
        reference = reference_spacing.detach().reshape(-1, 1)
    return ((kappa * reference) ** 2).mean(dim=1)


def portal_total_loss(loss_x0: torch.Tensor, loss_phys: torch.Tensor,
                      loss_turn: torch.Tensor, loss_curv: torch.Tensor,
                      weights: Optional[Dict[str, float]] = None) -> torch.Tensor:
    """Weighted sum over per-sample terms -> scalar (mean over the batch)."""
    w = dict(DEFAULT_PORTAL_LOSS_WEIGHTS)
    w.update({k: float(v) for k, v in (weights or {}).items() if k in w})
    total = (loss_x0 + w["lambda_p"] * loss_phys + w["lambda_t"] * loss_turn
             + w["lambda_k"] * loss_curv)
    return total.mean()
