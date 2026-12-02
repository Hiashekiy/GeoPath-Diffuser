"""Frozen path-progress correspondence and the three ellipse guidance energies.

The geometry itself never changes here: :func:`build_ellipse_tube` maps the frozen
B-spline arc-length fractions of ONE reference control polygon onto the ordered
ellipse chain, and every energy below is evaluated on those frozen stations.
Three energies are available and the config picks one (``clean_guidance
.ellipse_tube.energy``):

``softmin``
    The legacy weighted Soft-Min.  It treats the two adjacent ellipses as a
    ``logsumexp`` blend of the two normalized radial distances, so a point that is
    INSIDE one ellipse but far from its neighbour still gets a positive excess, and
    a point equidistant between two ellipses on opposite sides gets two opposing
    gradients that cancel.

``union_gauge``
    ``min(q_i, q_{i+1}) - rho`` with ``q = ||diag(1/a,1/b) R^T (x - c)||``.  The
    semantically correct "inside either expanded ellipse" test, still dimensionless.

``exact_euclidean_union``
    ``min(d_i, d_{i+1})`` where ``d_i`` is the exact Euclidean distance from the
    query point to the FILLED expanded ellipse ``{||D^-1 R^T(x-c)|| <= rho}``,
    solved by a vectorised bracket + bisection on the Lagrange multiplier.

Both union energies select the nearest branch with ``argmin`` + ``gather`` and an
explicit ``argmin(a, b) -> a`` tie-break, so equal distances can never average two
opposing gradients into noise.  An invalid station is dropped from the union; a
pair with no valid station is reported as ``uncovered`` and contributes no energy
(it is counted in the coverage statistic instead of being called safe).
"""
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from ..safety.bspline_sample_constraints import uniform_arc_length_params

#: ``clean_guidance.ellipse_tube.energy`` -> the energy it selects
ENERGY_METHODS: Tuple[str, ...] = ("softmin", "union_gauge", "exact_euclidean_union")

_TINY = 1e-12


@dataclass(frozen=True)
class EllipseTube:
    basis: torch.Tensor           # [B,M,C]
    centers: torch.Tensor         # [B,M,2,2], two centers per sample
    whitening: torch.Tensor       # [B,M,2,2], diag(1/a,1/b) @ R.T
    log_weights: torch.Tensor     # [B,M,2]
    valid: torch.Tensor           # [B,M], at least one valid station in the pair
    temperature: float
    axes: Optional[torch.Tensor] = None        # [B,M,2,2] (a, b) of every branch
    rotation_t: Optional[torch.Tensor] = None  # [B,M,2,2], R.T (local frame)
    arc: Optional[Tuple[Dict, ...]] = None     # per-sample arc-length diagnostics
    branch_valid: Optional[torch.Tensor] = None  # [B,M,2] station validity per branch


@dataclass(frozen=True)
class EllipseEnergy:
    """Every quantity one energy evaluation produces (all tensors on ``controls``)."""

    loss: torch.Tensor                 # [B]
    raw: torch.Tensor                  # [B,M] signed excess, > 0 means violation
    grad: Optional[torch.Tensor]       # [B,C,2]
    selected: torch.Tensor             # [B,M] chosen branch (0/1), -1 when uncovered
    valid_pair: torch.Tensor           # [B,M,2]
    uncovered: torch.Tensor            # [B,M]
    coverage_fraction: torch.Tensor    # [B]
    nearest_branch_ties: torch.Tensor  # [B] exact ties between both valid stations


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
    branch_valid = valid[batch, pair]
    identity = geometry.new_tensor([0, 0, 1, 1, 1, 0])
    geometry = torch.where(branch_valid[..., None], geometry, identity)
    theta = 0.5 * torch.atan2(geometry[..., 5], geometry[..., 4])
    c, s = theta.cos(), theta.sin()
    rotation_t = torch.stack((c, s, -s, c), dim=-1).unflatten(-1, (2, 2))
    axes = geometry[..., 2:4]
    whitening = rotation_t / axes[..., None]
    arc = tuple({"fallback": bool(a["fallback"]),
                 "fallback_reason": a["fallback_reason"],
                 "raw_max_u_gap": float(a["raw_max_u_gap"]),
                 "length": float(a["length"]),
                 "num_samples": int(a["num_samples"])} for a in arcs)
    return EllipseTube(basis, geometry[..., :2], whitening, weights.log(),
                       total.squeeze(-1) > 0, float(temperature),
                       axes=axes, rotation_t=rotation_t, arc=arc,
                       branch_valid=branch_valid)


# --------------------------------------------------------------------- geometry
def pair_valid_mask(tube: EllipseTube) -> torch.Tensor:
    """``[B,M,2]`` which of the two adjacent stations is usable at every sample.

    This is the STATION validity of the pair, never the barycentric weight: at
    ``progress`` 0 or 1 one of the two weights is exactly zero, and a zero weight
    must not be mistaken for an unusable ellipse.
    """
    if tube.branch_valid is not None:
        return tube.branch_valid.to(torch.bool)
    return torch.isfinite(tube.log_weights) & tube.valid[..., None]


def tube_coverage(tube: EllipseTube) -> torch.Tensor:
    """``[B]`` fraction of arc-length samples whose adjacent pair has a valid ellipse."""
    return pair_valid_mask(tube).any(dim=-1).to(torch.float64).mean(dim=-1).to(torch.float32)


def _gauge_distance(points: torch.Tensor, tube: EllipseTube) -> torch.Tensor:
    """``[B,M,2]`` dimensionless radial distance ``||diag(1/a,1/b) R^T (x-c)||``."""
    offsets = points[:, :, None, :] - tube.centers.to(points)
    local = (tube.whitening.to(points) @ offsets.unsqueeze(-1)).squeeze(-1)
    return (local.square().sum(dim=-1) + _TINY).sqrt()


def _gauge_gradient(points: torch.Tensor, tube: EllipseTube,
                    distance: torch.Tensor) -> torch.Tensor:
    """``[B,M,2,2]`` ``d q_i / d x`` for every branch (regularised at the center)."""
    offsets = points[:, :, None, :] - tube.centers.to(points)
    whitening = tube.whitening.to(points)
    local = (whitening @ offsets.unsqueeze(-1)).squeeze(-1)
    grad = (whitening.transpose(-1, -2) @ local.unsqueeze(-1)).squeeze(-1)
    return grad / distance.unsqueeze(-1)


def _select_branch(distance: torch.Tensor, valid: torch.Tensor
                   ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(selected, selected_distance, ties)`` of a two-station union.

    The tie-break is explicit (``d_left <= d_right`` -> left) so an exact tie can
    never average the two opposing gradients.  Unusable branches become ``+inf``.
    """
    usable = valid & torch.isfinite(distance)
    d = torch.where(usable, distance, torch.full_like(distance, float("inf")))
    d_left, d_right = d[..., 0], d[..., 1]
    take_left = d_left <= d_right
    selected = torch.where(take_left, 0, 1)
    selected_distance = torch.where(take_left, d_left, d_right)
    ties = (usable[..., 0] & usable[..., 1] & (d_left == d_right)).sum(dim=-1)
    return selected, selected_distance, ties


def _gather_branch(tensor: torch.Tensor, selected: torch.Tensor) -> torch.Tensor:
    """``[B,M,2,...]`` -> ``[B,M,...]`` taking ``selected`` (``-1`` -> zeros)."""
    trailing = tensor.dim() - 3
    index = selected.clamp_min(0).reshape(selected.shape + (1,) * trailing)
    index = index.unsqueeze(2).expand(selected.shape + (1,) + tensor.shape[3:])
    taken = torch.gather(tensor, 2, index).squeeze(2)
    covered = (selected >= 0).reshape(selected.shape + (1,) * trailing)
    return torch.where(covered, taken, torch.zeros_like(taken))


def ellipse_nearest_point_distance(z: torch.Tensor, axes: torch.Tensor, rho: float,
                                   iterations: int = 64
                                   ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Euclidean distance from points to a FILLED ellipse, and the closest point.

    ``z`` is the query point in the ellipse's own unrotated frame ``[..., 2]``,
    ``axes`` the unscaled semi-axes ``[..., 2]``; the filled set is
    ``(z_x/(rho a))^2 + (z_y/(rho b))^2 <= 1``.  Returns ``(distance, y, outside)``
    with ``y`` the nearest boundary point (garbage where ``outside`` is False) and
    ``distance`` exactly zero inside the set.

    The unique non-negative Lagrange multiplier solves

        (A z_x / (A^2 + l))^2 + (B z_y / (B^2 + l))^2 = 1,   A = rho a, B = rho b

    and is bracketed by ``[0, sqrt((A z_x)^2 + (B z_y)^2)]``: the left end is
    positive exactly when the point is outside, and the right end is negative
    because ``A^2 + l >= l``.  Bisection is therefore unconditionally safe (no
    Newton divergence for extreme axis ratios).
    """
    if z.shape[-1] != 2:
        raise ValueError("nearest-point solve expects [..., 2] points")
    A = (float(rho) * axes[..., 0].abs()).clamp_min(_TINY)
    B = (float(rho) * axes[..., 1].abs()).clamp_min(_TINY)
    zx, zy = z[..., 0], z[..., 1]
    outside = (zx / A).square() + (zy / B).square() > 1.0
    u, v = (A * zx).abs(), (B * zy).abs()
    lo = torch.zeros_like(u)
    hi = (u.square() + v.square()).sqrt().clamp_min(_TINY)
    for _ in range(max(int(iterations), 1)):
        mid = 0.5 * (lo + hi)
        value = (u / (A.square() + mid)).square() + (v / (B.square() + mid)).square()
        lo = torch.where(value > 1.0, mid, lo)
        hi = torch.where(value > 1.0, hi, mid)
    lam = 0.5 * (lo + hi)
    den_a, den_b = A.square() + lam, B.square() + lam
    y = torch.stack((A.square() * zx / den_a, B.square() * zy / den_b), dim=-1)
    distance = (z - y).norm(dim=-1)
    distance = torch.where(outside, distance, torch.zeros_like(distance))
    return distance, y, outside


def _euclidean_distance(points: torch.Tensor, tube: EllipseTube, rho: float
                        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``[B,M,2]`` exact Euclidean union-branch distances + their point gradients."""
    centers = tube.centers.to(points)
    rotation_t = tube.rotation_t.to(points)
    axes = tube.axes.to(points)
    offsets = points[:, :, None, :] - centers
    local = torch.einsum("...ij,...j->...i", rotation_t, offsets)
    distance, nearest, outside = ellipse_nearest_point_distance(local, axes, rho)
    # nearest boundary point back to the world frame: R = rotation_t.T
    nearest_world = centers + torch.einsum("...ji,...j->...i", rotation_t, nearest)
    diff = points[:, :, None, :] - nearest_world
    norm = diff.norm(dim=-1).clamp_min(_TINY)
    grad = torch.where(outside[..., None], diff / norm[..., None],
                       torch.zeros_like(diff))
    return distance, grad, outside


# ----------------------------------------------------------------------- energies
def _softmin_raw(points: torch.Tensor, tube: EllipseTube, rho: float
                 ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Legacy weighted Soft-Min ``raw`` and its per-branch gradient (unchanged)."""
    distance = _gauge_distance(points, tube)
    logits = (tube.log_weights.to(points) - (distance - rho) / tube.temperature)
    raw = -tube.temperature * torch.logsumexp(logits, dim=-1)
    grad = _gauge_gradient(points, tube, distance)
    blended = (logits.softmax(dim=-1).unsqueeze(-1) * grad).sum(dim=-2)
    return raw, blended


def ellipse_tube_energy(controls: torch.Tensor, tube: EllipseTube, rho: float,
                        *, method: str = "softmin", with_grad: bool = True
                        ) -> EllipseEnergy:
    """Evaluate one of the :data:`ENERGY_METHODS` on the frozen tube."""
    if method not in ENERGY_METHODS:
        raise ValueError("unknown ellipse energy %r (expected one of %s)"
                         % (method, ", ".join(ENERGY_METHODS)))
    basis = tube.basis.to(controls)
    points = basis @ controls                                   # [B,M,2]
    valid = pair_valid_mask(tube).to(points.device)
    uncovered = ~valid.any(dim=-1)
    M = int(basis.shape[1])

    if method == "softmin":
        raw, point_grad = _softmin_raw(points, tube, rho)
        # the nearest branch is a DIAGNOSTIC only here: the legacy gradient is the
        # weighted blend, which is exactly what this method exists to compare against
        selected, _, ties = _select_branch(_gauge_distance(points, tube), valid)
        selected = torch.where(uncovered, torch.full_like(selected, -1), selected)
    elif method == "union_gauge":
        distance_branch = _gauge_distance(points, tube)
        selected, distance, ties = _select_branch(distance_branch, valid)
        selected = torch.where(uncovered, torch.full_like(selected, -1), selected)
        grad_branch = _gauge_gradient(points, tube, distance_branch)
        raw = torch.where(uncovered, torch.zeros_like(distance), distance - float(rho))
        point_grad = _gather_branch(grad_branch, selected)
    else:  # exact_euclidean_union
        distance_branch, grad_branch, _ = _euclidean_distance(points, tube, rho)
        selected, distance, ties = _select_branch(distance_branch, valid)
        selected = torch.where(uncovered, torch.full_like(selected, -1), selected)
        raw = torch.where(uncovered, torch.zeros_like(distance), distance)
        point_grad = _gather_branch(grad_branch, selected)

    excess = torch.where(uncovered, torch.zeros_like(raw), raw.relu())
    loss = 0.5 * excess.square().mean(dim=1)
    coverage = valid.any(dim=-1).to(torch.float64).mean(dim=-1).to(controls.dtype)
    if not with_grad:
        return EllipseEnergy(loss, raw, None, selected, valid, uncovered, coverage, ties)
    gradient = basis.transpose(-1, -2) @ (point_grad * excess[..., None]) / float(M)
    return EllipseEnergy(loss, raw, gradient, selected, valid, uncovered, coverage, ties)


def ellipse_tube_values(controls, tube, rho, *, with_grad=False, method="softmin"):
    """``(loss, raw, grad)`` of the selected energy (legacy 3-tuple interface)."""
    energy = ellipse_tube_energy(controls, tube, rho, method=method,
                                 with_grad=with_grad)
    return energy.loss, energy.raw, energy.grad


def contraction_at_sigma(sigma, sigma_geometry, sigma_final, rho_start=1.5,
                         rho_final=1.0, gamma=1.5):
    """Return clipped noise-scale progress and its contraction threshold."""
    span = sigma_geometry - sigma_final
    progress = float(np.clip((sigma_geometry - sigma) / span, 0, 1)) if span > 0 else 1.0
    return progress, rho_final + (rho_start - rho_final) * (1 - progress) ** gamma
