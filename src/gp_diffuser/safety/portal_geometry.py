"""Portal safety geometry: ordered convex cells -> intersections -> MVIE ellipses.

This module is the geometric middle of the two-stage pipeline (spec §4 / §8):

    ordered convex regions {C_i}_{i=0}^{K-1}       (built elsewhere, e.g. from
                                                    ``build_safety_corridor``)
      -> adjacent intersections O_i = C_i n C_{i+1}
      -> maximum-volume inscribed ellipse  E_i = {c_i + B_i u : ||u||_2 <= 1}
      -> Portal condition E = {(c_i, B_i)}_i         (N = K - 1 portals)

Everything here is ``numpy`` + ``cvxpy``: it is offline geometry, never part of
an autograd graph, exactly like the corridor builder it consumes.

Notes that matter for correctness:

* **No new geometry algorithm is introduced.**  Vertices come from
  :func:`gp_diffuser.safety.convex_region.halfspaces_to_vertices` (the same
  pairwise-enumeration routine the corridor builder uses) and areas from
  :func:`gp_diffuser.safety.safety_corridor.polygon_area`.
* **The MVIE is a real convex program** (max ``log det B`` under the half-space
  support constraints), solved with CVXPY + CLARABEL.  There is no random
  sampling / heuristic rescaling fallback: if the solver does not return a
  certified ellipse the Portal is invalid and the whole sample is dropped.
* **Portal count is dynamic** (``N = K - 1``).  Nothing here hard-codes 63/64/
  127/128.
* **No gap bridging / no silent re-linking.**  A degenerate cell, an empty
  intersection or a failed MVIE makes the *sample* invalid; skipping one Portal
  and reconnecting across the gap is explicitly forbidden (spec §4.2, §15).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .convex_region import halfspaces_to_vertices
from .safety_corridor import polygon_area

__all__ = [
    "DEFAULT_PORTAL_GEOMETRY",
    "PortalEllipse",
    "PortalSet",
    "region_intersection",
    "solve_mvie",
    "ellipse_feature",
    "build_portal_set",
    "regions_from_corridor",
    "affine_decode",
    "project_to_unit_disk",
    "ellipse_containment",
    "ellipse_inside_halfspaces",
    "segment_ellipse_interval",
    "extract_gt_portal_labels",
    "path_safety_certificate",
    "points_inside_region",
]

#: Times a portal margin / tolerance is applied everywhere.  All lengths are in
#: the normalised scene frame (``SceneTransform`` metres/2), never in metres.
DEFAULT_PORTAL_GEOMETRY: Dict[str, float] = {
    "mvie_margin_scene": 1.0e-3,       # delta in the support constraints
    "mvie_tol_scene": 1.0e-4,          # accepted max support residual
    "mvie_eps_eig": 1.0e-6,            # B >= eps I
    "min_intersection_area": 1.0e-8,
    "start_inside_tol_scene": 2.0e-3,
    "gt_label_tol": 1.0e-6,            # ||u_gt|| <= 1 + tau
    "certificate_tol_scene": 1.0e-6,
    "unit_disk_epsilon": 1.0e-3,       # (1 - eps) radial projection
}


# --------------------------------------------------------------------------- #
# containers
# --------------------------------------------------------------------------- #
@dataclass
class PortalEllipse:
    """One Portal: ``E = {c + B u : ||u||_2 <= 1}`` with ``B`` symmetric PSD."""

    center: np.ndarray                 # [2]
    matrix: np.ndarray                 # [2,2]
    index: int = 0
    residual: float = 0.0              # max half-space support residual
    area: float = 0.0                  # disk area * det(B)


@dataclass
class PortalSet:
    """All Portals of one sample, ordered along the guide trajectory."""

    centers: np.ndarray                # [N,2]
    matrices: np.ndarray               # [N,2,2]
    features: np.ndarray               # [N,6]
    progress: np.ndarray               # [N] anchor of the intersection
    residuals: np.ndarray              # [N]
    intersection_area: np.ndarray      # [N]
    regions: List[Dict] = field(default_factory=list)   # A/b/anchor/polygon
    valid: bool = True
    failure_reason: Optional[str] = None
    status: Dict = field(default_factory=dict)

    @property
    def num_portals(self) -> int:
        return int(self.centers.shape[0])

    def subset_features(self) -> np.ndarray:
        return np.asarray(self.features, dtype=np.float32)


# --------------------------------------------------------------------------- #
# region intersection
# --------------------------------------------------------------------------- #
def region_intersection(A_a: np.ndarray, b_a: np.ndarray, A_b: np.ndarray,
                        b_b: np.ndarray,
                        min_area: float = 1.0e-8) -> Dict:
    """``O = C_a n C_b`` in half-space form plus vertices/area/validity.

    The intersection of two convex polygons given by half-spaces is simply the
    polytope of ALL their faces, so no clipping is needed (the corridor builder
    uses the same identity for its own overlap test).
    """
    A_a = np.asarray(A_a, dtype=np.float64).reshape(-1, 2)
    A_b = np.asarray(A_b, dtype=np.float64).reshape(-1, 2)
    b_a = np.asarray(b_a, dtype=np.float64).reshape(-1)
    b_b = np.asarray(b_b, dtype=np.float64).reshape(-1)
    if len(b_a) != len(A_a) or len(b_b) != len(A_b):
        return {"valid": False, "reason": "shape_mismatch", "vertices": None,
                "area": 0.0, "A": None, "b": None}
    finite = np.isfinite(A_a).all(axis=1) & np.isfinite(b_a)
    A_a, b_a = A_a[finite], b_a[finite]
    finite = np.isfinite(A_b).all(axis=1) & np.isfinite(b_b)
    A_b, b_b = A_b[finite], b_b[finite]
    if len(A_a) < 3 or len(A_b) < 3:
        return {"valid": False, "reason": "not_enough_faces", "vertices": None,
                "area": 0.0, "A": None, "b": None}
    A = np.concatenate([A_a, A_b], axis=0)
    b = np.concatenate([b_a, b_b], axis=0)
    vertices = halfspaces_to_vertices(A, b)
    area = polygon_area(vertices)
    if vertices is None or len(vertices) < 3:
        reason = "degenerate_intersection"
    elif area <= float(min_area):
        reason = "empty_intersection"
    else:
        reason = None
    return {"valid": reason is None, "reason": reason, "vertices": vertices,
            "area": float(area), "A": A, "b": b}


# --------------------------------------------------------------------------- #
# maximum volume inscribed ellipse
# --------------------------------------------------------------------------- #
def _cvxpy_modules():
    try:                                        # pragma: no cover - env dependent
        import cvxpy as cp
    except Exception:                           # pragma: no cover
        return None
    return cp


def solve_mvie(A: np.ndarray, b: np.ndarray, margin: float = 1.0e-3,
               eps_eig: float = 1.0e-6, tol: float = 1.0e-4,
               solver: str = "CLARABEL", max_iter: int = 2000) -> Dict:
    """Maximum-volume ellipse inscribed in ``{x : A x <= b}`` (spec §4.3).

        max_{B, c}  log det B
        s.t.        ||B a_j||_2 + a_j^T c <= b_j - delta   for every face j
                    B >= eps I,  B = B^T

    Returns ``{ok, center, matrix, residual, status, solver}``.  ``residual`` is
    the max half-space support violation of the returned ellipse, recomputed in
    numpy from the returned ``(center, matrix)``; only a solution with
    ``residual <= tol`` and ``B`` strictly positive definite is accepted.
    """
    A = np.asarray(A, dtype=np.float64).reshape(-1, 2)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    keep = np.isfinite(A).all(axis=1) & np.isfinite(b)
    A, b = A[keep], b[keep]
    if len(b) < 3:
        return {"ok": False, "status": "not_enough_faces", "center": None,
                "matrix": None, "residual": float("inf"), "solver": None}
    # unit-normalise the faces: the residual is then a Euclidean distance
    norms = np.linalg.norm(A, axis=1)
    keep = norms > 1e-12
    A, b, norms = A[keep], b[keep], norms[keep]
    if len(b) < 3:
        return {"ok": False, "status": "degenerate_faces", "center": None,
                "matrix": None, "residual": float("inf"), "solver": None}
    A = A / norms[:, None]
    b = b / norms

    cp = _cvxpy_modules()
    if cp is None:                              # pragma: no cover
        return {"ok": False, "status": "cvxpy_missing", "center": None,
                "matrix": None, "residual": float("inf"), "solver": None}

    B = cp.Variable((2, 2), symmetric=True)
    c = cp.Variable(2)
    constraints = [B >> float(eps_eig) * np.eye(2)]
    for a_j, b_j in zip(A, b):
        constraints.append(cp.norm(B @ a_j, 2) + a_j @ c <= float(b_j)
                           - float(margin))
    # an explicit bound keeps the log-det objective away from an unbounded
    # interior in the (impossible here) case of a very wide cell
    problem = cp.Problem(cp.Maximize(cp.log_det(B)), constraints)
    names = [str(solver).upper()] if solver else []
    ok, status = False, None
    for name in names + ["CLARABEL", "ECOS", "SCS"]:
        try:
            kwargs = {"verbose": False}
            if name == "SCS":
                kwargs.update({"max_iters": int(max_iter), "eps": 1e-6})
                problem.solve(solver=cp.SCS, **kwargs)
            else:
                problem.solve(solver=getattr(cp, name), **kwargs)
            status = "%s:%s" % (name, problem.status)
            ok = problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)
            if ok and B.value is not None:
                break
        except Exception as error:              # pragma: no cover
            status = "%s:%s" % (name, error)
            ok = False
        if ok:
            break
    if not ok or B.value is None or c.value is None:
        return {"ok": False, "status": status or "solve_failed", "center": None,
                "matrix": None, "residual": float("inf"), "solver": solver}

    matrix = 0.5 * (np.asarray(B.value, dtype=np.float64)
                    + np.asarray(B.value, dtype=np.float64).T)
    center = np.asarray(c.value, dtype=np.float64).reshape(2)
    eig = np.linalg.eigvalsh(matrix)
    residual = float(np.max(np.linalg.norm(A @ matrix.T, axis=1)
                            + A @ center - b))
    if eig[0] <= 0:
        return {"ok": False, "status": "not_positive_definite", "center": center,
                "matrix": matrix, "residual": residual, "solver": solver}
    return {"ok": residual <= float(tol), "status": status, "center": center,
            "matrix": matrix, "residual": residual, "solver": solver}


# --------------------------------------------------------------------------- #
# Portal condition encoding
# --------------------------------------------------------------------------- #
def ellipse_feature(center: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """``[c_x, c_y, a, b, cos2theta, sin2theta]`` (spec §4.5).

    ``a``/``b`` are the semi-axis lengths (eigenvalues of ``B``) and ``theta``
    the angle of the major axis.  The double-angle form keeps the encoding
    continuous across the ``theta +- pi`` ambiguity.
    """
    matrix = np.asarray(matrix, dtype=np.float64).reshape(2, 2)
    center = np.asarray(center, dtype=np.float64).reshape(2)
    values, vectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
    order = np.argsort(values)[::-1]
    values = np.clip(values[order], 1e-12, None)
    major = vectors[:, order[0]]
    theta = float(np.arctan2(major[1], major[0]))
    return np.array([center[0], center[1], np.sqrt(values[0]), np.sqrt(values[1]),
                     np.cos(2.0 * theta), np.sin(2.0 * theta)], dtype=np.float64)


def regions_from_corridor(corridor) -> Tuple[List[Dict], Optional[str]]:
    """Turn a :class:`SafetyCorridor` into the ordered region list.

    Refuses corridors that dropped degenerate cells or inserted bridge cells:
    both are "reconnecting across a gap" from the Portal point of view (spec
    §4.1 / §15), so the sample has to be marked invalid instead.
    """
    cells = list(getattr(corridor, "cells", []) or [])
    if not cells:
        return [], "empty_corridor:%s" % (getattr(corridor, "failure_reason", "")
                                         or "unknown")
    if getattr(corridor, "skipped_cells", None):
        return [], "degenerate_cells_dropped"
    if int(getattr(corridor, "bridge_cell_count", 0) or 0) > 0:
        return [], "bridge_cells_present"
    if not bool(getattr(corridor, "valid", False)):
        return [], "corridor_invalid:%s" % (getattr(corridor, "failure_reason", "")
                                            or "unknown")
    regions = []
    for index, cell in enumerate(cells):
        if not bool(getattr(cell, "valid", True)):
            return [], "invalid_region:%d" % index
        A = np.asarray(cell.A, dtype=np.float64).reshape(-1, 2)
        b = np.asarray(cell.b, dtype=np.float64).reshape(-1)
        if len(b) < 3:
            return [], "not_enough_faces:%d" % index
        regions.append({"A": A, "b": b, "anchor": float(cell.anchor_s),
                        "polygon": cell.polygon, "source": cell.source,
                        "index": index})
    return regions, None


def build_portal_set(regions: Sequence[Dict], config: Optional[Dict] = None
                     ) -> PortalSet:
    """Ordered regions -> Portal set (one MVIE per adjacent intersection)."""
    cfg = dict(DEFAULT_PORTAL_GEOMETRY)
    cfg.update({k: v for k, v in (config or {}).items() if k in cfg})
    regions = list(regions)
    K = len(regions)
    empty = PortalSet(centers=np.zeros((0, 2)), matrices=np.zeros((0, 2, 2)),
                      features=np.zeros((0, 6)), progress=np.zeros(0),
                      residuals=np.zeros(0), intersection_area=np.zeros(0),
                      regions=regions, valid=False)
    if K < 2:
        empty.failure_reason = "not_enough_regions:%d" % K
        empty.status = {"num_regions": K, "num_portals": 0}
        return empty
    N = K - 1
    centers = np.zeros((N, 2), dtype=np.float64)
    matrices = np.zeros((N, 2, 2), dtype=np.float64)
    features = np.zeros((N, 6), dtype=np.float64)
    progress = np.zeros(N, dtype=np.float64)
    residuals = np.full(N, np.inf, dtype=np.float64)
    areas = np.zeros(N, dtype=np.float64)
    status: Dict = {"num_regions": K, "num_portals": int(N),
                    "solver": cfg.get("mvie_solver", "CLARABEL"),
                    "mvie_marginal": [], "failures": []}

    for i in range(N):
        left, right = regions[i], regions[i + 1]
        inter = region_intersection(left["A"], left["b"], right["A"], right["b"],
                                    min_area=float(cfg["min_intersection_area"]))
        status["mvie_marginal"].append(float(inter["area"]))
        if not inter["valid"]:
            empty.failure_reason = "portal_%d:%s" % (i, inter["reason"])
            status["failure_index"] = int(i)
            status["failure_area"] = float(inter["area"])
            status["failure_vertices"] = (0 if inter["vertices"] is None
                                          else int(len(inter["vertices"])))
            empty.status = status
            return empty
        solve = solve_mvie(inter["A"], inter["b"],
                           margin=float(cfg["mvie_margin_scene"]),
                           eps_eig=float(cfg["mvie_eps_eig"]),
                           tol=float(cfg["mvie_tol_scene"]),
                           solver=str(cfg.get("mvie_solver", "CLARABEL")))
        residuals[i] = float(solve["residual"])
        if not solve["ok"]:
            empty.failure_reason = "mvie_%d:%s" % (i, solve["status"])
            status["failure_index"] = int(i)
            status["mvie_status"] = solve["status"]
            empty.status = status
            return empty
        centers[i] = solve["center"]
        matrices[i] = solve["matrix"]
        features[i] = ellipse_feature(solve["center"], solve["matrix"])
        progress[i] = 0.5 * (float(left["anchor"]) + float(right["anchor"]))
        areas[i] = float(inter["area"])
        status["failures"].append(None)

    return PortalSet(centers=centers, matrices=matrices, features=features,
                     progress=progress, residuals=residuals,
                     intersection_area=areas, regions=regions, valid=True,
                     status=status)


# --------------------------------------------------------------------------- #
# decoding / projection
# --------------------------------------------------------------------------- #
def affine_decode(centers: np.ndarray, matrices: np.ndarray,
                  latents: np.ndarray) -> np.ndarray:
    """``p_i = c_i + B_i u_i`` for ``latents [.., N, 2]`` -> ``p [.., N, 2]``."""
    centers = np.asarray(centers, dtype=np.float64)
    matrices = np.asarray(matrices, dtype=np.float64)
    latents = np.asarray(latents, dtype=np.float64)
    return centers + np.einsum("nij,...nj->...ni", matrices, latents)


def project_to_unit_disk(latents: np.ndarray, epsilon: Optional[float] = None
                         ) -> np.ndarray:
    """Radial projection ``u -> u * min(1, (1-eps) / (||u|| + eps_num))``.

    Keeps every Portal strictly inside the unit disk so the decoded point is
    inside the ellipse even after float rounding (spec §5.5).
    """
    eps = (DEFAULT_PORTAL_GEOMETRY["unit_disk_epsilon"]
           if epsilon is None else float(epsilon))
    u = np.asarray(latents, dtype=np.float64)
    norm = np.linalg.norm(u, axis=-1, keepdims=True)
    scale = np.minimum(1.0, (1.0 - eps) / np.maximum(norm, 1e-12))
    return u * scale


# --------------------------------------------------------------------------- #
# certificates
# --------------------------------------------------------------------------- #
def points_inside_region(points: np.ndarray, A: np.ndarray, b: np.ndarray
                         ) -> np.ndarray:
    """``A p <= b`` residual per point (``<= 0`` means inside)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    A = np.asarray(A, dtype=np.float64).reshape(-1, 2)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    return (points @ A.T - b[None, :]).max(axis=1)


def ellipse_containment(center: np.ndarray, matrix: np.ndarray,
                        points: np.ndarray, tol: float = 0.0) -> np.ndarray:
    """``||B^{-1}(p - c)||_2 <= 1 + tol`` per point."""
    center = np.asarray(center, dtype=np.float64).reshape(2)
    matrix = np.asarray(matrix, dtype=np.float64).reshape(2, 2)
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    inv = np.linalg.inv(matrix)
    u = (points - center[None, :]) @ inv.T
    return np.linalg.norm(u, axis=1) <= 1.0 + float(tol)


def ellipse_inside_halfspaces(center: np.ndarray, matrix: np.ndarray,
                              A: np.ndarray, b: np.ndarray) -> float:
    """Max support violation ``max_j ||B a_j|| + a_j^T c - b_j`` (``<=0`` ok)."""
    A = np.asarray(A, dtype=np.float64).reshape(-1, 2)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    norms = np.linalg.norm(A, axis=1)
    unit = A / np.maximum(norms, 1e-12)[:, None]
    b_unit = b / np.maximum(norms, 1e-12)
    matrix = np.asarray(matrix, dtype=np.float64).reshape(2, 2)
    center = np.asarray(center, dtype=np.float64).reshape(2)
    return float(np.max(np.linalg.norm(unit @ matrix.T, axis=1)
                        + unit @ center - b_unit))


# --------------------------------------------------------------------------- #
# GT Portal labels
# --------------------------------------------------------------------------- #
def segment_ellipse_interval(p0: np.ndarray, p1: np.ndarray,
                             center: np.ndarray, matrix: np.ndarray,
                             tol: float = 0.0) -> Optional[Tuple[float, float]]:
    """Parameters ``t in [0,1]`` where ``p0 + t (p1 - p0)`` is inside the ellipse.

    Solved analytically as a quadratic in ``t`` after mapping the segment into
    the unit disk (``u(t) = B^{-1}(p(t) - c)``), never by sampling.
    """
    center = np.asarray(center, dtype=np.float64).reshape(2)
    matrix = np.asarray(matrix, dtype=np.float64).reshape(2, 2)
    inv = np.linalg.inv(matrix)
    q0 = inv @ (np.asarray(p0, dtype=np.float64).reshape(2) - center)
    q1 = inv @ (np.asarray(p1, dtype=np.float64).reshape(2) - center)
    delta = q1 - q0
    radius = 1.0 + float(tol)
    a = float(delta @ delta)
    b = float(2.0 * (q0 @ delta))
    c = float(q0 @ q0) - radius * radius
    if a <= 1e-18:                              # degenerate segment
        return (0.0, 1.0) if c <= 0.0 else None
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return None
    root = float(np.sqrt(disc))
    t0 = (-b - root) / (2.0 * a)
    t1 = (-b + root) / (2.0 * a)
    lo, hi = max(0.0, min(t0, t1)), min(1.0, max(t0, t1))
    if hi <= lo:
        return None
    return (lo, hi)


def _cumulative_progress(path: np.ndarray) -> np.ndarray:
    path = np.asarray(path, dtype=np.float64).reshape(-1, 2)
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(steps)])
    total = float(cumulative[-1])
    return cumulative / total if total > 1e-12 else np.linspace(0.0, 1.0, len(path))


def extract_gt_portal_labels(gt_path: np.ndarray, portals: PortalSet,
                             tol: float = 1.0e-6) -> Dict:
    """Physical/latent GT Portal points from the GT polyline (spec §6.2).

    Portals are matched MONOTONICALLY from the GT start to its goal: the search
    cursor never moves backwards, so ``s_1 < s_2 < ... < s_N`` holds by
    construction.  A Portal that the GT never enters is reported as
    ``gt_portal_miss`` -- it is NOT projected onto the ellipse boundary and the
    remaining labels are NOT connected across the gap (spec §6.3).
    """
    gt_path = np.asarray(gt_path, dtype=np.float64).reshape(-1, 2)
    progress = _cumulative_progress(gt_path)
    N = portals.num_portals
    xy = np.zeros((N, 2), dtype=np.float64)
    latents = np.zeros((N, 2), dtype=np.float64)
    s_values = np.zeros(N, dtype=np.float64)
    miss = np.zeros(N, dtype=bool)
    cursor = 0
    cursor_t = 0.0
    for i in range(N):
        center, matrix = portals.centers[i], portals.matrices[i]
        found = None
        for j in range(cursor, len(gt_path) - 1):
            interval = segment_ellipse_interval(gt_path[j], gt_path[j + 1],
                                                center, matrix, tol=tol)
            if interval is None:
                continue
            # monotone cursor: inside the segment the search cannot go BACK
            lower = cursor_t if j == cursor else 0.0
            lo, hi = max(float(interval[0]), float(lower)), float(interval[1])
            if hi <= lo:
                continue
            found = (j, 0.5 * (lo + hi))
            break
        if found is None:
            miss[i:] = True
            # anything after the first miss is not labelled either: the label
            # sequence must stay contiguous in path order
            return {"valid": False, "reason": "gt_portal_miss",
                    "miss_index": int(i), "xy": xy, "latents": latents,
                    "progress": s_values, "miss": miss,
                    "coverage": float(np.mean(~miss)),
                    "nearest_distance_scene": _nearest_ellipse_distance(
                        gt_path, center, matrix)}
        j, t_mid = found
        p_gt = gt_path[j] + t_mid * (gt_path[j + 1] - gt_path[j])
        s_gt = float(progress[j] + t_mid * (progress[j + 1] - progress[j]))
        u_gt = np.linalg.inv(matrix) @ (p_gt - center)
        if float(np.linalg.norm(u_gt)) > 1.0 + max(float(tol), 1e-9) * 10.0:
            return {"valid": False, "reason": "gt_label_outside_disk",
                    "miss_index": int(i), "xy": xy, "latents": latents,
                    "progress": s_values, "miss": miss,
                    "coverage": float(np.mean(~miss)),
                    "nearest_distance_scene": None}
        xy[i] = p_gt
        latents[i] = u_gt
        s_values[i] = s_gt
        cursor, cursor_t = j, float(t_mid)
    if N > 1 and not np.all(np.diff(s_values) > 0):
        return {"valid": False, "reason": "gt_portal_order_not_monotone",
                "miss_index": -1, "xy": xy, "latents": latents,
                "progress": s_values, "miss": miss,
                "coverage": float(np.mean(~miss)),
                "nearest_distance_scene": None}
    return {"valid": True, "reason": None, "miss_index": -1, "xy": xy,
            "latents": latents, "progress": s_values, "miss": miss,
            "coverage": float(np.mean(~miss)), "nearest_distance_scene": None}


def _nearest_ellipse_distance(path: np.ndarray, center: np.ndarray,
                              matrix: np.ndarray) -> float:
    """Diagnostic only: closest Euclidean distance from ``path`` to the ellipse."""
    path = np.asarray(path, dtype=np.float64).reshape(-1, 2)
    inv = np.linalg.inv(np.asarray(matrix, dtype=np.float64).reshape(2, 2))
    u = (path - np.asarray(center, dtype=np.float64).reshape(2)[None, :]) @ inv.T
    norm = np.linalg.norm(u, axis=1)
    # scale the disk radius deficit back to scene units with the smaller axis
    scale = float(np.min(np.linalg.eigvalsh(np.asarray(matrix, dtype=np.float64))))
    return float(max(0.0, (norm.min() - 1.0)) * max(scale, 1e-12))


# --------------------------------------------------------------------------- #
# path certificate
# --------------------------------------------------------------------------- #
def path_safety_certificate(path: np.ndarray, portals: PortalSet,
                            tol: float = 1.0e-6) -> Dict:
    """Per-segment convex-region certificate of a decoded polyline (spec §8).

    ``path = [S, p_1, ..., p_N, G]`` with ``N = K - 1``.  Segment ``k``
    (``k = 0..K-1``) must lie inside ``C_k``: both of its endpoints do, and the
    region is convex, so the segment does.  This is a geometric certificate --
    it says nothing about curvature/velocity feasibility.
    """
    path = np.asarray(path, dtype=np.float64).reshape(-1, 2)
    regions = list(portals.regions)
    segments = len(path) - 1
    detail: List[Dict] = []
    if segments != len(regions):
        return {"ok": False, "reason": "segment_count_mismatch",
                "segments": segments, "regions": len(regions),
                "per_segment": [], "worst_violation_scene": float("inf")}
    worst = 0.0
    for k in range(segments):
        region = regions[k]
        p, q = path[k], path[k + 1]
        worst_here = max(float(points_inside_region(p[None], region["A"],
                                                    region["b"])[0]),
                         float(points_inside_region(q[None], region["A"],
                                                    region["b"])[0]))
        # the segment is inside iff both endpoints are (convexity); the dense
        # sampling below is a belt-and-braces numerical check, not the proof
        alpha = np.linspace(0.0, 1.0, 17)[:, None]
        samples = p[None] * (1.0 - alpha) + q[None] * alpha
        sampled = float(points_inside_region(samples, region["A"],
                                             region["b"]).max())
        worst = max(worst, worst_here, sampled)
        detail.append({"segment": k, "endpoint_violation": worst_here,
                       "sampled_violation": sampled,
                       "ok": bool(worst_here <= float(tol)
                                  and sampled <= float(tol))})
    return {"ok": bool(worst <= float(tol)), "reason": None, "segments": segments,
            "regions": len(regions), "per_segment": detail,
            "worst_violation_scene": float(worst)}


# --------------------------------------------------------------------------- #
# small helper used by the cache builder
# --------------------------------------------------------------------------- #
def env_info() -> Dict:
    """Recorded in the cache fingerprint (solver identity, spec §11)."""
    cp = _cvxpy_modules()
    info = {"cvxpy": None, "solvers": [], "numpy": np.__version__}
    if cp is not None:
        info["cvxpy"] = getattr(cp, "__version__", "?")
        info["solvers"] = sorted(str(s) for s in cp.installed_solvers())
    return info


def default_config(overrides: Optional[Dict] = None) -> Dict:
    cfg = dict(DEFAULT_PORTAL_GEOMETRY)
    cfg.update({k: v for k, v in (overrides or {}).items() if k in cfg})
    return cfg


def solver_available(name: str = "CLARABEL") -> bool:
    cp = _cvxpy_modules()
    if cp is None:                              # pragma: no cover
        return False
    return str(name).upper() in {str(s).upper() for s in cp.installed_solvers()}


def torch_device_note() -> str:                 # pragma: no cover - diagnostics
    return "portal_geometry runs on CPU (numpy/cvxpy); pid=%d" % os.getpid()
