"""Branch A GT corridor supervision: ordered convex cells of the GT path.

Spec §2.2-§2.5 / §12.1.  This is the ONLY new training term for branch A (the
map-conditioned branch without safety features):

    L_corridor = (1/M) sum_j v_j^2,
    v_j        = max(0, max_k (a_k^T p_j - b_k))       (unit-normal faces)

where the sampled points ``p_j`` come from the DECODED curve (never from the raw
control polygon) and each point is assigned to exactly ONE ordered cell through
its normalised arc-length progress.

Geometry source (spec §2.2): the cells are built from the **GT path** through the
existing ``EllipseRegionBuilder`` -- the same PathSafe obstacle/face machinery the
inference corridor uses, seeded at points along the GT path.  There is no A*, no
second region algorithm, and the cells are precomputed offline and frozen in a
cache, so no gradient can ever flow into the constraint set.

Two modelling choices worth stating explicitly:

* the progress interval of cell ``i`` is stored in the table (``progress_lo`` /
  ``progress_hi``) instead of being assumed equal for all cells;
* a sample whose corridor is invalid (unbounded cell, GT point outside its own
  cell, not enough faces) is reported and its corridor term is zeroed instead of
  training against a broken constraint set.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..config import project_path
from ..frames import SceneTransform
from ..safety.convex_region import EllipseRegionBuilder

__all__ = [
    "DEFAULT_CORRIDOR_LOSS",
    "uniform_arclength_samples",
    "build_gt_corridor_table",
    "batched_corridor_tables",
    "corridor_violation",
    "corridor_violation_stats",
    "build_gt_corridor_cache",
    "load_gt_corridor_cache",
    "gt_corridor_cache_path",
    "gt_corridor_fingerprint",
]

DEFAULT_CORRIDOR_LOSS: Dict[str, float] = {
    "num_regions": 64.0,          # Q anchors along the GT path
    "sample_points": 256.0,       # M uniform arc-length samples per curve
    "margin_scene": 0.0,
    "min_faces": 3.0,
}


# --------------------------------------------------------------------------- #
# differentiable uniform arc-length sampling
# --------------------------------------------------------------------------- #
def uniform_arclength_samples(curve: torch.Tensor, num_samples: int
                              ) -> Tuple[torch.Tensor, torch.Tensor]:
    """``curve [B,H,2]`` -> ``(points [B,M,2], progress [B,M])``.

    Points are linearly interpolated along the polyline at ``M`` uniform
    arc-length positions, so gradients reach every original point (no
    ``argmin``/gather-from-input plumbing, no non-differentiable resampling).
    """
    if curve.dim() != 3 or curve.shape[-1] != 2:
        raise ValueError("curve must be [B,H,2], got %s" % (tuple(curve.shape),))
    B, H, _ = curve.shape
    if H < 2:
        raise ValueError("curve needs at least 2 points, got %d" % H)
    steps = torch.linalg.norm(curve[:, 1:] - curve[:, :-1], dim=-1)     # [B,H-1]
    cumulative = torch.cat([torch.zeros(B, 1, dtype=curve.dtype, device=curve.device),
                            torch.cumsum(steps, dim=1)], dim=1)          # [B,H]
    total = cumulative[:, -1].clamp_min(1e-9)
    fractions = torch.linspace(0.0, 1.0, int(num_samples), dtype=curve.dtype,
                               device=curve.device)
    target = total[:, None] * fractions[None, :]                         # [B,M]
    index = torch.searchsorted(cumulative.contiguous(), target.contiguous())
    index = index.clamp(1, H - 1)
    upper = cumulative.gather(1, index)
    lower = cumulative.gather(1, index - 1)
    weight = ((target - lower) / (upper - lower).clamp_min(1e-12))[:, :, None]
    p0 = curve.gather(1, (index - 1)[:, :, None].expand(-1, -1, 2))
    p1 = curve.gather(1, index[:, :, None].expand(-1, -1, 2))
    points = p0 * (1.0 - weight) + p1 * weight
    progress = target / total[:, None]
    return points, progress


# --------------------------------------------------------------------------- #
# offline GT corridor table
# --------------------------------------------------------------------------- #
def _resample_uniform(path: np.ndarray, count: int) -> np.ndarray:
    path = np.asarray(path, dtype=np.float64).reshape(-1, 2)
    if len(path) < 2:
        return np.repeat(path[:1], int(count), axis=0)
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(steps)])
    total = float(cumulative[-1])
    if total <= 1e-12:
        return np.repeat(path[:1], int(count), axis=0)
    targets = np.linspace(0.0, total, int(count))
    x = np.interp(targets, cumulative, path[:, 0])
    y = np.interp(targets, cumulative, path[:, 1])
    return np.stack([x, y], axis=-1)


def _anchors_in_obstacle(occupancy_scene: torch.Tensor, anchors_scene: np.ndarray,
                         threshold: float = 0.5) -> np.ndarray:
    """``[Q]`` mask of anchors that land on a blocked cell (no dilation).

    The GT path is collision-free by construction, so an anchor inside an
    obstacle means the sample itself is broken and must not contribute a
    corridor term (spec §2.5).
    """
    maps = occupancy_scene.reshape(1, 1, *occupancy_scene.shape[-2:]).float()
    grid = torch.as_tensor(anchors_scene, dtype=maps.dtype).reshape(1, -1, 1, 2)
    value = F.grid_sample(maps, grid, mode="bilinear", padding_mode="zeros",
                          align_corners=False)[0, 0, :, 0]
    outside = (torch.as_tensor(anchors_scene).abs() > 1.0).any(dim=-1)
    return (value > float(threshold)).numpy() | outside.numpy()


def gt_region_config(cfg: dict) -> Dict:
    """Region-builder config used for the GT cells of branch A.

    ``safety_margin`` defaults to **0** here, unlike the inference corridor: the
    GT path is the supervision target, and an inward margin large enough to cut
    a face BEHIND an anchor would make the cell exclude the very point it was
    built around (measured on the synthetic split: 45-69 % of anchors fell
    outside their own cell with the 0.02 default, 0 % with 0.0).  The obstacle
    inflation the dataset already applies to ``occupancy`` is what keeps the
    cells away from the walls.
    """
    region = dict((cfg.get("corridor") or {}).get("region") or {})
    region["safety_margin"] = 0.0        # replaces the inference default (0.02)
    region.update(dict((cfg.get("gt_corridor") or {}).get("region") or {}))
    return region


def build_gt_corridor_table(occupancy_scene: torch.Tensor,
                            gt_curve_scene: torch.Tensor,
                            num_regions: int = 64,
                            region_config: Optional[dict] = None,
                            min_faces: int = 3,
                            anchor_tol: float = 1.0e-3) -> Dict:
    """Ordered convex cells grown around ``num_regions`` GT-path anchors.

    ``occupancy_scene`` is ``[1,1,H,W]`` in the normalised scene frame (the frame
    the region builder and the trajectory state share) and ``gt_curve_scene`` is
    ``[P,2]`` in the same frame.

    Returns ``table`` with ``cell_A [R,F,2]``, ``cell_b [R,F]``,
    ``cell_mask [R]``, ``anchors [R]``, ``progress_lo/hi [R]``, ``valid`` and a
    ``status`` string describing the first failure (if any).
    """
    gt = torch.as_tensor(gt_curve_scene, dtype=torch.float32).reshape(-1, 2)
    anchors_xy = _resample_uniform(gt.detach().cpu().numpy(), int(num_regions))
    Q = int(anchors_xy.shape[0])
    info: Dict = {"num_regions": Q, "valid": True, "status": None,
                  "invalid_regions": [], "face_counts": []}
    empty = {"cell_A": np.zeros((0, 3, 2), dtype=np.float32),
             "cell_b": np.full((0, 3), np.inf, dtype=np.float32),
             "cell_mask": np.zeros(0, dtype=bool),
             "anchors": np.zeros(0, dtype=np.float64),
             "progress_lo": np.zeros(0, dtype=np.float64),
             "progress_hi": np.zeros(0, dtype=np.float64),
             **info}
    if Q < 1:
        return {**empty, "valid": False, "status": "no_anchors"}

    builder = EllipseRegionBuilder(
        torch.as_tensor(occupancy_scene, dtype=torch.float32).reshape(1, 1, *occupancy_scene.shape[-2:]),
        dict(region_config or {}))
    centers = torch.as_tensor(anchors_xy, dtype=torch.float32).reshape(1, Q, 2)
    quadratic = torch.eye(2, dtype=torch.float32).reshape(1, 1, 2, 2)
    quadratic = quadratic.expand(1, Q, 2, 2).contiguous()
    A, b, mask, valid = builder.build_from_metric(centers, quadratic)
    A_np = A[0].detach().cpu().numpy().astype(np.float64)
    b_np = b[0].detach().cpu().numpy().astype(np.float64)
    mask_np = mask[0].detach().cpu().numpy().astype(bool)
    valid_np = valid[0].detach().cpu().numpy().astype(bool)

    cells: List[Tuple[np.ndarray, np.ndarray]] = []
    invalid: List[int] = []
    in_obstacle = _anchors_in_obstacle(torch.as_tensor(occupancy_scene), anchors_xy)
    for i in range(Q):
        faces = A_np[i][mask_np[i]]
        rhs = b_np[i][mask_np[i]]
        finite = np.isfinite(faces).all(axis=1) & np.isfinite(rhs)
        faces, rhs = faces[finite], rhs[finite]
        info["face_counts"].append(int(len(rhs)))
        anchor_residual = (float((anchors_xy[i] @ faces.T - rhs).max())
                           if len(rhs) else float("inf"))
        if bool(in_obstacle[i]):
            invalid.append(i)           # GT itself is not free here
        elif (not bool(valid_np[i])) or len(rhs) < int(min_faces):
            invalid.append(i)
        elif anchor_residual > float(anchor_tol):
            # the cell would exclude the GT point it was built around: training
            # against it would penalise the GT itself (spec §2.5)
            invalid.append(i)
        cells.append((faces, rhs))

    # every region keeps a real progress INTERVAL (not an assumed equal length)
    anchors_s = np.linspace(0.0, 1.0, Q, dtype=np.float64)
    half = 0.5 / max(1, Q - 1)
    progress_lo = np.clip(anchors_s - half, 0.0, 1.0)
    progress_hi = np.clip(anchors_s + half, 0.0, 1.0)
    progress_hi[-1] = 1.0

    if invalid:
        info["invalid_regions"] = [int(i) for i in invalid]
        info["valid"] = False
        info["status"] = "invalid_region:%d" % int(invalid[0])
        # an invalid sample carries NO rows at all: nothing may be trained on it
        return {**empty, **info}

    max_faces = max(len(rhs) for _, rhs in cells)
    cell_A = np.zeros((Q, max_faces, 2), dtype=np.float32)
    cell_b = np.full((Q, max_faces), np.inf, dtype=np.float32)
    cell_mask = np.zeros(Q, dtype=bool)
    for i, (faces, rhs) in enumerate(cells):
        cell_A[i, :len(rhs)] = faces.astype(np.float32)
        cell_b[i, :len(rhs)] = rhs.astype(np.float32)
        cell_mask[i] = True
    return {"cell_A": cell_A, "cell_b": cell_b, "cell_mask": cell_mask,
            "anchors": anchors_s, "progress_lo": progress_lo,
            "progress_hi": progress_hi, **info}


def batched_corridor_tables(cache: Dict[str, np.ndarray], index, device=None
                            ) -> Dict[str, torch.Tensor]:
    """Gather per-sample GT corridor tables into padded batch tensors."""
    index = np.asarray(index, dtype=np.int64).reshape(-1)
    tensors = {}
    for key in ("cell_A", "cell_b", "cell_mask", "progress_lo", "progress_hi"):
        value = np.asarray(cache[key])[index]
        tensors[key] = torch.as_tensor(value, device=device)
    tensors["valid"] = torch.as_tensor(
        np.asarray(cache.get("valid", np.ones(len(cache["cell_A"]), bool)))[index],
        dtype=torch.bool, device=device)
    return tensors


# --------------------------------------------------------------------------- #
# the loss
# --------------------------------------------------------------------------- #
def corridor_violation(curve_scene: torch.Tensor, tables: Dict[str, torch.Tensor],
                       margin: float = 0.0, num_samples: int = 256,
                       reduction: str = "mean") -> torch.Tensor:
    """``L_corridor`` per sample: mean of squared half-space violations.

    ``curve_scene [B,H,2]`` must be the DECODED curve (spec §2.3 explicitly
    forbids using the control polygon as the physical path).
    """
    if curve_scene.dim() != 3:
        raise ValueError("curve_scene must be [B,H,2], got %s"
                         % (tuple(curve_scene.shape),))
    points, progress = uniform_arclength_samples(curve_scene, int(num_samples))
    B, M, _ = points.shape
    device, dtype = points.device, points.dtype
    zero = points.reshape(B, -1).sum(dim=1) * 0.0        # [B], graph-connected
    if int(tables["cell_A"].shape[1]) == 0:
        return zero if reduction == "none" else zero.mean()

    cell_A = tables["cell_A"].to(device=device, dtype=dtype)        # [B,R,F,2]
    cell_b = tables["cell_b"].to(device=device, dtype=dtype)        # [B,R,F]
    cell_mask = tables["cell_mask"].to(device=device).bool()        # [B,R]
    lo = tables["progress_lo"].to(device=device, dtype=dtype)       # [B,R]
    hi = tables["progress_hi"].to(device=device, dtype=dtype)
    sample_valid = tables.get("valid")
    if sample_valid is not None:
        sample_valid = sample_valid.to(device=device).bool()

    # ---- cell index of every sample from its own normalised progress -----
    mid = 0.5 * (lo + hi)                                          # [B,R]
    # searchsorted on the monotone midpoints: M progress values -> R bins
    cell = torch.searchsorted(mid.contiguous(), progress.contiguous())
    cell = cell.clamp(0, mid.shape[1] - 1)

    gather = cell[:, :, None, None].expand(B, M, cell_A.shape[2], 2)
    faces = cell_A.gather(1, gather)                               # [B,M,F,2]
    rhs = cell_b.gather(1, cell[:, :, None].expand(B, M, cell_b.shape[2]))
    finite = torch.isfinite(faces).all(dim=-1) & torch.isfinite(rhs)  # [B,M,F]
    norms = torch.linalg.norm(faces, dim=-1).clamp_min(1e-12)
    g = (faces * points[:, :, None, :]).sum(dim=-1) / norms - rhs / norms
    g = torch.where(finite, g, torch.full_like(g, -1.0e6))
    v = torch.relu(g - float(margin)).amax(dim=-1)                 # [B,M]
    per = (v ** 2).mean(dim=1)                                     # [B]
    mask = cell_mask.gather(1, cell).all(dim=1) & finite.any(dim=-1).all(dim=1)
    if sample_valid is not None:
        mask = mask & sample_valid
    per = torch.where(mask, per, zero)
    if reduction == "none":
        return per
    if reduction == "mean":
        weight = mask.to(dtype)
        return (per * weight).sum() / weight.sum().clamp_min(1.0)
    raise ValueError("reduction must be 'none' or 'mean', got %r" % (reduction,))


def corridor_violation_stats(curve_scene: torch.Tensor,
                             tables: Dict[str, torch.Tensor],
                             margin: float = 0.0, num_samples: int = 256,
                             scene_scale: float = 32.0) -> Dict[str, float]:
    """Reporting-only metrics (spec §2.6): fraction / mean / max violation."""
    points, progress = uniform_arclength_samples(curve_scene.detach(), int(num_samples))
    B, M, _ = points.shape
    device, dtype = points.device, points.dtype
    mid = 0.5 * (tables["progress_lo"].to(device, dtype)
                 + tables["progress_hi"].to(device, dtype))
    cell = torch.searchsorted(mid.contiguous(), progress.contiguous())
    cell = cell.clamp(0, mid.shape[1] - 1)
    faces = tables["cell_A"].to(device, dtype).gather(
        1, cell[:, :, None, None].expand(B, M, tables["cell_A"].shape[2], 2))
    rhs = tables["cell_b"].to(device, dtype).gather(
        1, cell[:, :, None].expand(B, M, tables["cell_b"].shape[2]))
    finite = torch.isfinite(faces).all(dim=-1) & torch.isfinite(rhs)
    norms = torch.linalg.norm(faces, dim=-1).clamp_min(1e-12)
    g = (faces * points[:, :, None, :]).sum(dim=-1) / norms - rhs / norms
    g = torch.where(finite, g, torch.full_like(g, -1.0e6))
    v = torch.relu(g - float(margin)).amax(dim=-1)
    scale = float(scene_scale)
    return {
        "corridor_violation_fraction": float((v > 0).to(dtype).mean()),
        "corridor_violation_mean_scene": float(v.mean()),
        "corridor_violation_max_scene": float(v.max()),
        "corridor_violation_mean_m": float(v.mean()) * scale,
        "corridor_violation_max_m": float(v.max()) * scale,
    }


# --------------------------------------------------------------------------- #
# cache (offline, frozen)
# --------------------------------------------------------------------------- #
def gt_corridor_cache_path(cfg: dict, split: str) -> str:
    directory = str((cfg.get("dataset") or {}).get("cache_dir", "outputs/cache"))
    return project_path(directory, "gt_corridor_%s.npz" % split)


def gt_corridor_fingerprint(cfg: dict, split: str, size: int, dataset=None) -> str:
    payload = {
        "kind": "gt_corridor",
        "split": split,
        "size": int(size),
        "dataset": {k: (cfg.get("dataset") or {}).get(k) for k in
                    ("res_m", "grid", "extent_m", "path_points", "min_geodesic_m")},
        "gt_corridor": cfg.get("gt_corridor"),
        "corridor_region": gt_region_config(cfg),
        "trajectory": cfg.get("trajectory"),
        "dataset_descriptor": (getattr(dataset, "digest", None)
                               if dataset is not None else None),
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def build_gt_corridor_cache(dataset, cfg: dict, split: str = "train",
                            limit: Optional[int] = None,
                            verbose: bool = True) -> Dict:
    """Build and persist the frozen GT corridor tables of one split."""
    gt_cfg = dict(cfg.get("gt_corridor") or {})
    num_regions = int(gt_cfg.get("num_regions", DEFAULT_CORRIDOR_LOSS["num_regions"]))
    min_faces = int(gt_cfg.get("min_faces", DEFAULT_CORRIDOR_LOSS["min_faces"]))
    region_cfg = gt_region_config(cfg)
    dataset_cfg = dict(cfg.get("dataset") or {})
    transform = SceneTransform(float(dataset_cfg.get("res_m", 0.25))
                               * int(dataset_cfg.get("grid", 256)),
                               int(dataset_cfg.get("grid", 256)))
    n = len(dataset) if limit is None else min(int(limit), len(dataset))

    tables: List[Dict] = []
    statuses: List[str] = []
    for i in range(n):
        scene = dataset.raw_scene(i)
        occupancy = torch.as_tensor(np.asarray(scene["occupancy"], dtype=np.float32))
        gt_scene = torch.as_tensor(transform.to_scene(scene["gt_path_m"]),
                                   dtype=torch.float32)
        table = build_gt_corridor_table(occupancy[None, None], gt_scene,
                                        num_regions=num_regions,
                                        region_config=region_cfg,
                                        min_faces=min_faces)
        tables.append(table)
        statuses.append(table["status"] or "ok")
        if verbose and (i + 1) % 16 == 0:
            print("  gt corridor cache %s: %d/%d" % (split, i + 1, n), flush=True)

    max_rows = max(t["cell_A"].shape[0] for t in tables)
    max_faces = max(t["cell_A"].shape[1] for t in tables)
    cell_A = np.zeros((n, max_rows, max_faces, 2), dtype=np.float32)
    cell_b = np.full((n, max_rows, max_faces), np.inf, dtype=np.float32)
    cell_mask = np.zeros((n, max_rows), dtype=bool)
    anchors = np.zeros((n, max_rows), dtype=np.float64)
    progress_lo = np.zeros((n, max_rows), dtype=np.float64)
    progress_hi = np.zeros((n, max_rows), dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    for i, table in enumerate(tables):
        rows, faces = table["cell_A"].shape[:2]
        cell_A[i, :rows, :faces] = table["cell_A"]
        cell_b[i, :rows, :faces] = table["cell_b"]
        cell_mask[i, :rows] = table["cell_mask"]
        anchors[i, :rows] = table["anchors"]
        progress_lo[i, :rows] = table["progress_lo"]
        progress_hi[i, :rows] = table["progress_hi"]
        valid[i] = bool(table["valid"])

    out = gt_corridor_cache_path(cfg, split)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, cell_A=cell_A, cell_b=cell_b, cell_mask=cell_mask,
                        anchors=anchors, progress_lo=progress_lo,
                        progress_hi=progress_hi, valid=valid)
    meta = {"split": split, "size": int(n), "num_regions": num_regions,
            "max_rows": int(max_rows), "max_faces": int(max_faces),
            "valid_samples": int(valid.sum()),
            "status_counts": {s: statuses.count(s) for s in sorted(set(statuses))},
            "statuses": statuses,
            "fingerprint": gt_corridor_fingerprint(cfg, split, n, dataset=dataset),
            "scene_scale": float(transform.scale)}
    with open(out.replace(".npz", "_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, default=float)
    print("gt corridor cache written: %s (%d samples, %d valid, fingerprint %s)"
          % (out, n, int(valid.sum()), meta["fingerprint"]), flush=True)
    return {"path": out, "meta": meta}


def load_gt_corridor_cache(cfg: dict, split: str, verify: bool = True,
                           verbose: bool = True, dataset=None
                           ) -> Optional[Dict[str, np.ndarray]]:
    path = gt_corridor_cache_path(cfg, split)
    if not os.path.exists(path):
        return None
    meta_path = path.replace(".npz", "_meta.json")
    recorded = None
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as fh:
            recorded = json.load(fh)
    if verify:
        if recorded is None:
            print("[gt corridor] %s has no meta file - rebuilding" % path)
            return None
        current = gt_corridor_fingerprint(cfg, split, int(recorded.get("size", -1)),
                                          dataset=dataset)
        if recorded.get("fingerprint") != current:
            print("[gt corridor] stale cache %s (%s != %s) - rebuild with "
                  "scripts/build_gt_corridor_cache.py"
                  % (path, recorded.get("fingerprint"), current))
            return None
        if verbose:
            print("[gt corridor] %s ok (%d/%d valid, fingerprint %s)"
                  % (path, int(recorded.get("valid_samples", 0)),
                     int(recorded.get("size", 0)), current))
    with np.load(path) as data:
        return {k: np.asarray(data[k]) for k in data.files}
