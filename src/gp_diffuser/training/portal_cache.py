"""Build the frozen Portal cache (two-stage design Stage B, spec §6 / §11).

For every sample of a split this runs the **frozen branch A** once, converts its
intermediate clean prediction into Portal geometry, and stores the condition
together with the GT Portal labels:

    Map / S / G
      -> branch A at t_g                (map-only DiT, no safety features)
      -> P_guide (decoded clean curve)
      -> PathSafe ellipses along P_guide -> ordered convex cells
      -> adjacent intersections -> MVIE -> Portal ellipses (c_i, B_i)
      -> GT path x Portal ellipses -> GT Portal points / latents

Three rules the spec makes non-negotiable are enforced here:

* the Portal **condition never comes from the GT path** -- only from branch A's
  prediction, which is exactly the input branch B will see at inference time
  (spec §6.1);
* a sample whose geometry is incomplete (degenerate cell, empty intersection,
  failed MVIE, dropped cell, inserted bridge) is stored as INVALID with a reason
  and excluded from training -- nothing is repaired, bridged or silently
  projected (spec §4.2 / §6.3 / §15);
* every record carries the identity of the frozen branch A and of the whole
  geometry configuration, so a stale cache can never be reused (spec §11).
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, List, Optional

import numpy as np
import torch

from ..config import project_path
from ..frames import SceneTransform
from ..safety.convex_region import EllipseRegionBuilder
from ..safety.portal_geometry import (build_portal_set, env_info,
                                      extract_gt_portal_labels,
                                      points_inside_region,
                                      regions_from_corridor)
from ..safety.safety_corridor import build_safety_corridor
from ..safety.safety_features import ellipse_shape4_to_scene

__all__ = [
    "PORTAL_CACHE_VERSION",
    "portal_cache_path",
    "portal_fingerprint",
    "guide_controller",
    "build_portal_geometry",
    "build_portal_cache",
    "load_portal_cache",
]

PORTAL_CACHE_VERSION = "portal_cache_v1"

#: Length of the path token fed to PathSafe-EllipseNet (= ``guidance.path_points``)
_DEFAULT_PATH_POINTS = 128


def portal_cache_path(cfg: dict, split: str) -> str:
    directory = str((cfg.get("dataset") or {}).get("cache_dir", "outputs/cache"))
    return project_path(directory, "portal_%s.npz" % split)


def _portal_cfg(cfg: dict) -> Dict:
    return dict(cfg.get("portal") or {})


def portal_fingerprint(cfg: dict, split: str, size: int,
                       guide_checkpoint: Optional[str] = None,
                       pathsafe_checkpoint: Optional[str] = None,
                       dataset_descriptor=None, dataset=None) -> str:
    """Everything that changes the cached geometry (spec §11).

    ``dataset`` (an object with a ``digest``) wins over ``dataset_descriptor``;
    the descriptor can be passed explicitly by the loader, which verifies a cache
    without holding the dataset in memory.
    """
    portal = _portal_cfg(cfg)
    if dataset is not None:
        dataset_descriptor = getattr(dataset, "digest", None)
    payload = {
        "kind": "portal_cache",
        "version": PORTAL_CACHE_VERSION,
        "split": split,
        "size": int(size),
        "dataset": {k: (cfg.get("dataset") or {}).get(k) for k in
                    ("res_m", "grid", "extent_m", "robot_radius_cells",
                     "min_geodesic_m", "path_points")},
        "dataset_descriptor": dataset_descriptor,
        "trajectory": cfg.get("trajectory"),
        "safety_condition": cfg.get("safety_condition"),
        "guide": portal.get("guide"),
        "geometry": portal.get("geometry"),
        "corridor": portal.get("corridor"),
        "encoding": {"portal_feature": "center_axes_cos2theta_sin2theta",
                     "feature_dim": 6},
        "guide_checkpoint": None,
        "pathsafe_checkpoint": pathsafe_checkpoint,
        "solver": env_info(),
    }
    if guide_checkpoint and os.path.exists(guide_checkpoint):
        stat = os.stat(guide_checkpoint)
        payload["guide_checkpoint"] = {
            "path": os.path.abspath(guide_checkpoint),
            "size": int(stat.st_size),
            "mtime": int(stat.st_mtime),
        }
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def guide_controller(portal_cfg: Dict) -> Dict:
    """``t_g`` / sampling configuration of the frozen branch A (spec §3.2)."""
    guide = dict(portal_cfg.get("guide") or {})
    return {
        "timestep": (None if guide.get("timestep") is None
                     else int(guide["timestep"])),
        "forward_fraction": (None if guide.get("forward_fraction") is None
                             else float(guide["forward_fraction"])),
        "steps": (None if guide.get("steps") is None else int(guide["steps"])),
        "seed": (None if guide.get("seed") is None else int(guide["seed"])),
    }


# --------------------------------------------------------------------------- #
# one sample: guide -> ellipses -> convex cells -> Portal ellipses
# --------------------------------------------------------------------------- #
def _resample_arclength(points: np.ndarray, count: int) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) < 2:
        return np.repeat(points[:1], int(count), axis=0)
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(steps)])
    total = float(cumulative[-1])
    if total <= 1e-12:
        return np.repeat(points[:1], int(count), axis=0)
    target = np.linspace(0.0, total, int(count))
    return np.stack([np.interp(target, cumulative, points[:, 0]),
                     np.interp(target, cumulative, points[:, 1])], axis=-1)


@torch.no_grad()
def build_portal_geometry(guide_curve_scene: torch.Tensor, occupancy: torch.Tensor,
                          sdf: torch.Tensor, safety_generator, transform: SceneTransform,
                          cfg: dict, num_ellipses: int) -> Dict:
    """``P_guide`` -> PathSafe ellipses -> ordered cells -> Portal set.

    The guide path is the ONLY path seen here: no search, no A*, no bridge.  A
    single invalid step makes the whole sample invalid.
    """
    portal_cfg = _portal_cfg(cfg)
    corridor_cfg = dict(portal_cfg.get("corridor") or {})
    # NO bridging and NO cell dropping on this path (spec §4.1 / §15): the
    # corridor builder is used purely as the ordered-cell generator, and the
    # real non-degeneracy test is the exact half-space intersection of the
    # Portal stage.  That is why the overlap RATIO threshold is irrelevant here.
    corridor_cfg["bridge"] = {"enabled": False, "max_bridge_per_gap": 0}
    corridor_cfg["region_stride"] = 1
    corridor_cfg.setdefault("min_overlap_ratio", 1.0e-6)
    geometry_cfg = dict(portal_cfg.get("geometry") or {})

    guide_scene = np.asarray(guide_curve_scene.detach().cpu().numpy(),
                             dtype=np.float64).reshape(-1, 2)
    # PathSafe's input contract is a `dataset.path_points` polylines (128); the
    # network resamples it to its own `num_queries` stations internally, so
    # feeding the CELL COUNT here would silently coarsen the stations' arc-length
    # parameterisation on a curved guide path.
    path_points = int((cfg.get("dataset") or {}).get("path_points",
                                                      _DEFAULT_PATH_POINTS))
    path_anchors = _resample_arclength(guide_scene,
                                       max(path_points, int(num_ellipses)))
    path_m = transform.to_meters(path_anchors)

    device = occupancy.device
    occ_b = occupancy[None] if occupancy.dim() == 2 else occupancy
    sdf_b = sdf[None] if sdf.dim() == 2 else sdf
    if occ_b.dim() == 3:
        occ_b = occ_b[None]
    if sdf_b.dim() == 3:
        sdf_b = sdf_b[None]
    path_t = torch.as_tensor(path_m, dtype=torch.float32, device=device)[None]
    safety = safety_generator(occ_b.float(), sdf_b.float(), path_t)

    centers_m = safety["ellipse_center"][0].detach().cpu().numpy()
    centers_scene = transform.to_scene(centers_m)
    shape4_scene = ellipse_shape4_to_scene(safety["ellipse_shape4"],
                                           transform.scale)
    # the ellipse network emits its own query count: the region anchors follow
    # THAT count, never the resampled guide length
    Q = int(centers_scene.shape[0])
    anchors = torch.linspace(0.0, 1.0, Q, dtype=torch.float64, device=device)
    anchor_scene = _resample_arclength(guide_scene, Q)

    region_cfg = dict((cfg.get("corridor") or {}).get("region") or {})
    region_cfg.update(dict(geometry_cfg.get("region") or {}))
    builder = EllipseRegionBuilder(occ_b.float(), region_cfg)
    # SEED of the ordered convex cells.  ``build_safety_corridor`` takes the
    # seeds as its ``centers`` argument and the ellipses as the METRIC, so both
    # choices are the same shipped primitive; they only differ in what the local
    # region is grown around:
    #   "guide_anchor"  the point of the guide path (always on the route)
    #   "ellipse_center" PathSafe's predicted ellipse centre (the main pipeline's
    #                    convention, but it can drift into an obstacle when the
    #                    guide path hugs a wall - measured: those cells degenerate
    #                    and the chain breaks)
    cell_seed = str(geometry_cfg.get("cell_seed", "guide_anchor"))
    if cell_seed not in ("guide_anchor", "ellipse_center"):
        raise ValueError("portal.geometry.cell_seed must be 'guide_anchor' or "
                         "'ellipse_center', got %r" % (cell_seed,))
    seeds = anchor_scene if cell_seed == "guide_anchor" else centers_scene
    corridor = build_safety_corridor(
        builder, seeds, shape4_scene, anchors, gamma=None,
        gamma_lengths=None, config=corridor_cfg)

    regions, failure = regions_from_corridor(corridor)
    outcome: Dict = {"anchor_scene": anchor_scene, "centers_scene": centers_scene,
                     "shape4_scene": shape4_scene.detach().cpu().numpy()
                     if torch.is_tensor(shape4_scene) else np.asarray(shape4_scene),
                     "num_cells": int(getattr(corridor, "num_cells", 0)),
                     "corridor_valid": bool(getattr(corridor, "valid", False)),
                     "corridor_failure": getattr(corridor, "failure_reason", None),
                     "regions": regions, "portal": None, "status": None}
    if failure is not None:
        outcome["status"] = failure
        return outcome

    portals = build_portal_set(regions, geometry_cfg)
    outcome["portal"] = portals
    if not portals.valid:
        outcome["status"] = "portal_invalid:%s" % (portals.failure_reason or "unknown")
    return outcome


# --------------------------------------------------------------------------- #
# cache builder
# --------------------------------------------------------------------------- #
@torch.no_grad()
def build_portal_cache(dataset, cfg: dict, pipe: Dict, split: str = "train",
                       limit: Optional[int] = None, verbose: bool = True,
                       guide_checkpoint: Optional[str] = None) -> Dict:
    """Run the frozen two-stage front end over ``dataset`` and persist the cache."""
    from ..diffusion.branch_a_guidance import extract_guide_trajectory
    from ..models.boundary import BoundaryDecoder

    portal_cfg = _portal_cfg(cfg)
    dataset_cfg = dict(cfg.get("dataset") or {})
    res_m = float(dataset_cfg.get("res_m", 0.25))
    grid = int(dataset_cfg.get("grid", 256))
    transform = SceneTransform(res_m * grid, grid)
    device = pipe.get("device", "cpu")
    num_ellipses = int((cfg.get("safety_condition") or {}).get("num_ellipses", 64))
    guide = guide_controller(portal_cfg)
    tol_start = float((portal_cfg.get("geometry") or {}).get(
        "start_inside_tol_scene", 2.0e-3))
    gt_tol = float((portal_cfg.get("geometry") or {}).get("gt_label_tol", 1.0e-6))

    boundary = BoundaryDecoder().to(device)
    model = pipe["model"].to(device).eval()
    map_condition_encoder = pipe["map_condition_encoder"].to(device).eval()
    map_encoder = pipe["map_encoder"].to(device).eval()
    codec = pipe["codec"]
    schedule = pipe["schedule"]
    safety_generator = pipe["safety_generator"]

    n = len(dataset) if limit is None else min(int(limit), len(dataset))
    records: List[Dict] = []
    for i in range(n):
        record: Dict = {"dataset_index": int(i)}
        item = dataset[int(i)]
        scene = dataset.raw_scene(int(i))
        occupancy = item["occupancy"].to(device)
        sdf = item["sdf"].to(device)
        start_goal = item["start_goal"].to(device)[None]
        heading = item["heading"].to(device)[None]
        heading_valid = item["heading_valid"].to(device)[None]
        gt_scene = np.asarray(transform.to_scene(scene["gt_path_m"]),
                              dtype=np.float64)

        guide_out = extract_guide_trajectory(
            model, codec, schedule, map_encoder, map_condition_encoder, boundary,
            occupancy=occupancy[None], sdf=sdf[None], start_goal=start_goal,
            heading=heading, heading_valid=heading_valid,
            steps=guide["steps"], timestep=guide["timestep"],
            fraction=guide["forward_fraction"], seed=guide["seed"], device=device)
        guide_scene = guide_out["curve_scene"][0]

        geometry = build_portal_geometry(guide_scene, occupancy, sdf,
                                        safety_generator, transform, cfg,
                                        num_ellipses)
        record.update({
            "guide_path_scene": np.asarray(guide_scene.detach().cpu().numpy(),
                                          dtype=np.float32),
            "guide_timestep": int(guide_out["t_g"]),
            "guide_stop_index": int(guide_out["stop_index"]),
            "guide_timing_s": float(guide_out["timing_s"]),
            "start_goal_scene": np.asarray(item["start_goal"], dtype=np.float32),
            "heading": np.asarray(item["heading"], dtype=np.float32),
            "heading_valid": np.asarray(item["heading_valid"], dtype=bool),
        })
        if geometry["status"] is not None:
            record.update({"valid": False, "status": geometry["status"],
                           "num_cells": geometry["num_cells"],
                           "num_portals": 0})
            records.append(record)
            if verbose:
                print("  portal cache %s: %d/%d %s" % (split, i + 1, n,
                                                       geometry["status"]),
                      flush=True)
            continue

        portals = geometry["portal"]
        regions = geometry["regions"]
        labels = extract_gt_portal_labels(gt_scene, portals, tol=gt_tol)
        start_residual = float(points_inside_region(
            np.asarray(item["start_goal"][0]), regions[0]["A"], regions[0]["b"])[0])
        goal_residual = float(points_inside_region(
            np.asarray(item["start_goal"][1]), regions[-1]["A"],
            regions[-1]["b"])[0])

        status = None
        if start_residual > tol_start:
            status = "start_outside_first_region"
        elif goal_residual > tol_start:
            status = "goal_outside_last_region"
        elif not labels["valid"]:
            status = labels["reason"]
        if status is not None:
            record.update({"valid": False, "status": status,
                           "num_cells": len(regions),
                           "num_portals": int(portals.num_portals),
                           "gt_portal_coverage": float(labels.get("coverage", 0.0)),
                           "gt_miss_index": int(labels.get("miss_index", -1)),
                           "start_residual_scene": start_residual,
                           "goal_residual_scene": goal_residual})
            records.append(record)
            if verbose:
                print("  portal cache %s: %d/%d %s" % (split, i + 1, n, status),
                      flush=True)
            continue

        max_faces = max(len(region["b"]) for region in regions)
        region_A = np.zeros((len(regions), max_faces, 2), dtype=np.float32)
        region_b = np.full((len(regions), max_faces), np.inf, dtype=np.float32)
        region_mask = np.zeros(len(regions), dtype=bool)
        for k, region in enumerate(regions):
            faces = np.asarray(region["A"], dtype=np.float32)
            region_A[k, :len(faces)] = faces
            region_b[k, :len(faces)] = np.asarray(region["b"], dtype=np.float32)
            region_mask[k] = True

        record.update({
            "valid": True, "status": "ok",
            "num_cells": int(len(regions)),
            "num_portals": int(portals.num_portals),
            "portal_center": portals.centers.astype(np.float32),
            "portal_B": portals.matrices.astype(np.float32),
            "portal_feature": portals.features.astype(np.float32),
            "portal_u_gt": labels["latents"].astype(np.float32),
            "portal_gt_xy": labels["xy"].astype(np.float32),
            "portal_progress": labels["progress"].astype(np.float32),
            "portal_anchor": portals.progress.astype(np.float32),
            "portal_residual": portals.residuals.astype(np.float32),
            "intersection_area": portals.intersection_area.astype(np.float32),
            "region_A": region_A, "region_b": region_b,
            "region_mask": region_mask,
            "region_anchor": np.asarray([r["anchor"] for r in regions],
                                        dtype=np.float32),
            "max_mvie_residual": float(np.max(portals.residuals)),
            "gt_portal_coverage": float(labels["coverage"]),
            "gt_spacing_scene": float(np.linalg.norm(
                np.diff(gt_scene, axis=0), axis=1).mean()),
            "start_residual_scene": start_residual,
            "goal_residual_scene": goal_residual,
        })
        # the GT latent must sit inside its own ellipse (spec §6.2)
        u_norm = np.linalg.norm(labels["latents"], axis=1)
        record["gt_label_max_norm"] = float(u_norm.max()) if len(u_norm) else 0.0
        records.append(record)
        if verbose and (i + 1) % 8 == 0:
            print("  portal cache %s: %d/%d" % (split, i + 1, n), flush=True)

    out = portal_cache_path(cfg, split)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    payload, meta = _stack_records(records)
    np.savez_compressed(out, **payload)
    pathsafe_meta = (getattr(pipe.get("net"), "checkpoint_meta", None) or {})
    meta.update({
        "split": split, "size": int(n), "version": PORTAL_CACHE_VERSION,
        "guide": guide,
        "guide_checkpoint": guide_checkpoint,
        "pathsafe_checkpoint": pathsafe_meta.get("path"),
        "dataset_descriptor": getattr(dataset, "digest", None),
        "fingerprint": portal_fingerprint(
            cfg, split, n, (os.path.abspath(guide_checkpoint)
                            if guide_checkpoint else None),
            pathsafe_meta.get("path"), dataset=dataset),
        "scene_scale": float(transform.scale),
        "status_counts": _count(records),
    })
    with open(out.replace(".npz", "_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, default=float)
    print("portal cache written: %s (%d samples, %d valid, %d portals/sample means %s,"
          " fingerprint %s)"
          % (out, n, meta["valid_samples"], meta.get("num_portals_mode"),
             meta["status_counts"], meta["fingerprint"]), flush=True)
    return {"path": out, "meta": meta}


def _count(records: List[Dict]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for record in records:
        key = str(record.get("status", "unknown"))
        counts[key] = counts.get(key, 0) + 1
    return counts


def _stack_records(records: List[Dict]) -> tuple:
    """Pad the per-sample records into arrays + the cache metadata."""
    n = len(records)
    valid = np.zeros(n, dtype=bool)
    num_portals = np.zeros(n, dtype=np.int32)
    num_cells = np.zeros(n, dtype=np.int32)
    status = np.array([str(r.get("status", "")) for r in records], dtype="U64")
    dataset_index = np.array([int(r.get("dataset_index", -1)) for r in records],
                             dtype=np.int64)
    guide_timestep = np.array([int(r.get("guide_timestep", -1)) for r in records],
                              dtype=np.int32)
    start_goal_scene = np.zeros((n, 2, 2), dtype=np.float32)
    heading = np.zeros((n, 2, 2), dtype=np.float32)
    heading_valid = np.zeros((n, 2), dtype=bool)
    start_residual = np.zeros(n, dtype=np.float32)
    goal_residual = np.zeros(n, dtype=np.float32)
    coverage = np.zeros(n, dtype=np.float32)
    max_residual = np.zeros(n, dtype=np.float32)
    gt_spacing = np.zeros(n, dtype=np.float32)
    guide_timing = np.zeros(n, dtype=np.float32)

    built = [r for r in records if r.get("valid") and "portal_center" in r]
    Nmax = max((r["portal_center"].shape[0] for r in built), default=0)
    Kmax = max((r["region_A"].shape[0] for r in built), default=0)
    Fmax = max((r["region_A"].shape[1] for r in built), default=0)
    Pmax = max((r["guide_path_scene"].shape[0] for r in records), default=0)

    portal_center = np.zeros((n, Nmax, 2), dtype=np.float32)
    portal_B = np.zeros((n, Nmax, 2, 2), dtype=np.float32)
    portal_feature = np.zeros((n, Nmax, 6), dtype=np.float32)
    portal_u_gt = np.zeros((n, Nmax, 2), dtype=np.float32)
    portal_gt_xy = np.zeros((n, Nmax, 2), dtype=np.float32)
    portal_progress = np.zeros((n, Nmax), dtype=np.float32)
    portal_anchor = np.zeros((n, Nmax), dtype=np.float32)
    portal_residual = np.zeros((n, Nmax), dtype=np.float32)
    intersection_area = np.zeros((n, Nmax), dtype=np.float32)
    region_A = np.zeros((n, Kmax, Fmax, 2), dtype=np.float32)
    region_b = np.full((n, Kmax, Fmax), np.inf, dtype=np.float32)
    region_mask = np.zeros((n, Kmax), dtype=bool)
    region_anchor = np.zeros((n, Kmax), dtype=np.float32)
    guide_path_scene = np.zeros((n, Pmax, 2), dtype=np.float32)

    for i, record in enumerate(records):
        valid[i] = bool(record.get("valid", False))
        num_portals[i] = int(record.get("num_portals", 0))
        num_cells[i] = int(record.get("num_cells", 0))
        start_goal_scene[i] = record.get("start_goal_scene",
                                         np.zeros((2, 2), np.float32))
        heading[i] = record.get("heading", np.zeros((2, 2), np.float32))
        heading_valid[i] = record.get("heading_valid", np.zeros(2, bool))
        start_residual[i] = float(record.get("start_residual_scene", 0.0))
        goal_residual[i] = float(record.get("goal_residual_scene", 0.0))
        coverage[i] = float(record.get("gt_portal_coverage", 0.0))
        max_residual[i] = float(record.get("max_mvie_residual", 0.0))
        gt_spacing[i] = float(record.get("gt_spacing_scene", 0.0))
        guide_timing[i] = float(record.get("guide_timing_s", 0.0))
        path = record.get("guide_path_scene")
        if path is not None:
            guide_path_scene[i, :len(path)] = path
        if not (record.get("valid") and "portal_center" in record):
            continue
        count = record["portal_center"].shape[0]
        portal_center[i, :count] = record["portal_center"]
        portal_B[i, :count] = record["portal_B"]
        portal_feature[i, :count] = record["portal_feature"]
        portal_u_gt[i, :count] = record["portal_u_gt"]
        portal_gt_xy[i, :count] = record["portal_gt_xy"]
        portal_progress[i, :count] = record["portal_progress"]
        portal_anchor[i, :count] = record["portal_anchor"]
        portal_residual[i, :count] = record["portal_residual"]
        intersection_area[i, :count] = record["intersection_area"]
        rows, faces = record["region_A"].shape[:2]
        region_A[i, :rows, :faces] = record["region_A"]
        region_b[i, :rows, :faces] = record["region_b"]
        region_mask[i, :rows] = record["region_mask"]
        region_anchor[i, :rows] = record["region_anchor"]

    payload = {
        "sample_id": dataset_index, "dataset_index": dataset_index,
        "valid": valid, "status": status,
        "num_portals": num_portals, "num_cells": num_cells,
        "guide_timestep": guide_timestep, "guide_timing_s": guide_timing,
        "guide_path_scene": guide_path_scene,
        "portal_center": portal_center, "portal_B": portal_B,
        "portal_feature": portal_feature, "portal_u_gt": portal_u_gt,
        "portal_gt_xy": portal_gt_xy, "portal_progress": portal_progress,
        "portal_anchor": portal_anchor, "portal_residual": portal_residual,
        "intersection_area": intersection_area,
        "region_A": region_A, "region_b": region_b, "region_mask": region_mask,
        "region_anchor": region_anchor,
        "start_goal_scene": start_goal_scene, "heading": heading,
        "heading_valid": heading_valid,
        "start_residual_scene": start_residual,
        "goal_residual_scene": goal_residual,
        "gt_portal_coverage": coverage, "max_mvie_residual": max_residual,
        "gt_spacing_scene": gt_spacing,
    }
    built_counts = [int(r["num_portals"]) for r in built]
    mode = max(set(built_counts), key=built_counts.count) if built_counts else 0
    meta = {"format": "portal", "cache_version": PORTAL_CACHE_VERSION,
            "samples": n, "valid_samples": int(valid.sum()),
            "num_portals_max": int(Nmax), "num_portals_mode": int(mode),
            "num_cells_max": int(Kmax), "max_faces": int(Fmax),
            "path_points": int(Pmax),
            "records": [{"index": int(r.get("dataset_index", -1)),
                         "status": str(r.get("status")),
                         "num_cells": int(r.get("num_cells", 0)),
                         "num_portals": int(r.get("num_portals", 0))}
                        for r in records]}
    return payload, meta


def load_portal_cache(cfg: dict, split: str, verify: bool = True,
                      verbose: bool = True, guide_checkpoint: Optional[str] = None,
                      pathsafe_meta: Optional[dict] = None, dataset=None
                      ) -> Optional[Dict[str, np.ndarray]]:
    """Load a Portal cache, refusing one whose fingerprint no longer matches."""
    path = portal_cache_path(cfg, split)
    if not os.path.exists(path):
        return None
    meta_path = path.replace(".npz", "_meta.json")
    recorded = None
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as fh:
            recorded = json.load(fh)
    if verify:
        if recorded is None:
            print("[portal] %s has no meta file - rebuilding" % path)
            return None
        # the loader recomputes from the RECORDED identities unless the caller
        # supplies fresh ones: a cache is never accepted across a difference in
        # branch A, PathSafe, the split, or any geometry constant (spec §11)
        pathsafe_path = ((pathsafe_meta or {}).get("path")
                         or recorded.get("pathsafe_checkpoint"))
        current = portal_fingerprint(
            cfg, split, int(recorded.get("samples", -1)),
            guide_checkpoint or recorded.get("guide_checkpoint"),
            pathsafe_path, dataset_descriptor=recorded.get("dataset_descriptor"),
            dataset=dataset)
        if recorded.get("fingerprint") != current:
            print("[portal] stale cache %s (%s != %s) - rebuild it"
                  % (path, recorded.get("fingerprint"), current))
            return None
        if verbose:
            print("[portal] %s ok (%d/%d valid, %d portals/sample, fingerprint %s)"
                  % (path, int(recorded.get("valid_samples", 0)),
                     int(recorded.get("samples", 0)),
                     int(recorded.get("num_portals_mode", 0)), current))
    with np.load(path) as data:
        cache = {k: np.asarray(data[k]) for k in data.files}
    cache["_meta"] = recorded or {}
    return cache
