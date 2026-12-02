"""Ellipse-tube guidance repair experiments (stages A-F of the repair plan).

One entry point for every stage, always on the SAME T=12 model, the SAME 12 DDIM
forwards and the SAME checkpoint:

    pilot               quick diagnosis (24 samples, as many map_keys as possible)
    energy_ablation     E0 CPCG / E1 soft-min / E2 union gauge / E3 exact Euclidean
    delta_sweep         one displacement cap definition, 0.5 / 1.0 / 2.0 / 4.0 / null
    geometry_forward    Forward 2 / 4 / 6 (config ``geometry_forward`` 1 / 3 / 5)
    final_paired_test   every available test sample x 3 seeds, frozen parameters
    layer_ablation      F0-F3: convex-region guidance x terminal QP

Everything is written under ``outputs/ellipse_tube_repair_t12/`` with
``config_resolved.yaml``, ``experiment_manifest.json``, ``checkpoint_info.json``
and then ``<stage>/{per_sample.csv, per_forward.csv, report.json, figures/}``.

The metrics are deliberately computed the same way BEFORE and AFTER the terminal
QP: the pre-QP curve is decoded from ``controls_unprojected`` with the same
densification, and both go through ``evaluation.metrics.trajectory_metrics``
(the segment sweep, 0.05 m densification).  A zero collision rate after the QP is
NOT evidence about the guidance - that is what the pre-QP columns are for.

    python scripts/run_ellipse_tube_repair_experiments.py --stage pilot \
        --config configs/ellipse_tube_repair_t12.yaml --device cuda \
        --checkpoint outputs/checkpoints/k4p_d2_t12_d4/d2_last.pt
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bootstrap import PROJECT_ROOT, base_parser, load  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from gp_diffuser.evaluation.metrics import trajectory_metrics  # noqa: E402
from gp_diffuser.factory import build_pipeline  # noqa: E402
from gp_diffuser.training.real_dataset import RealTrajectoryDataset  # noqa: E402

OUT_BASE = "outputs/ellipse_tube_repair_t12"
DEFAULT_CHECKPOINT = "outputs/checkpoints/k4p_d2_t12_d4/d2_last.pt"
STAGES = ("pilot", "energy_ablation", "delta_sweep", "geometry_forward",
          "final_paired_test", "layer_ablation")

#: guidance energies under test; ``cpcg`` is the existing half-space baseline
METHODS = {
    "cpcg": {"method": "analytic_squared_hinge_unormalised", "energy": None},
    "softmin": {"method": "ellipse_tube", "energy": "softmin"},
    "union_gauge": {"method": "ellipse_tube", "energy": "union_gauge"},
    "exact_euclidean_union": {"method": "ellipse_tube", "energy": "exact_euclidean_union"},
}
ENERGY_ORDER = ("cpcg", "softmin", "union_gauge", "exact_euclidean_union")
DELTA_CAPS = (0.5, 1.0, 2.0, 4.0, None)          # metres; None = no per-step cap
FORWARD_CHOICES = (1, 3, 5)                       # 0-based -> human Forward 2/4/6


# --------------------------------------------------------------------------- #
# geometry / correspondence helpers (metres throughout)
# --------------------------------------------------------------------------- #
def resample_arc(points_m, count: int = 256):
    """Resample a polyline to ``count`` points of equal arc length (metres)."""
    pts = np.asarray(points_m, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 2:
        return np.repeat(pts[:1], count, axis=0)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(seg.sum())
    if not np.isfinite(total) or total <= 0:
        return np.repeat(pts[:1], count, axis=0)
    s = np.concatenate([[0.0], np.cumsum(seg)]) / total
    target = np.linspace(0.0, 1.0, count)
    keep = np.concatenate([[True], np.diff(s) > 0])
    return np.stack([np.interp(target, s[keep], pts[keep, 0]),
                     np.interp(target, s[keep], pts[keep, 1])], axis=-1)


def tangents(points_m):
    steps = np.diff(points_m, axis=0)
    norm = np.linalg.norm(steps, axis=1, keepdims=True)
    return steps / np.clip(norm, 1e-12, None)


def correspondence(a_m, b_m, count: int = 256):
    """Same-progress distance + tangent angle between two curves (metres, degrees)."""
    a, b = resample_arc(a_m, count), resample_arc(b_m, count)
    distance = np.linalg.norm(a - b, axis=1)
    ta, tb = tangents(a), tangents(b)
    cos = np.clip((ta * tb).sum(axis=1), -1.0, 1.0)
    angle = np.degrees(np.arccos(cos))
    return {"dist_mean_m": float(distance.mean()), "dist_p95_m": float(
        np.percentile(distance, 95)), "dist_max_m": float(distance.max()),
        "angle_mean_deg": float(angle.mean()), "angle_p95_deg": float(
            np.percentile(angle, 95)), "angle_max_deg": float(angle.max())}


def chain_coverage(points_m, ellipses_m, valid, rho: float) -> float:
    """Fraction of points inside ANY ``rho``-expanded valid ellipse of the chain."""
    pts = np.asarray(points_m, dtype=np.float64).reshape(-1, 2)
    ellipses = np.asarray(ellipses_m, dtype=np.float64)
    mask = np.asarray(valid, dtype=bool)
    if not mask.any() or len(pts) == 0:
        return 0.0
    geo = ellipses[mask]
    theta = 0.5 * np.arctan2(geo[:, 5], geo[:, 4])
    cos, sin = np.cos(theta), np.sin(theta)
    axes = np.clip(geo[:, 2:4] * float(rho), 1e-9, None)
    offset = pts[:, None, :] - geo[None, :, :2]
    zx = cos * offset[..., 0] + sin * offset[..., 1]
    zy = -sin * offset[..., 0] + cos * offset[..., 1]
    gauge = (zx / axes[None, :, 0]) ** 2 + (zy / axes[None, :, 1]) ** 2
    return float((gauge.min(axis=1) <= 1.0).mean())


def union_distance_field(points_m, ellipses_m, valid, rho: float):
    """Distance (m) and nearest-ellipse unit direction of the union, per point.

    Used for the guidance vector-field figure: it is the same nearest-point solve
    the exact Euclidean energy uses, evaluated per ELLIPSE over the whole chain.
    """
    from gp_diffuser.diffusion.ellipse_tube_guidance import (
        ellipse_nearest_point_distance)

    pts = np.asarray(points_m, dtype=np.float64).reshape(-1, 2)
    geo = np.asarray(ellipses_m, dtype=np.float64)[np.asarray(valid, dtype=bool)]
    if len(geo) == 0:
        return np.zeros(len(pts)), np.zeros_like(pts)
    theta = 0.5 * np.arctan2(geo[:, 5], geo[:, 4])
    cos, sin = np.cos(theta), np.sin(theta)
    axes = torch.as_tensor(np.clip(geo[:, 2:4], 1e-9, None))
    centers = geo[:, :2]
    query = torch.as_tensor(pts, dtype=torch.float64)
    offset = query[:, None, :] - torch.as_tensor(centers)[None]
    zx = torch.as_tensor(cos)[None] * offset[..., 0] + torch.as_tensor(sin)[None] * offset[..., 1]
    zy = -torch.as_tensor(sin)[None] * offset[..., 0] + torch.as_tensor(cos)[None] * offset[..., 1]
    z = torch.stack((zx, zy), dim=-1)
    distance, _, _ = ellipse_nearest_point_distance(z, axes.expand(z.shape), rho)
    best = distance.argmin(dim=1)
    nearest = torch.gather(z, 1, best[:, None, None].expand(-1, 1, 2)).squeeze(1)
    grad = nearest / torch.clamp(nearest.norm(dim=-1, keepdim=True), 1e-12, None)
    chosen = torch.gather(distance, 1, best[:, None]).squeeze(1)
    return chosen.numpy(), -grad.numpy()


def ellipse_chain_stats(geometry) -> dict:
    """Validity / gap statistics of one frozen ellipse chain."""
    if geometry is None:
        return {"valid_ellipses": 0, "invalid_ellipses": 0, "gap_pairs": 0,
                "invalid_pairs": 0, "shrunk_ellipses": 0, "tube_samples": 0}
    diagnostics = geometry.get("diagnostics") or []
    first = diagnostics[0] if diagnostics else {}
    valid = np.asarray(geometry["valid"], dtype=bool)
    return {"valid_ellipses": int(valid[0].sum()),
            "invalid_ellipses": int((~valid[0]).sum()),
            "gap_pairs": len(first.get("gap_pair_indices") or []),
            "invalid_pairs": len(first.get("invalid_pair_indices") or []),
            "shrunk_ellipses": int(first.get("shrunk_count", 0) or 0),
            "tube_samples": int(geometry.get("sample_count", 0) or 0)}


# --------------------------------------------------------------------------- #
# one sample x one group
# --------------------------------------------------------------------------- #
def apply_group(sampler, group: dict) -> None:
    """Point the sampler config at this group (method / energy / cap / switches)."""
    guidance = sampler.cfg.setdefault("clean_guidance", {})
    spec = METHODS[group["method"]]
    guidance["method"] = spec["method"]
    guidance["max_delta_m"] = group["max_delta_m"]
    tube = guidance.setdefault("ellipse_tube", {})
    tube["energy"] = spec["energy"] or "softmin"
    tube["diagnostics"] = True
    tube.setdefault("min_coverage", 0.995)


def run_sample(sampler, item, index: int, seed: int, group: dict, transform,
               res_m: float) -> dict:
    """One paired run: frozen geometry, both curves, every metric of the plan."""
    apply_group(sampler, group)
    occupancy = item["occupancy"][None]
    t0 = time.perf_counter()
    out = sampler.sample(
        occupancy, item["sdf"][None], item["start_goal"][None],
        heading=item["heading"][None], heading_valid=item["heading_valid"][None],
        steps=group["steps"], safety_mode="cpcg", seed=seed, return_trace=False,
        clean_guidance=group.get("guidance", True),
        final_projection=group.get("projection", True),
        geometry_forward=group["geometry_forward"])
    elapsed = time.perf_counter() - t0
    if int(out["frames"]["num_forwards"]) != int(group["steps"]):
        raise RuntimeError("expected %d forwards, got %d"
                           % (group["steps"], out["frames"]["num_forwards"]))

    scene_scale = float(transform.scale)
    occ, sdf = item["occupancy"][0].numpy(), item["sdf"][0].numpy()
    pre_m = out["trajectory_pre_qp_m"][0].numpy()
    post_m = out["trajectory_post_qp_m"][0].numpy()
    pre = trajectory_metrics(pre_m, occ, sdf, res_m)
    post = trajectory_metrics(post_m, occ, sdf, res_m)

    geometry = out["ellipse_tube_geometry"]
    chain = ellipse_chain_stats(geometry)
    reference_controls = out.get("ellipse_tube_reference_controls")
    reference_m = reference_curve_m(sampler, reference_controls)
    search_path_m = (None if out["search_path_m"] is None
                     else out["search_path_m"][0].detach().cpu().numpy())
    corr_ref = ({"ref_vs_search_" + k: v for k, v in
                 correspondence(reference_m, search_path_m).items()}
                if (reference_m is not None and search_path_m is not None) else {})
    corr_traj = ({"ref_vs_pred_pre_" + k: v for k, v in
                  correspondence(reference_m, pre_m).items()}
                 if reference_m is not None else {})
    coverage = {}
    if geometry is not None and reference_m is not None:
        for rho in (1.0, 1.5):
            coverage["reference_coverage_rho_%.1f" % rho] = chain_coverage(
                reference_m, geometry["ellipses_m"][0], geometry["valid"][0], rho)
            if search_path_m is not None:
                coverage["search_coverage_rho_%.1f" % rho] = chain_coverage(
                    search_path_m, geometry["ellipses_m"][0], geometry["valid"][0], rho)
            coverage["prediction_coverage_rho_%.1f" % rho] = chain_coverage(
                pre_m, geometry["ellipses_m"][0], geometry["valid"][0], rho)

    guide = out["per_forward_guidance_stats"] or []
    qp = out.get("final_qp") or {}
    per_sample_qp = (qp.get("per_sample") or [{}])[0] if qp else {}
    arc = (out.get("ellipse_tube_arc") or [{}])
    arc = arc[0] if arc else {}
    correction = (out["controls"] - out["controls_unprojected"]).norm(dim=-1)[0]

    def mean_of(key, pred=lambda v: True):
        values = [float(step[key]) for step in guide
                  if step.get(key) is not None and pred(step[key])]
        return None if not values else float(np.mean(values))

    def max_of(key):
        values = [float(step[key]) for step in guide if step.get(key) is not None]
        return None if not values else float(np.max(values))

    row = {
        "stage": group["stage"], "group": group["label"], "method": group["method"],
        "energy": METHODS[group["method"]]["energy"],
        "index": int(index), "seed": int(seed),
        "sample_id": item.get("sample_id", ""), "map_key": item.get("map_key", ""),
        "max_delta_m": (np.nan if group["max_delta_m"] is None
                        else float(group["max_delta_m"])),
        "geometry_forward_0based": int(out["geometry_forward_0based"]),
        "geometry_forward_1based": int(out["geometry_forward_1based"]),
        "geometry_timestep": out["frames"]["geometry_timestep"],
        "geometry_sigma": out["frames"]["geometry_sigma"],
        "projection": bool(group.get("projection", True)),
        "sampler_valid": bool(out["valid"]),
        "search_failed": bool(out["search_failed"][0]),
        "tube_built": bool(out.get("ellipse_tube_built", False)),
        "tube_coverage": float(out["ellipse_tube_coverage_fraction"][0]),
        "tube_coverage_ok": bool(out["ellipse_tube_coverage_ok"][0]),
        "arc_fallback": bool(arc.get("fallback", False)),
        "arc_fallback_reason": arc.get("fallback_reason") or "",
        "arc_raw_max_u_gap": arc.get("raw_max_u_gap"),
        "reference_length_m": arc.get("length"),
        "runtime_s": elapsed,
        "map_encode_s": out["timing"].get("map_encode_s"),
        "safety_total_s": out["timing"].get("safety_total_s"),
        "ellipse_tube_s": out["timing"].get("ellipse_tube_s"),
        "clean_guidance_s": out["timing"].get("clean_guidance_s"),
        "final_projection_s": out["timing"].get("final_projection_s"),
        "guidance_steps": int(out["guidance_steps"]),
        "guidance_energy_before": mean_of("energy_before"),
        "guidance_energy_after": mean_of("energy_after"),
        "guidance_energy_decrease": mean_of("energy_decrease"),
        "grad_norm": mean_of("grad_norm"),
        "grad_nonzero_fraction": mean_of("grad_nonzero_fraction"),
        "raw_delta_max_m": mean_of("raw_delta_max_m"),
        "raw_delta_max_m_peak": max_of("raw_delta_max_m"),
        "applied_delta_max_m": mean_of("applied_delta_max_m"),
        "applied_delta_max_m_peak": max_of("applied_delta_max_m"),
        "clip_scale": mean_of("clip_scale"),
        "backtracking_alpha": mean_of("backtracking_alpha", lambda v: v > 0),
        "backtracking_count": max_of("backtracking_count"),
        "accepted_fraction": mean_of("accepted_fraction"),
        "ellipse_coverage_fraction": mean_of("ellipse_coverage_fraction"),
        "ellipse_uncovered": max_of("ellipse_uncovered_count"),
        "ellipse_ties": max_of("ellipse_nearest_branch_ties"),
        "ellipse_point_excess_max": max_of("ellipse_point_excess_max"),
        "ellipse_violation_fraction": mean_of("ellipse_violation_fraction"),
        "ellipse_mean_violation": mean_of("ellipse_mean_violation"),
        "ellipse_rho_first": (float(guide[0]["ellipse_rho"]) if guide else None),
        "ellipse_rho_last": (float(guide[-1]["ellipse_rho"]) if guide else None),
        "endpoint_error_m": float(out["endpoint_error_scene"]) * scene_scale,
        "heading_error_max_deg": (None if out["heading_error_deg"] is None
                                  else float(out["heading_error_deg"].max())),
        "endpoint_error_m_pre_qp": float(out["endpoint_error_scene_pre_qp"]) * scene_scale,
        "heading_error_max_deg_pre_qp": (None if out["heading_error_deg_pre_qp"] is None
                                         else float(out["heading_error_deg_pre_qp"].max())),
        "qp_status": (out["final_qp_status"][0] if out["final_qp_status"] else "not_run"),
        "qp_solved": bool(out["final_qp_status"]
                          and out["final_qp_status"][0] == "solved"),
        "qp_certified": bool(out["corridor_certified"][0]),
        "qp_iterations": (float(per_sample_qp.get("iterations"))
                          if per_sample_qp.get("iterations") is not None else None),
        "qp_time_s": float(out["final_qp_time_s"]),
        "qp_failure_reason": per_sample_qp.get("failure_reason") or "",
        "qp_max_violation_m": float(out["final_qp_max_violation_scene"]) * scene_scale,
        "qp_control_delta_max_m": float(correction.max()) * scene_scale,
        "qp_control_delta_mean_m": float(correction.mean()) * scene_scale,
        "qp_changed_collision": bool(post["collision_free"]) != bool(pre["collision_free"]),
        **chain, **corr_ref, **corr_traj, **coverage,
    }
    for prefix, metrics in (("pre", pre), ("post", post)):
        row.update({
            "%s_collision_rate" % prefix: metrics["collision_rate"],
            "%s_collision_free" % prefix: bool(metrics["collision_free"]),
            "%s_collision_intervals" % prefix: metrics["collision_intervals"],
            "%s_min_clearance_m" % prefix: metrics["min_clearance_m"],
            "%s_mean_clearance_m" % prefix: metrics["mean_clearance_m"],
            "%s_length_m" % prefix: metrics["length_m"],
            "%s_mean_curvature" % prefix: metrics["mean_curvature"],
            "%s_max_curvature" % prefix: metrics["max_curvature"],
        })
    # success = the whole safety contract, coverage failures excluded
    row["pre_qp_success"] = bool(pre["collision_free"] and row["tube_coverage_ok"]
                                 and not row["search_failed"])
    row["post_qp_success"] = bool(post["collision_free"] and row["tube_coverage_ok"]
                                  and not row["search_failed"])
    forward_rows = [dict(row={k: v for k, v in step.items()
                              if k not in ("accepted_masks", "rejected_masks",
                                           "guidance_applied_masks")},
                         index=int(index), seed=int(seed), stage=group["stage"],
                         group=group["label"], method=group["method"])
                    for step in guide]
    payload = {"row": row, "out": out, "pre_m": pre_m, "post_m": post_m,
               "reference_m": reference_m, "search_path_m": search_path_m,
               "forward_rows": forward_rows}
    return payload


def reference_curve_m(sampler, reference_controls):
    """Metres of the frozen reference control polygon the tube was built from."""
    if reference_controls is None:
        return None
    controls = torch.as_tensor(np.asarray(reference_controls), dtype=torch.float32,
                               device=sampler.device)
    if controls.dim() == 2:
        controls = controls[None]
    curve = sampler._decode(controls).detach().cpu().numpy()[0]
    return sampler.transform.to_meters(curve)


# --------------------------------------------------------------------------- #
# sample selection
# --------------------------------------------------------------------------- #
def pick_indices(dataset, count: int, seed: int = 0):
    """Round-robin over ``map_key`` so a pilot covers as many maps as possible."""
    keys = [(record.get("map_key") or "", position)
            for position, record in enumerate(dataset.records)]
    buckets = {}
    for key, position in keys:
        buckets.setdefault(key, []).append(position)
    rng = np.random.default_rng(seed)
    order = sorted(buckets)
    rng.shuffle(order)
    chosen, round_index = [], 0
    while len(chosen) < min(count, len(keys)):
        added = False
        for key in order:
            if round_index < len(buckets[key]):
                chosen.append(buckets[key][round_index])
                added = True
                if len(chosen) >= count:
                    break
        if not added:
            break
        round_index += 1
    return sorted(chosen)


# --------------------------------------------------------------------------- #
# stage plans
# --------------------------------------------------------------------------- #
def stage_groups(stage: str, selection: dict) -> list:
    """The (label, method, cap, forward, switches) table of one stage."""
    energy = selection.get("energy", "exact_euclidean_union")
    cap = selection.get("max_delta_m", 0.5)
    forward = selection.get("geometry_forward", 1)
    steps = int(selection.get("steps", 12))

    def group(label, method, delta=cap, geom=forward, stage_=stage,
              guidance=True, projection=True):
        return {"label": label, "method": method, "max_delta_m": delta,
                "geometry_forward": geom, "steps": steps, "stage": stage_,
                "guidance": guidance, "projection": projection}

    if stage in ("pilot", "energy_ablation"):
        return [group("E0_CPCG", "cpcg"),
                group("E1_SoftMin", "softmin"),
                group("E2_UnionGauge", "union_gauge"),
                group("E3_ExactEuclidean", "exact_euclidean_union")]
    if stage == "delta_sweep":
        out = []
        for delta in DELTA_CAPS:
            name = "inf" if delta is None else ("%.1f" % delta)
            out.append(group("CPCG_delta_%s" % name, "cpcg", delta))
            out.append(group("%s_delta_%s" % (energy, name), energy, delta))
        for delta in (0.5, None):
            name = "inf" if delta is None else ("%.1f" % delta)
            out.append(group("softmin_delta_%s" % name, "softmin", delta))
        return out
    if stage == "geometry_forward":
        out = []
        for geom in FORWARD_CHOICES:
            out.append(group("%s_forward%d" % (energy, geom + 1), energy, geom=geom))
        out.append(group("CPCG_forward%d" % (1 + 1), "cpcg", geom=1))
        return out
    if stage == "final_paired_test":
        return [group("CPCG", "cpcg"),
                group("SoftMin", "softmin"),
                group("UnionGauge", "union_gauge"),
                group("ExactEuclidean", "exact_euclidean_union")]
    if stage == "layer_ablation":
        # F1 and F2 CANNOT differ in this codebase: the ellipse energy never
        # consults the half-space pack, and the pack is built for the QP no matter
        # which guidance runs.  Both rows are kept so the claim is measured, not
        # asserted (the report checks that they are bit-identical).
        return [group("F0_CPCG_convex_QP", "cpcg"),
                group("F1_Ellipse_convexpack_QP", energy),
                group("F2_Ellipse_noconvex_QP", energy),
                group("F3_Ellipse_noconvex_noQP", energy, projection=False)]
    raise SystemExit("unknown stage %r" % stage)


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
NUMERIC_SKIP = {"index", "seed", "geometry_forward_0based", "geometry_forward_1based",
                "geometry_timestep"}


def _numeric(value):
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float, np.floating, np.integer)):
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return float(value)
    return None


def summarise(rows, key: str, prefix: str) -> dict:
    """mean/median/std/p10/p90 of one numeric column per group."""
    values = [v for v in (_numeric(r.get(key)) for r in rows) if v is not None]
    if not values:
        return {}
    array = np.asarray(values, dtype=np.float64)
    return {"%s_mean" % prefix: float(array.mean()),
            "%s_median" % prefix: float(np.median(array)),
            "%s_std" % prefix: float(array.std()),
            "%s_p10" % prefix: float(np.percentile(array, 10)),
            "%s_p90" % prefix: float(np.percentile(array, 90)),
            "%s_n" % prefix: int(len(array))}


def rate(rows, key: str) -> float:
    values = [float(bool(r.get(key))) for r in rows if r.get(key) is not None]
    return float(np.mean(values)) if values else float("nan")


def aggregate_rows(rows) -> dict:
    """Per-group aggregate block of a stage report."""
    out = {}
    for group in dict.fromkeys(row["group"] for row in rows):
        subset = [row for row in rows if row["group"] == group]
        block = {"n": len(subset),
                 "pre_qp_collision_free_rate": rate(subset, "pre_collision_free"),
                 "post_qp_collision_free_rate": rate(subset, "post_collision_free"),
                 "pre_qp_success_rate": rate(subset, "pre_qp_success"),
                 "post_qp_success_rate": rate(subset, "post_qp_success"),
                 "qp_solved_rate": rate(subset, "qp_solved"),
                 "qp_changed_collision_rate": rate(subset, "qp_changed_collision"),
                 "tube_coverage_ok_rate": rate(subset, "tube_coverage_ok"),
                 "search_failed_rate": rate(subset, "search_failed")}
        for key in ("pre_collision_rate", "post_collision_rate",
                    "pre_collision_intervals", "post_collision_intervals",
                    "pre_min_clearance_m", "post_min_clearance_m",
                    "pre_mean_clearance_m", "post_mean_clearance_m",
                    "pre_length_m", "post_length_m", "pre_mean_curvature",
                    "post_mean_curvature", "pre_max_curvature", "post_max_curvature",
                    "qp_control_delta_max_m", "qp_control_delta_mean_m",
                    "qp_max_violation_m", "raw_delta_max_m", "raw_delta_max_m_peak",
                    "applied_delta_max_m", "applied_delta_max_m_peak", "clip_scale",
                    "grad_norm", "grad_nonzero_fraction", "backtracking_alpha",
                    "backtracking_count", "accepted_fraction", "energy_decrease",
                    "ellipse_violation_fraction", "ellipse_point_excess_max",
                    "ellipse_ties", "ellipse_uncovered", "tube_coverage",
                    "ellipse_coverage_fraction", "runtime_s", "reference_length_m",
                    "arc_raw_max_u_gap", "valid_ellipses", "invalid_ellipses",
                    "gap_pairs", "invalid_pairs", "shrunk_ellipses", "tube_samples",
                    "guidance_energy_before", "guidance_energy_after",
                    "guidance_energy_decrease", "ellipse_mean_violation",
                    "qp_control_delta_mean_m", "qp_iterations",
                    "ref_vs_search_dist_mean_m", "ref_vs_search_dist_p95_m",
                    "ref_vs_search_dist_max_m", "ref_vs_search_angle_mean_deg",
                    "ref_vs_search_angle_p95_deg", "ref_vs_search_angle_max_deg",
                    "ref_vs_pred_pre_dist_mean_m", "ref_vs_pred_pre_dist_p95_m",
                    "ref_vs_pred_pre_dist_max_m", "ref_vs_pred_pre_angle_mean_deg",
                    "reference_coverage_rho_1.0",
                    "reference_coverage_rho_1.5", "search_coverage_rho_1.0",
                    "search_coverage_rho_1.5", "prediction_coverage_rho_1.0",
                    "prediction_coverage_rho_1.5", "qp_time_s",
                    "endpoint_error_m", "heading_error_max_deg"):
            if any(row.get(key) is not None for row in subset):
                block.update(summarise(subset, key, key))
        out[group] = block
    return out


def paired_deltas(rows, baseline: str) -> dict:
    """``group - baseline`` on the paired ``sample_id + seed`` grid."""
    keys = ("pre_collision_rate", "post_collision_rate", "pre_min_clearance_m",
            "post_min_clearance_m", "pre_length_m", "post_length_m",
            "pre_mean_curvature", "post_mean_curvature", "pre_collision_intervals")
    index = {(row["sample_id"], row["seed"], row["group"]): row for row in rows}
    base_keys = [(row["sample_id"], row["seed"]) for row in rows
                 if row["group"] == baseline]
    out = {}
    for group in dict.fromkeys(row["group"] for row in rows):
        if group == baseline:
            continue
        deltas = {k: [] for k in keys}
        pairs = 0
        for sample_id, seed in base_keys:
            other = index.get((sample_id, seed, group))
            reference = index.get((sample_id, seed, baseline))
            if other is None or reference is None:
                continue
            pairs += 1
            for key in keys:
                value = _numeric(other.get(key))
                base = _numeric(reference.get(key))
                if value is not None and base is not None:
                    deltas[key].append(value - base)
        block = {"pairs": pairs}
        for key, values in deltas.items():
            if values:
                array = np.asarray(values, dtype=np.float64)
                block["%s_delta_mean" % key] = float(array.mean())
                block["%s_delta_median" % key] = float(np.median(array))
        block["pre_collision_free_delta_pp"] = 100.0 * (
            rate([r for r in rows if r["group"] == group], "pre_collision_free")
            - rate([r for r in rows if r["group"] == baseline], "pre_collision_free"))
        block["post_collision_free_delta_pp"] = 100.0 * (
            rate([r for r in rows if r["group"] == group], "post_collision_free")
            - rate([r for r in rows if r["group"] == baseline], "post_collision_free"))
        out[group] = block
    return out


def paired_bootstrap(rows, baseline: str, metrics=("pre_collision_rate",
                                                   "pre_min_clearance_m",
                                                   "pre_length_m",
                                                   "pre_mean_curvature"),
                     rounds: int = 2000, seed: int = 0) -> dict:
    """Map-clustered paired bootstrap 95% CI of ``group - baseline`` means.

    Resampling MAPS (not samples) keeps repeated trajectories from the same map
    from pretending to be independent evidence.
    """
    index = {(row["sample_id"], row["seed"], row["group"]): row for row in rows}
    groups = [g for g in dict.fromkeys(row["group"] for row in rows) if g != baseline]
    clusters = {}
    for row in rows:
        if row["group"] != baseline:
            continue
        clusters.setdefault(row.get("map_key") or "", []).append(
            (row["sample_id"], row["seed"]))
    names = sorted(clusters)
    rng = np.random.default_rng(seed)
    out = {"baseline": baseline, "rounds": int(rounds), "clusters": len(names),
           "groups": {}}
    for group in groups:
        block = {}
        for metric in metrics:
            per_cluster = []
            for name in names:
                values = []
                for sample_id, s in clusters[name]:
                    other = index.get((sample_id, s, group))
                    reference = index.get((sample_id, s, baseline))
                    if other is None or reference is None:
                        continue
                    a, b = _numeric(other.get(metric)), _numeric(reference.get(metric))
                    if a is not None and b is not None:
                        values.append(a - b)
                if values:
                    per_cluster.append(np.asarray(values, dtype=np.float64))
            if not per_cluster:
                continue
            observed = float(np.mean(np.concatenate(per_cluster)))
            draws = []
            for _ in range(rounds):
                pick = rng.integers(0, len(per_cluster), len(per_cluster))
                draws.append(float(np.mean(np.concatenate(
                    [per_cluster[i] for i in pick]))))
            draws = np.asarray(draws)
            block[metric] = {"delta_mean": observed,
                             "ci95_low": float(np.percentile(draws, 2.5)),
                             "ci95_high": float(np.percentile(draws, 97.5)),
                             "p_two_sided": float(2 * min((draws <= 0).mean(),
                                                          (draws >= 0).mean()))}
        out["groups"][group] = block
    return out


def write_csv(path: str, rows) -> None:
    rows = list(rows)
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ("" if row.get(key) is None else row.get(key))
                             for key in fields})


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def _figure_geometry(stage_dir, index, payloads, geometry_m, res_m, group_note):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Ellipse

    first = payloads[0]["out"]
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 6.4), layout="constrained")
    ax = axes[0]
    ax.set_title("sample %d - %s" % (index, group_note))
    ax.set_aspect("equal")
    if geometry_m is not None:
        height, width = geometry_m.shape
        ax.imshow(geometry_m, cmap="gray_r", origin="lower",
                  extent=[0, width * res_m, 0, height * res_m])
    if payloads[0].get("search_path_m") is not None:
        path = payloads[0]["search_path_m"]
        ax.plot(path[:, 0], path[:, 1], color="black", lw=1.0, ls=":",
                label="A* search path")
    geometry = first.get("ellipse_tube_geometry")
    if geometry is not None:
        for row, ok in zip(geometry["ellipses_m"][0], geometry["valid"][0]):
            x, y, a, b, cos2, sin2 = row
            ax.add_patch(Ellipse((x, y), 2 * a, 2 * b,
                                 angle=np.degrees(0.5 * np.arctan2(sin2, cos2)),
                                 facecolor="none",
                                 edgecolor=("tab:green" if ok else "tab:red"),
                                 alpha=0.35, lw=0.7))
        centers = geometry["ellipses_m"][0, :, :2]
        ax.plot(centers[:, 0], centers[:, 1], color="tab:green", lw=0.8, alpha=0.7,
                label="ellipse chain")
    if payloads[0].get("reference_m") is not None:
        reference = payloads[0]["reference_m"]
        ax.plot(reference[:, 0], reference[:, 1], color="tab:orange", lw=1.0,
                label="geometry reference curve")
    colours = ("tab:blue", "tab:purple", "tab:brown", "tab:cyan", "tab:olive",
               "tab:pink", "tab:gray", "tab:red", "tab:green", "k")
    for colour, payload in zip(colours, payloads):
        row = payload["row"]
        ax.plot(payload["pre_m"][:, 0], payload["pre_m"][:, 1], color=colour,
                lw=1.4, ls="--", alpha=0.9, label="%s pre-QP" % row["group"])
        ax.plot(payload["post_m"][:, 0], payload["post_m"][:, 1], color=colour,
                lw=1.9, label="%s post-QP" % row["group"])
    ax.legend(fontsize=7, loc="best")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    # zoom on the corridor: the whole 160 m map hides every difference
    curves = [payload[k] for payload in payloads for k in ("pre_m", "post_m")]
    if payloads[0].get("reference_m") is not None:
        curves.append(payloads[0]["reference_m"])
    stacked = np.concatenate([np.asarray(c) for c in curves], axis=0)
    low = stacked.min(axis=0) - 10.0
    high = stacked.max(axis=0) + 10.0
    if geometry_m is not None:
        low = np.maximum(low, 0.0)
        high = np.minimum(high, np.asarray(geometry_m.shape[::-1]) * res_m)
    ax.set_xlim(float(low[0]), float(high[0]))
    ax.set_ylim(float(low[1]), float(high[1]))

    ax = axes[1]
    ax.set_title("per-forward guidance energy (units differ: gauge is "
                 "dimensionless, exact Euclidean is m$^2$)")
    for colour, payload in zip(colours, payloads):
        steps = payload["out"]["per_forward_guidance_stats"] or []
        if not steps:
            continue
        forwards = [step["forward_number_1based"] for step in steps]
        ax.plot(forwards, [step["energy_before"] for step in steps], color=colour,
                marker=".", lw=1.0, label="%s energy" % payload["row"]["group"])
    ax.set_xlabel("forward number (1-based)")
    ax.set_ylabel("guidance energy at the active rho")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    path = os.path.join(stage_dir, "figures", "sample_%04d_geometry.png" % index)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _figure_field(stage_dir, index, payload, geometry_m, res_m):
    """Union distance field + steering arrows at rho = 1.0 (guidance vector field)."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Ellipse

    geometry = payload["out"].get("ellipse_tube_geometry")
    reference = payload.get("reference_m")
    if geometry is None or reference is None:
        return
    low = reference.min(axis=0) - 12.0
    high = reference.max(axis=0) + 12.0
    grid = np.stack(np.meshgrid(np.linspace(low[0], high[0], 46),
                                np.linspace(low[1], high[1], 46)), axis=-1).reshape(-1, 2)
    distance, direction = union_distance_field(
        grid, geometry["ellipses_m"][0], geometry["valid"][0], 1.0)
    fig, ax = plt.subplots(figsize=(8.2, 8.0), layout="constrained")
    if geometry_m is not None:
        height, width = geometry_m.shape
        ax.imshow(geometry_m, cmap="gray_r", origin="lower", alpha=0.45,
                  extent=[0, width * res_m, 0, height * res_m])
    ax.tricontourf(grid[:, 0], grid[:, 1], distance, levels=18, cmap="viridis",
                   alpha=0.55)
    ax.quiver(grid[:, 0], grid[:, 1], direction[:, 0], direction[:, 1],
              color="white", scale=42, width=0.0025)
    for row, ok in zip(geometry["ellipses_m"][0], geometry["valid"][0]):
        x, y, a, b, cos2, sin2 = row
        ax.add_patch(Ellipse((x, y), 2 * a, 2 * b,
                             angle=np.degrees(0.5 * np.arctan2(sin2, cos2)),
                             facecolor="none",
                             edgecolor=("lime" if ok else "red"), lw=0.7, alpha=0.9))
    ax.plot(reference[:, 0], reference[:, 1], color="white", lw=1.1, ls="--")
    ax.plot(payload["pre_m"][:, 0], payload["pre_m"][:, 1], color="tab:orange", lw=1.5)
    ax.plot(payload["post_m"][:, 0], payload["post_m"][:, 1], color="tab:blue", lw=1.8)
    ax.set_title("sample %d - union distance (m) at rho=1 and its -gradient\n"
                 "%s, geometry forward %d (%s)"
                 % (index, payload["row"]["group"],
                    payload["row"]["geometry_forward_1based"],
                    payload["row"]["geometry_timestep"]))
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    path = os.path.join(stage_dir, "figures", "sample_%04d_guidance_field.png" % index)
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# manifest / environment
# --------------------------------------------------------------------------- #
def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True,
                              text=True, check=False).stdout.strip()
    except Exception:
        return ""


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def environment_block(cfg, checkpoint, device, sampler) -> dict:
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "git_status_short": _git("status", "--porcelain").splitlines()[:40],
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": device,
        "device_name": (torch.cuda.get_device_name(0)
                        if device.startswith("cuda") and torch.cuda.is_available()
                        else platform.processor()),
        "train_diffusion_steps": int(cfg["diffusion"]["train_diffusion_steps"]),
        "sampling_steps": int(cfg["sampling"]["steps"]),
        "num_controls": int(cfg["diffusion"]["num_controls"]),
        "ellipse_queries": int(cfg["clean_guidance"]["ellipse_tube"]["num_ellipses"]),
        "safety_tokens": 64,
        "scene_scale": float(sampler.transform.scale),
        "res_m": float(cfg["dataset"]["res_m"]),
        "dense_verify_points": int(cfg["sampling"].get("dense_verify_points", 512)),
        "metric_densification_m": 0.05,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": (sha256(checkpoint) if os.path.isfile(checkpoint) else None),
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = base_parser("ellipse-tube guidance repair experiments (stages A-F)")
    parser.set_defaults(config=os.path.join(
        PROJECT_ROOT, "configs", "ellipse_tube_repair_t12.yaml"))
    parser.add_argument("--stage", action="append", default=None,
                        choices=list(STAGES) + ["all", "reaggregate"])
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--split", default="test")
    parser.add_argument("--indices", default=None,
                        help="comma separated dataset indices (default: stage rule)")
    parser.add_argument("--pilot-size", type=int, default=24)
    parser.add_argument("--max-samples", type=int, default=None,
                        help="cap the number of samples of this run (debug/smoke)")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--out", default=OUT_BASE)
    parser.add_argument("--selection", default=None,
                        help="json with energy/max_delta_m/geometry_forward "
                             "(default: <out>/selection.json)")
    parser.add_argument("--max-figure-samples", type=int, default=4)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--figures-only", action="store_true",
                        help="regenerate the figures of the given stages only "
                             "(re-runs --max-figure-samples samples, never touches "
                             "the CSV/report files)")
    opts = parser.parse_args()

    stages = opts.stage or ["pilot"]
    if "all" in stages:
        stages = list(STAGES)
    root = os.path.join(PROJECT_ROOT, opts.out)
    selection_path = opts.selection or os.path.join(root, "selection.json")
    selection = {}
    if os.path.isfile(selection_path):
        with open(selection_path, "r", encoding="utf-8") as handle:
            selection = json.load(handle)

    if stages == ["reaggregate"]:
        for stage in STAGES:
            reaggregate_stage(stage, root, selection)
        return 0

    cfg = load(opts)
    if int(cfg["diffusion"]["train_diffusion_steps"]) != 12:
        raise SystemExit("this experiment is defined for train_diffusion_steps = 12")
    sampling_steps = int(cfg["sampling"]["steps"])
    if sampling_steps != 12:
        raise SystemExit("this experiment requires sampling.steps = 12")
    if not os.path.isfile(opts.checkpoint):
        raise SystemExit("checkpoint does not exist: %s" % opts.checkpoint)

    seeds = [int(s) for s in str(opts.seeds).split(",") if s.strip()]
    selection.setdefault("steps", sampling_steps)

    pipe = build_pipeline(cfg, device=opts.device, checkpoint=opts.checkpoint)
    sampler = pipe["sampler"]
    transform = pipe["transform"]
    dataset = RealTrajectoryDataset(cfg, opts.split)
    res_m = float(cfg["dataset"]["res_m"])

    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "config_resolved.yaml"), "w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, allow_unicode=True, sort_keys=True)
    env = environment_block(cfg, opts.checkpoint, opts.device, sampler)
    with open(os.path.join(root, "checkpoint_info.json"), "w", encoding="utf-8") as handle:
        json.dump({"checkpoint": env["checkpoint"],
                   "sha256": env["checkpoint_sha256"],
                   "bytes": os.path.getsize(opts.checkpoint)}, handle, indent=2)

    if opts.indices:
        indices = [int(part) for part in str(opts.indices).split(",") if part.strip()]
    elif "final_paired_test" in stages or "layer_ablation" in stages:
        indices = list(range(len(dataset)))
    else:
        indices = pick_indices(dataset, opts.pilot_size)
    if opts.max_samples:
        indices = indices[:int(opts.max_samples)]
    records = [dataset.records[i] for i in indices]
    print("stage(s): %s | samples: %d | unique maps: %d | seeds: %s | steps: %d"
          % (",".join(stages), len(indices),
             len({r.get("map_key") for r in records}), seeds, sampling_steps),
          flush=True)

    manifest = {"stages": stages, "env": env, "split": opts.split,
                "sample_indices": indices,
                "sample_ids": [r.get("sample_id") for r in records],
                "map_keys": [r.get("map_key") for r in records],
                "unique_maps": len({r.get("map_key") for r in records}),
                "seeds": seeds, "selection": selection,
                "groups": {stage: stage_groups(stage, selection) for stage in stages},
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(os.path.join(root, "experiment_manifest.json"), "w",
              encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)

    for stage in stages:
        run_stage(stage, sampler, dataset, indices, seeds, opts, root, transform,
                  res_m, selection, records, figures_only=opts.figures_only)
        if opts.figures_only:
            continue
        manifest["groups"][stage] = stage_groups(stage, selection)
        manifest["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(os.path.join(root, "experiment_manifest.json"), "w",
                  encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, ensure_ascii=False)
    return 0


def run_stage(stage, sampler, dataset, indices, seeds, opts, root, transform, res_m,
              selection, records, figures_only=False) -> None:
    groups = stage_groups(stage, selection)
    stage_dir = os.path.join(root, stage)
    os.makedirs(stage_dir, exist_ok=True)
    if figures_only:
        indices = indices[:max(int(opts.max_figure_samples), 1)]
        seeds = seeds[:1]
        print("== stage %s: figures only, %d samples"
              % (stage, len(indices)), flush=True)
    else:
        print("== stage %s: %d groups x %d samples x %d seeds"
              % (stage, len(groups), len(indices), len(seeds)), flush=True)

    rows, forward_rows, paired = [], [], []
    same_geometry_forward = len({group["geometry_forward"] for group in groups}) == 1
    done = set()
    per_sample_path = os.path.join(stage_dir, "per_sample.csv")
    if os.path.isfile(per_sample_path) and not figures_only:
        with open(per_sample_path, "r", encoding="utf-8") as handle:
            rows = [coerce_csv_row(row) for row in csv.DictReader(handle)]
        done = {(int(row["index"]), int(row["seed"]), row["group"]) for row in rows}
        print("  resuming: %d rows already on disk" % len(rows), flush=True)
    forward_path = os.path.join(stage_dir, "per_forward.csv")
    if os.path.isfile(forward_path):
        with open(forward_path, "r", encoding="utf-8") as handle:
            forward_rows = [coerce_csv_row(row) for row in csv.DictReader(handle)]
    figures_done = 0
    started = time.perf_counter()
    for position, index in enumerate(indices):
        item = dataset[index]
        item = dict(item)
        item["sample_id"] = dataset.records[index].get("sample_id")
        item["map_key"] = dataset.records[index].get("map_key")
        payloads = []
        for seed_index, seed in enumerate(seeds):
            seed_payloads = []
            for group in groups:
                if (int(index), int(seed), group["label"]) in done:
                    continue
                payload = run_sample(sampler, item, index, seed, group, transform,
                                     res_m)
                rows.append(payload["row"])
                forward_rows.extend(payload["forward_rows"])
                seed_payloads.append(payload)
                row = payload["row"]
                print("  [%3d/%3d] idx=%d seed=%d %-26s pre=%s(%.3f) post=%s(%.3f) "
                      "cov=%.3f raw/app=%.2f/%.2f qp=%s %.2fs"
                      % (position + 1, len(indices), index, seed, row["group"],
                         "Y" if row["pre_collision_free"] else "n",
                         row["pre_collision_rate"],
                         "Y" if row["post_collision_free"] else "n",
                         row["post_collision_rate"], row["tube_coverage"],
                         row["raw_delta_max_m"] or 0.0,
                         row["applied_delta_max_m"] or 0.0, row["qp_status"],
                         row["runtime_s"]), flush=True)
            # every method must have guided the SAME frozen ellipse chain: the
            # geometry comes from the same noise seed and the same model forward.
            # (The geometry_forward stage deliberately varies the forward, so the
            # chains legitimately differ there.)
            reference = seed_payloads[0]["out"].get("ellipse_tube_geometry")
            if reference is not None and same_geometry_forward:
                for payload in seed_payloads[1:]:
                    other = payload["out"].get("ellipse_tube_geometry")
                    if other is None:
                        continue
                    if not np.array_equal(reference["ellipses_m"], other["ellipses_m"]):
                        raise RuntimeError(
                            "sample %d seed %d: the ellipse chain differs across "
                            "methods - the guidance comparison would be confounded"
                            % (index, seed))
            if seed_index == 0:
                payloads = seed_payloads
        if (payloads and not opts.no_figures
                and figures_done < opts.max_figure_samples):
            geometry_m = (None if item["occupancy"] is None
                          else item["occupancy"][0].numpy())
            try:
                _figure_geometry(stage_dir, index, payloads, geometry_m, res_m, stage)
                _figure_field(stage_dir, index, payloads[0], geometry_m, res_m)
                figures_done += 1
            except Exception as error:                       # figures are optional
                print("  (figure skipped: %s)" % error, flush=True)
        if (position + 1) % 10 == 0 and not figures_only:
            write_csv(os.path.join(stage_dir, "per_sample.csv"), rows)
            write_csv(os.path.join(stage_dir, "per_forward.csv"), forward_rows)

    if figures_only:
        return
    write_csv(os.path.join(stage_dir, "per_sample.csv"), rows)
    write_csv(os.path.join(stage_dir, "per_forward.csv"), forward_rows)
    report = {
        "stage": stage, "samples": len(indices), "unique_maps": len(
            {r.get("map_key") for r in records}),
        "seeds": seeds, "groups": [group["label"] for group in groups],
        "group_specs": groups, "selection": selection,
        "elapsed_s": time.perf_counter() - started,
        "aggregate": aggregate_rows(rows),
        "baseline_group": baseline_of(stage, groups),
        "paired_vs_baseline": paired_deltas(rows, baseline_of(stage, groups)),
        "paired_bootstrap": paired_bootstrap(
            rows, baseline_of(stage, groups),
            rounds=int(selection.get("bootstrap_rounds", 2000)),
            seed=int(seeds[0])),
        "denoising_steps": sampling_steps_of(groups),
    }
    if stage in ("final_paired_test", "layer_ablation"):
        report["paired_bootstrap_vs_cpcg"] = report["paired_bootstrap"]
    with open(os.path.join(stage_dir, "report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=float, ensure_ascii=False)
    with open(os.path.join(stage_dir, "paired_bootstrap.json"), "w",
              encoding="utf-8") as handle:
        json.dump(report["paired_bootstrap"], handle, indent=2, default=float)
    _print_summary(stage, report)
    _write_stage_markdown(stage_dir, report)


def sampling_steps_of(groups) -> int:
    return int(groups[0]["steps"]) if groups else 0


def coerce_csv_row(row: dict) -> dict:
    """CSV text -> the python types the aggregates expect."""
    out = {}
    for key, value in row.items():
        if value == "" or value is None:
            out[key] = None
        elif value in ("True", "False"):
            out[key] = value == "True"
        else:
            try:
                out[key] = float(value)
            except ValueError:
                out[key] = value
    return out


def reaggregate_stage(stage, root, selection) -> None:
    """Rebuild report.json/report.md from an existing per_sample.csv (no inference)."""
    stage_dir = os.path.join(root, stage)
    per_sample = os.path.join(stage_dir, "per_sample.csv")
    if not os.path.isfile(per_sample):
        print("  (%s has no per_sample.csv; skipped)" % stage, flush=True)
        return
    with open(per_sample, "r", encoding="utf-8") as handle:
        rows = [coerce_csv_row(row) for row in csv.DictReader(handle)]
    groups = stage_groups(stage, selection)
    seeds = sorted({int(row["seed"]) for row in rows})
    started = time.perf_counter()
    report = {
        "stage": stage, "samples": len({int(row["index"]) for row in rows}),
        "unique_maps": len({row.get("map_key") for row in rows}),
        "seeds": seeds, "groups": [group["label"] for group in groups],
        "group_specs": groups, "selection": selection,
        "elapsed_s": None, "reaggregated": True,
        "aggregate": aggregate_rows(rows),
        "baseline_group": baseline_of(stage, groups),
        "paired_vs_baseline": paired_deltas(rows, baseline_of(stage, groups)),
        "paired_bootstrap": paired_bootstrap(
            rows, baseline_of(stage, groups),
            rounds=int(selection.get("bootstrap_rounds", 2000)),
            seed=int(seeds[0]) if seeds else 0),
        "denoising_steps": sampling_steps_of(groups),
    }
    if stage in ("final_paired_test", "layer_ablation"):
        report["paired_bootstrap_vs_cpcg"] = report["paired_bootstrap"]
    with open(os.path.join(stage_dir, "report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=float, ensure_ascii=False)
    with open(os.path.join(stage_dir, "paired_bootstrap.json"), "w",
              encoding="utf-8") as handle:
        json.dump(report["paired_bootstrap"], handle, indent=2, default=float)
    _print_summary(stage, report)
    _write_stage_markdown(stage_dir, report)
    print("  reaggregated %s in %.1fs" % (stage, time.perf_counter() - started),
          flush=True)


def baseline_of(stage: str, groups) -> str:
    """The paired reference row of a stage (always the existing CPCG baseline)."""
    labels = [group["label"] for group in groups]
    for candidate in ("E0_CPCG", "CPCG", "F0_CPCG_convex_QP", "CPCG_delta_0.5",
                      "CPCG_forward2"):
        if candidate in labels:
            return candidate
    return labels[0]


def _print_summary(stage, report) -> None:
    print("-- %s summary (pre-QP is the primary criterion)" % stage, flush=True)
    for name, block in report["aggregate"].items():
        print("   %-26s n=%d pre_free=%.3f post_free=%.3f pre_coll=%.4f "
              "pre_minclr=%.3f length=%.1f curv=%.4f appl=%.2f cov=%.3f"
              % (name, block["n"], block["pre_qp_collision_free_rate"],
                 block["post_qp_collision_free_rate"],
                 block.get("pre_collision_rate_mean", float("nan")),
                 block.get("pre_min_clearance_m_mean", float("nan")),
                 block.get("pre_length_m_mean", float("nan")),
                 block.get("pre_mean_curvature_mean", float("nan")),
                 block.get("applied_delta_max_m_mean", float("nan")),
                 block.get("tube_coverage_mean", float("nan"))), flush=True)


def _write_stage_markdown(stage_dir, report) -> None:
    lines = ["# Stage %s" % report["stage"], "",
             "- samples: %d (unique maps %d), seeds %s"
             % (report["samples"], report["unique_maps"], report["seeds"]),
             "- groups: %s" % ", ".join(report["groups"]),
             "- elapsed: %.1f s" % (report["elapsed_s"] or 0.0), "",
             "## Aggregate (QP pre vs post)", "",
             "| group | n | pre free | post free | pre coll | post coll | pre minclr (m) "
             "| pre length (m) | pre curv | QP corr max (m) | coverage |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, block in report["aggregate"].items():
        lines.append("| %s | %d | %.3f | %.3f | %.4f | %.4f | %.3f | %.1f | %.4f "
                     "| %.3f | %.3f |"
                     % (name, block["n"], block["pre_qp_collision_free_rate"],
                        block["post_qp_collision_free_rate"],
                        block.get("pre_collision_rate_mean", float("nan")),
                        block.get("post_collision_rate_mean", float("nan")),
                        block.get("pre_min_clearance_m_mean", float("nan")),
                        block.get("pre_length_m_mean", float("nan")),
                        block.get("pre_mean_curvature_mean", float("nan")),
                        block.get("qp_control_delta_max_m_mean", float("nan")),
                        block.get("tube_coverage_mean", float("nan"))))
    with open(os.path.join(stage_dir, "report.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
