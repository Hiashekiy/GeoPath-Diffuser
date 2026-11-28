"""Audit Portal geometry quality and the §13.2 edge-case battery.

    python scripts/audit_portal_geometry.py --config configs/portal_latent_v1.yaml \
        --split train

Two independent sections:

1. **Cache audit** - status counts, GT Portal coverage, MVIE residuals,
   intersection areas and the number of Portals per sample of an existing cache.
   Low coverage / low retention is the documented STOP condition (spec §6.3).
2. **Edge-case battery** - the geometric unit checks the spec requires
   (positive area, edge contact, point contact, disjoint, degenerate, MVIE
   failure, support residual, GT monotone ordering, endpoint membership).
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bootstrap import PROJECT_ROOT, base_parser, load  # noqa: E402

import numpy as np  # noqa: E402

from gp_diffuser.safety.portal_geometry import (build_portal_set,  # noqa: E402
                                                ellipse_inside_halfspaces,
                                                extract_gt_portal_labels,
                                                region_intersection,
                                                solve_mvie)
from gp_diffuser.training.portal_cache import load_portal_cache  # noqa: E402


def box(cx: float, cy: float, half: float):
    A = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    return A, np.array([cx + half, -cx + half, cy + half, -cy + half])


def edge_case_battery() -> dict:
    results = {}

    A_a, b_a = box(0.0, 0.0, 0.2)
    A_b, b_b = box(0.1, 0.0, 0.2)
    inter = region_intersection(A_a, b_a, A_b, b_b)
    results["positive_area"] = {"valid": bool(inter["valid"]),
                                "area": float(inter["area"])}

    A_c, b_c = box(-0.2, 0.0, 0.2)
    A_d, b_d = box(0.2, 0.0, 0.2)
    contact = region_intersection(A_c, b_c, A_d, b_d)
    results["edge_contact_rejected"] = not bool(contact["valid"])

    A_e, b_e = box(-0.2, -0.2, 0.2)
    A_f, b_f = box(0.2, 0.2, 0.2)
    point = region_intersection(A_e, b_e, A_f, b_f)
    results["point_contact_rejected"] = not bool(point["valid"])

    A_g, b_g = box(-0.5, 0.0, 0.1)
    A_h, b_h = box(0.5, 0.0, 0.1)
    disjoint = region_intersection(A_g, b_g, A_h, b_h)
    results["disjoint_rejected"] = not bool(disjoint["valid"])

    degenerate = region_intersection(np.eye(2), np.ones(2), np.eye(2), np.ones(2))
    results["degenerate_rejected"] = not bool(degenerate["valid"])

    mvie = solve_mvie(*box(0.0, 0.0, 0.3), margin=1.0e-3, tol=1.0e-4)
    results["mvie_ok"] = bool(mvie["ok"])
    if mvie["ok"]:
        residual = ellipse_inside_halfspaces(mvie["center"], mvie["matrix"],
                                            *box(0.0, 0.0, 0.3))
        results["mvie_support_residual"] = float(residual)
        results["mvie_axes"] = np.sqrt(np.linalg.eigvalsh(mvie["matrix"])).tolist()

    failure = solve_mvie(np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([0.1, 0.1]))
    results["mvie_failure_reported"] = not bool(failure["ok"])

    regions = []
    for i in range(5):
        cy = -0.24 + 0.12 * i
        A, b = box(0.0, cy, 0.10)
        regions.append({"A": A, "b": b, "anchor": i / 4.0, "index": i})
    portals = build_portal_set(regions)
    results["portal_count_is_k_minus_1"] = bool(
        portals.valid and portals.num_portals == len(regions) - 1)
    gt = np.stack([np.zeros(200), np.linspace(-0.34, 0.34, 200)], axis=-1)
    labels = extract_gt_portal_labels(gt, portals)
    results["gt_labels_monotone"] = bool(
        labels["valid"] and np.all(np.diff(labels["progress"]) > 0))
    results["gt_coverage_unit_test"] = float(labels["coverage"])
    return results


def cache_audit(cfg: dict, split: str) -> dict:
    cache = load_portal_cache(cfg, split)
    if cache is None:
        return {"error": "no cache for split %r - run scripts/build_portal_cache.py"
                         % split}
    valid = np.asarray(cache["valid"], dtype=bool)
    status = np.asarray(cache["status"])
    values, counts = np.unique(status, return_counts=True)
    metrics = {
        "samples": int(len(valid)),
        "valid": int(valid.sum()),
        "retention": float(valid.mean()) if len(valid) else 0.0,
        "status_counts": {str(v): int(c) for v, c in zip(values, counts)},
    }
    if valid.any():
        counts_portal = np.asarray(cache["num_portals"])[valid]
        metrics.update({
            "num_portals_mode": int(np.bincount(counts_portal).argmax()),
            "num_portals_min": int(counts_portal.min()),
            "num_portals_max": int(counts_portal.max()),
            "gt_coverage_mean": float(np.asarray(cache["gt_portal_coverage"])[valid].mean()),
            "gt_coverage_min": float(np.asarray(cache["gt_portal_coverage"])[valid].min()),
            "max_mvie_residual": float(np.asarray(cache["max_mvie_residual"])[valid].max()),
            "intersection_area_median": float(
                np.median(np.asarray(cache["intersection_area"])[valid])),
            "start_residual_max": float(
                np.asarray(cache["start_residual_scene"])[valid].max()),
            "goal_residual_max": float(
                np.asarray(cache["goal_residual_scene"])[valid].max()),
            "guide_timing_s_mean": float(
                np.asarray(cache["guide_timing_s"])[valid].mean()),
        })
        u_norm = np.linalg.norm(np.asarray(cache["portal_u_gt"]), axis=-1)
        u_norm = u_norm[valid & (np.asarray(cache["num_portals"]) > 0)]
        metrics["gt_latent_norm_max"] = float(u_norm.max()) if u_norm.size else 0.0
    return metrics


def main() -> int:
    parser = base_parser("audit Portal geometry")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    opts = parser.parse_args()
    cfg = load(opts)

    report = {"edge_cases": edge_case_battery(),
              "cache": cache_audit(cfg, opts.split)}
    print(json.dumps(report, indent=2, ensure_ascii=False))

    out_dir = os.path.join(PROJECT_ROOT, (cfg.get("evaluation") or {}).get(
        "report_dir", "outputs/reports"))
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "portal_geometry_audit_%s.json" % opts.split)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    cache = report["cache"]
    if "retention" in cache and (cache["retention"] < 0.5
                                 or cache.get("gt_coverage_mean", 0.0) < 0.9):
        print("\n[STOP] retention %.3f / GT coverage %.3f are below the acceptance "
              "threshold (spec §6.3, §14 Stage 3): do NOT train branch B yet."
              % (cache["retention"], cache.get("gt_coverage_mean", 0.0)))
    print("report:", os.path.relpath(path, PROJECT_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
