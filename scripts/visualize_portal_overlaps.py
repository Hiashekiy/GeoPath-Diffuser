"""Visualise ONLY the Portal overlaps: O_i = C_i ∩ C_{i+1} and their MVIE E_i.

    python scripts/visualize_portal_overlaps.py --config configs/portal_latent_v1.yaml \
        --split val --num 6 --device cuda \
        --guide-checkpoint outputs/checkpoints/portal_stageA1/stageA1_final.pt

Each panel shows, per sample:

  * the occupancy map, heavily faded (context only)
  * every adjacent intersection ``O_i`` of the ordered convex cells, filled with a
    ``viridis`` ramp in PROGRESS ORDER (dark -> light along the route)
  * the maximum-volume inscribed ellipse ``E_i = {c_i + B_i u : ||u|| <= 1}`` of
    that intersection (dark outline), its centre, and every 8th index label
  * the title reports the intersection-area statistics and the median semi-axis,
    which is exactly the quantity that drives the polyline jaggedness
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bootstrap import PROJECT_ROOT, base_parser, load  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from gp_diffuser.diffusion.branch_a_guidance import extract_guide_trajectory  # noqa: E402
from gp_diffuser.factory import build_pipeline  # noqa: E402
from gp_diffuser.models.boundary import BoundaryDecoder  # noqa: E402
from gp_diffuser.safety.portal_geometry import region_intersection  # noqa: E402
from gp_diffuser.training.portal_cache import (build_portal_geometry,  # noqa: E402
                                               load_portal_cache)
from gp_diffuser.training.portal_dataset import PortalCacheDataset  # noqa: E402


def matrix_outline(center, matrix, count: int = 128):
    t = np.linspace(0.0, 2.0 * np.pi, count)
    unit = np.stack([np.cos(t), np.sin(t)], axis=-1)
    return center[None, :] + unit @ np.asarray(matrix).T


def main() -> int:
    parser = base_parser("visualise Portal overlaps and their MVIE ellipses")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--num", type=int, default=6)
    parser.add_argument("--indices", default=None,
                        help="comma separated dataset indices")
    parser.add_argument("--guide-checkpoint", default=None)
    parser.add_argument("--num-portals", type=int, default=None)
    parser.add_argument("--columns", type=int, default=3)
    parser.add_argument("--every", type=int, default=8,
                        help="label every N-th Portal index")
    parser.add_argument("--out", default=None)
    opts = parser.parse_args()

    cfg = load(opts)
    cache = load_portal_cache(cfg, opts.split)
    if cache is None:
        print("no usable Portal cache for split %r" % opts.split)
        return 2
    dataset = PortalCacheDataset(cache, num_portals=opts.num_portals)
    wanted = [int(v) for v in opts.indices.split(",")] if opts.indices else None
    picks = []
    for item_pos in range(len(dataset)):
        cache_index = dataset.sample_index(item_pos)
        if wanted is not None:
            if int(cache["dataset_index"][cache_index]) not in wanted:
                continue
        picks.append(item_pos)
        if wanted is None and len(picks) >= opts.num:
            break
    if not picks:
        print("no sample matched")
        return 2

    pipe = build_pipeline(cfg, device=opts.device, checkpoint=opts.guide_checkpoint)
    guide_model = pipe["model"].eval()
    guide_encoder = pipe["map_condition_encoder"].eval()
    boundary = BoundaryDecoder().to(opts.device)
    transform = pipe["transform"]
    num_ellipses = int((cfg.get("portal") or {}).get("num_ellipses", 64))

    from gp_diffuser.training.real_dataset import RealTrajectoryDataset
    scenes = RealTrajectoryDataset(cfg, opts.split, limit=None)

    columns = max(1, int(opts.columns))
    rows_count = int(np.ceil(len(picks) / columns))
    figure, axes = plt.subplots(rows_count, columns,
                                figsize=(6.2 * columns, 5.6 * rows_count),
                                squeeze=False)
    summaries = []
    for slot, item_pos in enumerate(picks):
        item = dataset[item_pos]
        cache_index = dataset.sample_index(item_pos)
        dataset_index = int(cache["dataset_index"][cache_index])
        scene = scenes.raw_scene(dataset_index)
        occupancy = torch.as_tensor(np.asarray(scene["occupancy"], dtype=np.float32),
                                    device=opts.device)
        sdf = torch.as_tensor(np.asarray(scene["sdf"], dtype=np.float32),
                              device=opts.device)
        guide = extract_guide_trajectory(
            guide_model, pipe["codec"], pipe["schedule"], pipe["map_encoder"],
            guide_encoder, boundary,
            occupancy=occupancy.reshape(1, 1, *occupancy.shape[-2:]),
            sdf=sdf.reshape(1, 1, *sdf.shape[-2:]),
            start_goal=item["start_goal"].to(opts.device)[None],
            heading=item["heading"].to(opts.device)[None],
            heading_valid=item["heading_valid"].to(opts.device)[None],
            steps=cfg["portal"]["guide"]["steps"],
            timestep=cfg["portal"]["guide"]["timestep"],
            seed=int((cfg["portal"]["guide"] or {}).get("seed") or 0),
            device=opts.device)
        geometry = build_portal_geometry(guide["curve_scene"][0], occupancy, sdf,
                                         pipe["safety_generator"], transform, cfg,
                                         num_ellipses)
        ax = axes[slot // columns][slot % columns]
        ax.imshow(np.asarray(scene["occupancy"]).squeeze(), cmap="Greys",
                  extent=(-1, 1, 1, -1), alpha=0.16)
        if geometry["status"] is not None or geometry["portal"] is None:
            ax.set_title("#%d geometry INVALID: %s" % (dataset_index,
                                                       geometry["status"]),
                         fontsize=8)
            ax.set_xlim(-1, 1)
            ax.set_ylim(1, -1)
            summaries.append({"dataset_index": dataset_index,
                              "status": geometry["status"]})
            continue

        regions = geometry["regions"]
        portals = geometry["portal"]
        count = len(regions) - 1
        cmap = plt.get_cmap("viridis")
        areas = []
        for i in range(count):
            inter = region_intersection(regions[i]["A"], regions[i]["b"],
                                        regions[i + 1]["A"], regions[i + 1]["b"])
            areas.append(float(inter["area"]))
            if not inter["valid"]:
                continue
            poly = inter["vertices"]
            colour = cmap(i / max(1, count - 1))
            ax.fill(poly[:, 0], poly[:, 1], color=colour, alpha=0.32, lw=0)
            ax.plot(np.r_[poly[:, 0], poly[0, 0]], np.r_[poly[:, 1], poly[0, 1]],
                    "-", color=colour, lw=0.5, alpha=0.9)
        for i in range(portals.num_portals):
            outline = matrix_outline(portals.centers[i], portals.matrices[i])
            ax.plot(outline[:, 0], outline[:, 1], "-", color="black", lw=0.7,
                    alpha=0.75)
            ax.plot(*portals.centers[i], ".", color="black", ms=1.6)
            if opts.every and i % int(opts.every) == 0:
                ax.annotate(str(i), portals.centers[i], fontsize=5.0,
                            color="darkred", ha="center", va="center")
        semi = np.linalg.svd(portals.matrices, compute_uv=False)
        title = ("#%d  cells=%d  N=%d  inter area median %.3f min %.3f  "
                 "semi-axis median %.3f"
                 % (dataset_index, len(regions), portals.num_portals,
                    float(np.median(areas)), float(np.min(areas)),
                    float(np.median(semi))))
        ax.set_title(title, fontsize=7.6)
        points = np.concatenate([portals.centers,
                                 np.concatenate([np.asarray(r["A"]) for r in regions])
                                 .reshape(-1, 2)], axis=0)
        lo, hi = points.min(axis=0), points.max(axis=0)
        pad = 0.06 * float(max(hi - lo).max()) + 0.02
        ax.set_xlim(max(-1.02, lo[0] - pad), min(1.02, hi[0] + pad))
        ax.set_ylim(min(1.02, hi[1] + pad), max(-1.02, lo[1] - pad))
        ax.set_aspect("equal", adjustable="box")
        summaries.append({
            "dataset_index": dataset_index,
            "cells": int(len(regions)),
            "num_portals": int(portals.num_portals),
            "intersection_area_median": float(np.median(areas)),
            "intersection_area_min": float(np.min(areas)),
            "mvie_semi_axis_median": float(np.median(semi)),
            "semi_axis_major_median": float(np.median(semi)),
            "max_mvie_residual": float(np.max(portals.residuals)),
        })

    for slot in range(len(picks), rows_count * columns):
        axes[slot // columns][slot % columns].axis("off")
    figure.tight_layout()
    out_dir = os.path.join(PROJECT_ROOT, (cfg.get("evaluation") or {}).get(
        "figure_dir", "outputs/figures"))
    os.makedirs(out_dir, exist_ok=True)
    out_path = opts.out or os.path.join(out_dir, "portal_overlaps_%s.png" % opts.split)
    figure.savefig(out_path, dpi=150)
    plt.close(figure)
    print(json.dumps({"figure": out_path, "samples": summaries}, indent=2,
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
