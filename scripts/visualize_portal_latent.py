"""Visualise the two-stage pipeline output for one sample (spec §13.4).

    python scripts/visualize_portal_latent.py --config configs/portal_latent_v1.yaml \
        --split train --index 0 --checkpoint outputs/checkpoints/portal_final.pt

Produces one figure with the nine panels the spec asks for:

1. map + start/goal + GT
2. branch A intermediate x0 guide trajectory
3. the ordered convex cells
4. adjacent intersections
5. Portal MVIE ellipses
6. GT Portal labels
7. branch B sampled Portal points
8. the final polyline
9. the per-segment certificate result (printed, and the failing segments marked)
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

from gp_diffuser.diffusion.portal_sampler import PortalSampler  # noqa: E402
from gp_diffuser.safety.portal_geometry import (region_intersection,  # noqa: E402
                                                ellipse_feature)
from gp_diffuser.training.portal_cache import load_portal_cache  # noqa: E402
from gp_diffuser.training.portal_dataset import PortalCacheDataset  # noqa: E402
from train_portal_latent import build_portal_model, build_portal_schedule  # noqa: E402


def _ellipse_points(center, matrix, count: int = 72):
    angles = np.linspace(0.0, 2.0 * np.pi, count)
    unit = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    return center[None, :] + unit @ matrix.T


def main() -> int:
    parser = base_parser("visualise one Portal sample")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--index", type=int, default=0, help="dataset item index")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--num-portals", type=int, default=None)
    parser.add_argument("--out", default=None)
    opts = parser.parse_args()

    cfg = load(opts)
    cache = load_portal_cache(cfg, opts.split)
    if cache is None:
        print("no usable Portal cache for split %r" % opts.split)
        return 2
    dataset = PortalCacheDataset(cache, num_portals=opts.num_portals)
    position = int(opts.index)
    item = dataset[position]
    index = dataset.sample_index(position)

    model = build_portal_model(cfg)
    schedule = build_portal_schedule(cfg)
    if opts.checkpoint:
        payload = torch.load(opts.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"])
    model.to(opts.device).eval()
    sampler = PortalSampler(model, schedule, device=opts.device, cfg=cfg)
    regions = dataset.regions(index)
    out = sampler.sample(item["centers"][None], item["matrices"][None],
                         item["features"][None], item["start_goal"][None],
                         heading=item["heading"][None],
                         heading_valid=item["heading_valid"][None], seed=0,
                         regions=[regions])
    certificate = out["certificates"][0]

    occupancy = None
    gt_path = None
    try:
        from gp_diffuser.training.real_dataset import RealTrajectoryDataset
        scenes = RealTrajectoryDataset(cfg, opts.split, limit=None)
        scene = scenes.raw_scene(int(cache["dataset_index"][index]))
        occupancy = np.asarray(scene["occupancy"], dtype=np.float32)
        gt_path = np.asarray(scenes[int(cache["dataset_index"][index])][
            "path_gt_scene"], dtype=np.float64)
    except Exception as error:  # noqa: BLE001 - the figure works without the map
        print("[warn] no map for the background: %s" % error)

    figure, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.reshape(-1)
    start_goal = np.asarray(item["start_goal"])

    def _base(ax, title):
        if occupancy is not None:
            ax.imshow(occupancy, cmap="Greys", extent=(-1, 1, 1, -1), alpha=0.55)
            ax.set_xlim(-1, 1)
            ax.set_ylim(1, -1)
        if gt_path is not None:
            ax.plot(gt_path[:, 0], gt_path[:, 1], "b--", lw=1.0, label="GT")
        ax.plot(*start_goal[0], "g^", ms=8, label="start")
        ax.plot(*start_goal[1], "rv", ms=8, label="goal")
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal", adjustable="datalim")

    # 1 + 2: the guide trajectory (branch A x0 at t_g) is what built the geometry
    guide = np.asarray(cache["guide_path_scene"][index], dtype=np.float64)
    used = int(cache["num_cells"][index])
    _base(axes[0], "1+2  map, GT and branch A guide (t_g=%d)"
          % int(cache["guide_timestep"][index]))
    axes[0].plot(guide[:, 0], guide[:, 1], "m-", lw=1.4, label="P_guide")
    axes[0].legend(fontsize=7, loc="best")

    # 3: ordered convex cells
    _base(axes[1], "3  ordered convex cells (%d)" % used)
    for region in regions:
        A = np.asarray(region["A"])
        b = np.asarray(region["b"])
        from gp_diffuser.safety.convex_region import halfspaces_to_vertices
        polygon = halfspaces_to_vertices(A, b)
        if polygon is not None:
            axes[1].plot(np.r_[polygon[:, 0], polygon[0, 0]],
                         np.r_[polygon[:, 1], polygon[0, 1]], "c-", lw=0.5)

    # 4: intersections
    _base(axes[2], "4  adjacent intersections")
    for i in range(len(regions) - 1):
        inter = region_intersection(regions[i]["A"], regions[i]["b"],
                                    regions[i + 1]["A"], regions[i + 1]["b"])
        if inter["valid"]:
            polygon = inter["vertices"]
            axes[2].fill(np.r_[polygon[:, 0]], np.r_[polygon[:, 1]], alpha=0.30)

    # 5: Portal MVIE ellipses
    centers = np.asarray(item["centers"], dtype=np.float64)
    matrices = np.asarray(item["matrices"], dtype=np.float64)
    _base(axes[3], "5  Portal MVIE ellipses (%d)" % len(centers))
    for i in range(len(centers)):
        points = _ellipse_points(centers[i], matrices[i])
        axes[3].plot(points[:, 0], points[:, 1], "g-", lw=0.8)
    axes[3].plot(centers[:, 0], centers[:, 1], "g.", ms=2)

    # 6: GT Portal labels
    gt_points = np.asarray(item["gt_points"], dtype=np.float64)
    _base(axes[4], "6  GT Portal labels")
    axes[4].plot(gt_points[:, 0], gt_points[:, 1], "ko", ms=3)

    # 7 + 8: branch B Portal points and the final polyline
    path = out["path"][0].detach().cpu().numpy()
    _base(axes[5], "7+8  branch B Portal points and final path\n"
                   "certificate %s" % ("PASS" if certificate["ok"] else "FAIL"))
    axes[5].plot(path[:, 0], path[:, 1], "r-", lw=1.2)
    axes[5].plot(out["points"][0].detach().cpu().numpy()[:, 0],
                 out["points"][0].detach().cpu().numpy()[:, 1], "ro", ms=3)
    for segment in certificate["per_segment"]:
        if not segment["ok"]:
            k = int(segment["segment"])
            axes[5].plot(path[k:k + 2, 0], path[k:k + 2, 1], "k-", lw=3)

    figure.tight_layout()
    out_dir = os.path.join(PROJECT_ROOT, (cfg.get("evaluation") or {}).get(
        "figure_dir", "outputs/figures"))
    os.makedirs(out_dir, exist_ok=True)
    path_out = opts.out or os.path.join(out_dir, "portal_sample_%s_%03d.png"
                                        % (opts.split, position))
    figure.savefig(path_out, dpi=140)
    plt.close(figure)
    print(json.dumps({"figure": path_out,
                      "certificate": {k: certificate[k] for k in
                                      ("ok", "segments", "worst_violation_scene")},
                      "per_segment_failures": [s for s in certificate["per_segment"]
                                               if not s["ok"]][:5],
                      "num_portals": int(len(centers)),
                      "feature_example": ellipse_feature(centers[0],
                                                         matrices[0]).tolist()},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
