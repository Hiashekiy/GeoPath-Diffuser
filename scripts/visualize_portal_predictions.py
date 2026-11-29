"""Visualise the two-stage PREDICTIONS: PathSafe ellipses + Portal ellipses + path.

    python scripts/visualize_portal_predictions.py --config configs/portal_latent_v1.yaml \
        --split val --num 6 --device cuda \
        --guide-checkpoint outputs/checkpoints/portal_stageA1/stageA1_final.pt \
        --checkpoint outputs/checkpoints/portal_branchB/portal_branchB_final.pt

For every sample one panel shows, in the same scene frame:

  * occupancy (background) · GT path (blue dashed) · start/goal (green triangle /
    red inverted triangle)
  * branch A guide ``P_guide`` at ``t_g`` (magenta)
  * **PathSafe predicted ellipses** ``(c_i, log a, log b, theta)`` (thin cyan)
  * ordered convex cells (grey dotted) and their adjacent intersections (yellow)
  * **Portal MVIE ellipses** ``E_i = {c_i + B_i u}`` (green)
  * **branch B prediction**: Portal points (red dots) and the final polyline
    ``[S, p_1..p_N, G]`` (red), with the certificate verdict in the title

Everything is produced by the PRODUCTION builders, so the picture is the same
object the cache/training/evaluation paths use.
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
from gp_diffuser.diffusion.portal_sampler import PortalSampler  # noqa: E402
from gp_diffuser.factory import build_pipeline  # noqa: E402
from gp_diffuser.models.boundary import BoundaryDecoder  # noqa: E402
from gp_diffuser.safety.portal_geometry import (ellipse_containment,  # noqa: E402
                                                extract_gt_portal_labels,
                                                path_safety_certificate)
from gp_diffuser.safety.convex_region import halfspaces_to_vertices  # noqa: E402
from gp_diffuser.training.portal_cache import build_portal_geometry  # noqa: E402
from gp_diffuser.training.portal_dataset import PortalCacheDataset  # noqa: E402
from gp_diffuser.training.portal_cache import load_portal_cache  # noqa: E402
from train_portal_latent import build_portal_model, build_portal_schedule  # noqa: E402


def ellipse_outline(center, semi_a, semi_b, theta, count: int = 96):
    t = np.linspace(0.0, 2.0 * np.pi, count)
    unit = np.stack([semi_a * np.cos(t), semi_b * np.sin(t)], axis=-1)
    rot = np.array([[np.cos(theta), -np.sin(theta)],
                    [np.sin(theta), np.cos(theta)]])
    return center[None, :] + unit @ rot.T


def matrix_outline(center, matrix, count: int = 96):
    t = np.linspace(0.0, 2.0 * np.pi, count)
    unit = np.stack([np.cos(t), np.sin(t)], axis=-1)
    return center[None, :] + unit @ np.asarray(matrix).T


def path_metrics(path: np.ndarray) -> dict:
    vectors = np.diff(path, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    directions = vectors / np.maximum(lengths[:, None], 1e-9)
    dots = np.clip((directions[:-1] * directions[1:]).sum(axis=1), -1.0, 1.0)
    turns = np.degrees(np.arccos(dots))
    return {"length": float(lengths.sum()),
            "turn_mean_deg": float(turns.mean()) if turns.size else 0.0}


def draw(ax, sample, geometry, prediction, gt_path, labels, certificate, title,
         guide_path=None):
    occ = np.asarray(sample["occupancy"]).squeeze()
    ax.imshow(occ, cmap="Greys", extent=(-1, 1, 1, -1), alpha=0.45)
    ax.plot(gt_path[:, 0], gt_path[:, 1], "b--", lw=1.1, label="GT path")

    # PathSafe predicted ellipses (the network output, not the MVIE)
    centers = np.asarray(geometry["centers_scene"], dtype=np.float64)
    shape4 = np.asarray(geometry["shape4_scene"], dtype=np.float64).reshape(-1, 4)
    for center, s4 in zip(centers, shape4):
        outline = ellipse_outline(center, np.exp(s4[0]), np.exp(s4[1]),
                                 0.5 * np.arctan2(s4[3], s4[2]))
        ax.plot(outline[:, 0], outline[:, 1], "-", color="tab:cyan", lw=0.45,
                alpha=0.30)

    # ordered convex cells + intersections
    for region in geometry["regions"]:
        polygon = halfspaces_to_vertices(region["A"], region["b"])
        if polygon is not None:
            ax.plot(np.r_[polygon[:, 0], polygon[0, 0]],
                    np.r_[polygon[:, 1], polygon[0, 1]], ":", color="0.45", lw=0.45)
    for i in range(len(geometry["regions"]) - 1):
        left, right = geometry["regions"][i], geometry["regions"][i + 1]
        from gp_diffuser.safety.portal_geometry import region_intersection
        inter = region_intersection(left["A"], left["b"], right["A"], right["b"])
        if inter["valid"]:
            poly = inter["vertices"]
            ax.fill(poly[:, 0], poly[:, 1], color="gold", alpha=0.22, lw=0)

    portals = geometry["portal"]
    if portals is not None and portals.valid:
        for center, matrix in zip(portals.centers, portals.matrices):
            outline = matrix_outline(center, matrix)
            ax.plot(outline[:, 0], outline[:, 1], "-", color="green", lw=0.75,
                    alpha=0.75)
        ax.plot(portals.centers[:, 0], portals.centers[:, 1], ".", color="darkgreen",
                ms=1.8)

    if labels is not None and labels.get("valid"):
        ax.plot(labels["xy"][:, 0], labels["xy"][:, 1], "ko", ms=2.6,
                label="GT Portal")

    path = prediction["path"]
    ax.plot(path[:, 0], path[:, 1], "-", color="tab:red", lw=1.4,
            label="branch B path")
    ax.plot(prediction["points"][:, 0], prediction["points"][:, 1], "o",
            color="tab:red", ms=2.6, label="branch B Portal")

    start, goal = sample["start_goal"]
    ax.plot(*start, "^", color="green", ms=10, label="start")
    ax.plot(*goal, "v", color="red", ms=10, label="goal")

    # zoom to everything the sample actually uses (guide, GT, portals, prediction)
    stack = [gt_path, prediction["path"], np.asarray(centers)]
    if guide_path is not None:
        stack.append(guide_path)
    allpts = np.concatenate(stack, axis=0)
    lo = allpts.min(axis=0)
    hi = allpts.max(axis=0)
    pad = 0.10 * float(max(hi - lo).max()) + 0.02
    ax.set_xlim(max(-1.02, lo[0] - pad), min(1.02, hi[0] + pad))
    ax.set_ylim(min(1.02, hi[1] + pad), max(-1.02, lo[1] - pad))
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontsize=8.5)
    ax.legend(fontsize=6.0, loc="lower right", framealpha=0.75, handlelength=1.2)


def main() -> int:
    parser = base_parser("visualise Portal predictions (ellipses + path)")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--num", type=int, default=6, help="how many valid samples")
    parser.add_argument("--indices", default=None,
                        help="comma separated dataset indices (overrides --num)")
    parser.add_argument("--checkpoint", default=None, help="branch B checkpoint")
    parser.add_argument("--guide-checkpoint", default=None,
                        help="frozen branch A checkpoint")
    parser.add_argument("--num-portals", type=int, default=None)
    parser.add_argument("--columns", type=int, default=3)
    parser.add_argument("--out", default=None)
    opts = parser.parse_args()

    cfg = load(opts)
    cache = load_portal_cache(cfg, opts.split)
    if cache is None:
        print("no usable Portal cache for split %r" % opts.split)
        return 2
    dataset = PortalCacheDataset(cache, num_portals=opts.num_portals)
    wanted = ([int(v) for v in opts.indices.split(",")] if opts.indices
              else None)
    rows = []
    for item_pos in range(len(dataset)):
        dataset_index = int(dataset.sample_index(item_pos))
        if wanted is not None:
            if int(cache["dataset_index"][dataset_index]) not in wanted:
                continue
        rows.append(item_pos)
        if wanted is None and len(rows) >= opts.num:
            break
    if not rows:
        print("no sample matched")
        return 2

    pipe = build_pipeline(cfg, device=opts.device, checkpoint=opts.guide_checkpoint)
    guide_model = pipe["model"].eval()
    guide_encoder = pipe["map_condition_encoder"].eval()
    boundary = BoundaryDecoder().to(opts.device)
    transform = pipe["transform"]
    num_ellipses = int((cfg.get("portal") or {}).get("num_ellipses", 64))

    portal_model = build_portal_model(cfg)
    if opts.checkpoint:
        payload = torch.load(opts.checkpoint, map_location="cpu", weights_only=False)
        portal_model.load_state_dict(payload["model"])
        print("branch B checkpoint:", opts.checkpoint)
    else:
        print("[warn] no branch-B checkpoint: plotting the untrained model")
    portal_model.to(opts.device).eval()
    sampler = PortalSampler(portal_model, build_portal_schedule(cfg),
                            device=opts.device, cfg=cfg)

    from gp_diffuser.training.real_dataset import RealTrajectoryDataset
    scenes = RealTrajectoryDataset(cfg, opts.split, limit=None)

    columns = max(1, int(opts.columns))
    rows_count = int(np.ceil(len(rows) / columns))
    figure, axes = plt.subplots(rows_count, columns,
                                figsize=(6.4 * columns, 6.0 * rows_count),
                                squeeze=False)
    summaries = []
    for slot, item_pos in enumerate(rows):
        item = dataset[item_pos]
        cache_index = dataset.sample_index(item_pos)
        dataset_index = int(cache["dataset_index"][cache_index])
        scene = scenes.raw_scene(dataset_index)
        occupancy = torch.as_tensor(np.asarray(scene["occupancy"], dtype=np.float32),
                                    device=opts.device)
        sdf = torch.as_tensor(np.asarray(scene["sdf"], dtype=np.float32),
                              device=opts.device)
        gt_path = np.asarray(transform.to_scene(scene["gt_path_m"]), dtype=np.float64)
        occ4 = occupancy.reshape(1, 1, *occupancy.shape[-2:])
        sdf4 = sdf.reshape(1, 1, *sdf.shape[-2:])
        guide = extract_guide_trajectory(
            guide_model, pipe["codec"], pipe["schedule"], pipe["map_encoder"],
            guide_encoder, boundary, occupancy=occ4, sdf=sdf4,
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
        if geometry["status"] is not None or geometry["portal"] is None:
            ax.imshow(np.asarray(scene["occupancy"]), cmap="Greys",
                      extent=(-1, 1, 1, -1), alpha=0.45)
            ax.plot(gt_path[:, 0], gt_path[:, 1], "b--", lw=1.0)
            ax.set_title("geometry INVALID: %s" % geometry["status"], fontsize=8)
            ax.set_xlim(-1, 1)
            ax.set_ylim(1, -1)
            summaries.append({"dataset_index": dataset_index,
                              "status": geometry["status"]})
            continue

        portals = geometry["portal"]
        labels = extract_gt_portal_labels(gt_path, portals)
        out = sampler.sample(
            torch.as_tensor(portals.centers, dtype=torch.float32)[None].to(opts.device),
            torch.as_tensor(portals.matrices, dtype=torch.float32)[None].to(opts.device),
            torch.as_tensor(portals.features, dtype=torch.float32)[None].to(opts.device),
            item["start_goal"].to(opts.device)[None],
            heading=item["heading"].to(opts.device)[None],
            heading_valid=item["heading_valid"].to(opts.device)[None],
            seed=0, regions=[geometry["regions"]])
        certificate = out["certificates"][0]
        prediction = {"path": out["path"][0].detach().cpu().numpy(),
                      "points": out["points"][0].detach().cpu().numpy()}
        metrics = path_metrics(prediction["path"])
        gt_metrics = path_metrics(gt_path)
        guide_path = guide["curve_scene"][0].detach().cpu().numpy()
        ax.plot(guide_path[:, 0], guide_path[:, 1], "-", color="magenta", lw=1.1,
                alpha=0.9, label="P_guide (branch A)")
        draw(ax, {"occupancy": np.asarray(scene["occupancy"]),
                  "start_goal": np.asarray(item["start_goal"])},
             geometry, prediction, gt_path, labels, certificate,
             "#%d  N=%d  cert=%s  turn=%.0f°  L=%.2f (GT %.2f)  "
             "|c| %.2f  median semi-axis %.3f"
             % (dataset_index, portals.num_portals,
                "PASS" if certificate["ok"] else "FAIL",
                metrics["turn_mean_deg"], metrics["length"], gt_metrics["length"],
                float(np.linalg.norm(portals.centers, axis=1).mean()),
                float(np.median(np.linalg.svd(portals.matrices,
                                              compute_uv=False)))),
             guide_path=guide_path)
        inside = np.array([
            bool(ellipse_containment(portals.centers[i], portals.matrices[i],
                                     prediction["points"][i][None], tol=1e-6)[0])
            for i in range(portals.num_portals)])
        summaries.append({
            "dataset_index": dataset_index,
            "num_portals": int(portals.num_portals),
            "certificate_ok": bool(certificate["ok"]),
            "certificate_worst_violation_scene": float(certificate["worst_violation_scene"]),
            "portal_inside_ellipse_rate": float(np.mean(inside)),
            "gt_label_coverage": float(labels.get("coverage", 0.0)),
            "turn_mean_deg": metrics["turn_mean_deg"],
            "path_length": metrics["length"],
            "gt_path_length": gt_metrics["length"],
        })

    for slot in range(len(rows), rows_count * columns):
        axes[slot // columns][slot % columns].axis("off")
    figure.tight_layout()
    out_dir = os.path.join(PROJECT_ROOT, (cfg.get("evaluation") or {}).get(
        "figure_dir", "outputs/figures"))
    os.makedirs(out_dir, exist_ok=True)
    out_path = opts.out or os.path.join(out_dir, "portal_predictions_%s.png"
                                        % opts.split)
    figure.savefig(out_path, dpi=150)
    plt.close(figure)
    print(json.dumps({"figure": out_path, "samples": summaries}, indent=2,
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
