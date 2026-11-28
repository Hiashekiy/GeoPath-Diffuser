"""Evaluate the two-stage pipeline (Stage D, spec §13.3 / §13.4).

    python scripts/evaluate_portal_latent.py --config configs/portal_latent_v1.yaml \
        --split test --checkpoint outputs/checkpoints/portal_final.pt --limit 32

Reported for every sample (and averaged):

* Portal latent x0 error and physical Portal point error
* path length difference, mean / max turn angle, mean / max curvature
* Portal containment rate (``||u|| <= 1``) after projection
* geometric certificate pass rate over the segments of the decoded polyline
* independent occupancy collision rate of the final path (512-point sweep)
* inference time
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bootstrap import PROJECT_ROOT, base_parser, load  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from gp_diffuser.diffusion.portal_sampler import PortalSampler  # noqa: E402
from gp_diffuser.training.portal_cache import load_portal_cache  # noqa: E402
from gp_diffuser.training.portal_dataset import PortalCacheDataset  # noqa: E402
from train_portal_latent import build_portal_model, build_portal_schedule  # noqa: E402


def path_metrics(path: np.ndarray) -> dict:
    vectors = np.diff(path, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    directions = vectors / np.maximum(lengths[:, None], 1e-9)
    if len(directions) > 1:
        dots = np.clip((directions[:-1] * directions[1:]).sum(axis=1), -1.0, 1.0)
        turns = np.arccos(dots)
        spacing = 0.5 * (lengths[:-1] + lengths[1:])
        curvature = 2.0 * np.sin(0.5 * turns) / np.maximum(spacing, 1e-9)
    else:
        turns = np.zeros(0)
        curvature = np.zeros(0)
    return {"length": float(lengths.sum()),
            "turn_mean_deg": float(np.degrees(turns).mean()) if turns.size else 0.0,
            "turn_max_deg": float(np.degrees(turns).max()) if turns.size else 0.0,
            "curvature_mean": float(curvature.mean()) if curvature.size else 0.0,
            "curvature_max": float(curvature.max()) if curvature.size else 0.0}


def occupancy_collision_rate(occupancy: torch.Tensor, path: np.ndarray,
                             samples: int = 512) -> float:
    """Independent collision check of a polyline against the occupancy grid."""
    import torch.nn.functional as F

    segments = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segments)])
    total = float(cumulative[-1])
    if total <= 1e-12:
        return 0.0
    target = np.linspace(0.0, total, int(samples))
    points = np.stack([np.interp(target, cumulative, path[:, 0]),
                       np.interp(target, cumulative, path[:, 1])], axis=-1)
    grid = torch.as_tensor(points, dtype=torch.float32).reshape(1, -1, 1, 2)
    maps = occupancy.reshape(1, 1, *occupancy.shape[-2:]).float()
    values = F.grid_sample(maps, grid, mode="bilinear", padding_mode="zeros",
                           align_corners=False)[0, 0, :, 0].numpy()
    outside = (np.abs(points) > 1.0).any(axis=1)
    return float(((values > 0.5) | outside).mean())


def main() -> int:
    parser = base_parser("evaluate branch B + the geometric certificate")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num-portals", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dataset", default="real", choices=["real", "synthetic"],
                        help="only used for the independent occupancy collision check")
    opts = parser.parse_args()

    cfg = load(opts)
    cache = load_portal_cache(cfg, opts.split)
    if cache is None:
        print("no usable Portal cache for split %r" % opts.split)
        return 2
    dataset = PortalCacheDataset(cache, num_portals=opts.num_portals)
    print("portal dataset: %s" % json.dumps(dataset.summary(), ensure_ascii=False))

    model = build_portal_model(cfg)
    schedule = build_portal_schedule(cfg)
    if opts.checkpoint:
        payload = torch.load(opts.checkpoint, map_location="cpu", weights_only=False)
        version = payload.get("architecture_version")
        if version != model.architecture_version:
            print("checkpoint architecture %r != %r: refusing to load"
                  % (version, model.architecture_version))
            return 2
        model.load_state_dict(payload["model"])
        print("checkpoint:", opts.checkpoint)
    else:
        print("[warn] no checkpoint: evaluating an untrained branch B")
    model.to(opts.device).eval()
    sampler = PortalSampler(model, schedule, device=opts.device, cfg=cfg)

    scenes = None
    if opts.dataset == "real":
        from gp_diffuser.training.real_dataset import RealTrajectoryDataset
        scenes = RealTrajectoryDataset(cfg, opts.split, limit=None)

    rows = []
    limit = len(dataset) if opts.limit is None else min(int(opts.limit), len(dataset))
    for i in range(limit):
        item = dataset[i]
        index = dataset.sample_index(i)
        out = sampler.sample(
            item["centers"][None], item["matrices"][None], item["features"][None],
            item["start_goal"][None], heading=item["heading"][None],
            heading_valid=item["heading_valid"][None], seed=opts.seed,
            regions=[dataset.regions(index)])
        certificate = out["certificates"][0]
        path = out["path"][0].detach().cpu().numpy()
        predicted_points = out["points"][0]
        gt_points = item["gt_points"].to(predicted_points.device)
        gt_latents = item["latents_gt"].to(predicted_points.device)
        metrics = path_metrics(path)
        row = {
            "index": int(index),
            "portal_x0_mse": float(((out["latents"][0] - gt_latents) ** 2)
                                   .mean()),
            "portal_point_error_scene": float(torch.linalg.norm(
                predicted_points - gt_points, dim=-1).mean()),
            "portal_containment_rate": float(
                (torch.linalg.norm(out["latents"][0], dim=-1) <= 1.0).float().mean()),
            "certificate_ok": bool(certificate["ok"]),
            "certificate_worst_violation_scene": float(
                certificate["worst_violation_scene"]),
            "path_length": metrics["length"],
            "turn_mean_deg": metrics["turn_mean_deg"],
            "turn_max_deg": metrics["turn_max_deg"],
            "curvature_mean": metrics["curvature_mean"],
            "curvature_max": metrics["curvature_max"],
            "inference_s": float(out["timing_s"]),
        }
        if scenes is not None:
            scene = scenes.raw_scene(int(cache["dataset_index"][index]))
            occupancy = torch.as_tensor(np.asarray(scene["occupancy"],
                                                   dtype=np.float32))
            row["occupancy_collision_rate"] = occupancy_collision_rate(occupancy,
                                                                      path)
            gt_scene = np.asarray(scenes[int(
                cache["dataset_index"][index])]["path_gt_scene"], dtype=np.float64)
            row["path_length_diff"] = metrics["length"] - path_metrics(gt_scene)["length"]
        rows.append(row)

    keys = [k for k in rows[0] if k != "index"] if rows else []
    mean = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    report = {"split": opts.split, "samples": len(rows),
              "checkpoint": opts.checkpoint, "num_portals": dataset.num_portals,
              "mean": mean, "rows": rows}
    print(json.dumps({"mean": {k: round(v, 6) for k, v in mean.items()}},
                     indent=2))
    rate = mean.get("certificate_ok", 0.0)
    print("[acceptance] geometric certificate pass rate %.3f (target 1.000)"
          % rate)

    report_dir = os.path.join(PROJECT_ROOT, (cfg.get("evaluation") or {}).get(
        "report_dir", "outputs/reports"))
    os.makedirs(report_dir, exist_ok=True)
    path = os.path.join(report_dir, "portal_eval_%s.json" % opts.split)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print("report:", os.path.relpath(path, PROJECT_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
