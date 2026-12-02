"""Zero-shot test of the installed pathsafe-ellipse package on ``data/160m-k4p-c32q64``.

Uses the package's own adapter for that root (``ellipsenet.data.external160m``) and
its own exact (blocked-grid) verification, so nothing about the geometry is
re-implemented here:

    occupancy [N,256,256] (160 m, 0.625 m/cell)
      -> optional re-inflation (the root's map was eroded by 4 cells = 2.5 m)
      -> SDF + 16 LiDAR rays on the PDG-Focal reference path (128 points)
      -> PSENet(argmax ray) -> one ellipse per station
      -> exact_trajectory() -> per-station collision / continuity / crowding

Caveats that must travel with the numbers (also stated by the package):

* the stored map is **eroded**, so ``--re-inflate-m 0`` is optimistic; pass
  ``--re-inflate-m 1.1`` (label pipeline's robot radius 0.8 m + margin 0.3 m) for
  the honest variant;
* that root's own ellipse labels are a different family (semi-major ~18 m, cap
  20 m) against this checkpoint's 6 m cap: this is a generalisation test, and the
  figure shows both families so the gap is visible.

Usage::

    python scripts/demo_ellipse_160m.py --split val --n 100 --re-inflate-m 1.1
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bootstrap import PROJECT_ROOT, base_parser  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ellipsenet import assets  # noqa: E402
from ellipsenet.data.external160m import SCENE_M, build_sample, norm_to_m  # noqa: E402
from ellipsenet.evaluation.metrics import exact_trajectory, quantiles  # noqa: E402
from ellipsenet.models.psenet import PSENet, count_parameters  # noqa: E402


def ellipse_xy(c, a, b, theta, n: int = 72):
    t = np.linspace(0.0, 2.0 * np.pi, n)
    local = np.stack([a * np.cos(t), b * np.sin(t)], axis=-1)
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    return c[None, :] + local @ R.T


def load_model(device: str, cfg_path: str = ""):
    path = str(assets.default_checkpoint())
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = json.loads(json.dumps(ck["cfg"]))          # the checkpoint's own training cfg
    if cfg_path:
        import yaml
        with open(cfg_path, encoding="utf-8") as fh:
            override = yaml.safe_load(fh)
        for section, values in override.items():
            if isinstance(values, dict):
                cfg.setdefault(section, {}).update(values)
    net = PSENet(cfg).to(device)
    net.load_state_dict(ck["model"])
    net.eval()
    return net, cfg, path, ck


def run(device: str, root: str, split: str, n: int, stride: int, re_inflate_m: float,
        lidar_max_m: float, fig_samples: int, out_path: str) -> dict:
    net, cfg, ckpt_path, ck = load_model(device)
    folder = os.path.join(root, split)
    occ_all = np.load(os.path.join(folder, "occupancy.npy"), mmap_mode="r")
    path_norm = np.load(os.path.join(folder, "pdg_path_points.npy"))
    shape4_gt = np.load(os.path.join(folder, "ellipse_shape4_gt_q64.npy"))
    valid_gt = np.load(os.path.join(folder, "shape_valid_q64.npy"))
    n_split, H, W = occ_all.shape
    res = SCENE_M / float(W)
    scene_scale = SCENE_M / 2.0                       # normalised [-1,1] <-> ±80 m
    rays = int(cfg["data"]["lidar_rays"])
    rho_max = float(cfg.get("label", {}).get("rho_max", 0.85))
    idx = (np.arange(n_split) if n <= 0
           else np.linspace(0, n_split - 1, min(int(n), n_split)).astype(int))

    rows, draws = [], []
    with torch.no_grad():
        for c, i in enumerate(idx):
            batch, blocked = build_sample(occ_all[i], path_norm[i], res, rays,
                                          lidar_max_m, re_inflate_m, stride)
            batch = {k: v.to(device) for k, v in batch.items()}
            out = net(batch, tau=1.0)
            dec = net.decode_argmax(out)
            center = dec["center"][0].float().cpu().numpy()
            a = dec["a"][0].float().cpu().numpy()
            b = dec["b"][0].float().cpu().numpy()
            theta = dec["theta"][0].float().cpu().numpy()
            row = exact_trajectory(center, a, b, theta, blocked.astype(np.uint8), res,
                                   rho_max=rho_max)
            row["center_offset_m"] = np.linalg.norm(center - batch["path_xy"][0]
                                                    .cpu().numpy(), axis=-1)
            row["prob"] = dec["prob"][0].float().cpu().numpy()
            row["center"] = center
            row["a"], row["b"], row["theta"] = a, b, theta
            row["blocked"] = blocked
            row["index"] = int(i)
            rows.append(row)
            if (c + 1) % 25 == 0:
                print("  %d/%d" % (c + 1, len(idx)), flush=True)

    def cat(key):
        return np.concatenate([np.asarray(r[key]).reshape(-1) for r in rows])

    safe = cat("safe").astype(bool)
    min_q = cat("min_quadratic")
    pair_ok = cat("pair_ok").astype(bool)
    crowd = cat("pair_crowd")
    border = cat("border").astype(bool)
    area = np.concatenate([np.pi * r["a"] * r["b"] for r in rows])
    offset = cat("center_offset_m")
    corridor = np.asarray([bool(r["safe"].all() and (len(r["pair_ok"]) == 0
                                                   or r["pair_ok"].all())) for r in rows])
    gt_axes = np.exp(np.asarray([shape4_gt[r["index"], :, :2] for r in rows]))
    gt_ok = np.asarray([valid_gt[r["index"]].astype(bool) for r in rows])
    gt_area = np.concatenate([(np.pi * ax[:, 0] * ax[:, 1] * scene_scale ** 2)[ok]
                              for ax, ok in zip(gt_axes, gt_ok)])

    summary = {
        "root": os.path.abspath(root), "split": split, "checkpoint": ckpt_path,
        "checkpoint_params": count_parameters(net),
        "n_trajectories": len(rows), "n_stations": int(safe.size),
        "resolution_m": res, "re_inflate_m": float(re_inflate_m),
        "station_stride": int(stride), "lidar_max_m": float(lidar_max_m),
        "exact_safe_rate": float(safe.mean()),
        "exact_collision_rate": float(1.0 - safe.mean()),
        "corridor_success_rate": float(corridor.mean()),
        "continuity_pair_rate": float(pair_ok.mean()),
        "border_violation_rate": float(border.mean()),
        "centre_off_path_m": quantiles(offset),
        "adjacent_crowd_mean": float(crowd.mean()),
        "adjacent_crowd_gt_half_rate": float((crowd > 0.5).mean()),
        "pred_area_m2": quantiles(area),
        "label_area_m2": quantiles(gt_area),
        "pred_to_label_area_p50": float(np.median(area) / np.median(gt_area))
        if gt_area.size else None,
        "exact_min_quadratic": quantiles(min_q, "minq_"),
    }

    # ---- figure: a few samples spread over the split --------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    picks = np.linspace(0, len(rows) - 1, min(int(fig_samples), len(rows))).astype(int)
    cols = 2 if len(picks) > 1 else 1
    nrows = int(np.ceil(len(picks) / cols))
    fig, axes = plt.subplots(nrows, cols, figsize=(7.2 * cols, 6.4 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, k in zip(axes, picks):
        r = rows[k]
        i = r["index"]
        blocked = r["blocked"]
        path_m = norm_to_m(path_norm[i])
        gt_centres = norm_to_m(path_norm[i])[np.linspace(0, path_norm[i].shape[0] - 1,
                                                        shape4_gt.shape[1]).astype(int)]
        ax.imshow(blocked, origin="lower", cmap="Greys", alpha=0.6,
                  extent=[0.0, SCENE_M, 0.0, SCENE_M], interpolation="nearest")
        for c, ax_xy, ok in zip(gt_centres, gt_axes[k], valid_gt[i]):
            if not ok:
                continue
            out_xy = ellipse_xy(c, ax_xy[0] * scene_scale, ax_xy[1] * scene_scale, 0.0)
            ax.plot(out_xy[:, 0], out_xy[:, 1], color="#e8850c", lw=0.9,
                    ls=(0, (4, 2)), alpha=0.9, zorder=3)
        for j in range(len(r["a"])):
            out_xy = ellipse_xy(r["center"][j], r["a"][j], r["b"][j], r["theta"][j])
            color = "#1f5fd0" if r["safe"][j] else "#d02020"
            ax.plot(out_xy[:, 0], out_xy[:, 1], color=color, lw=1.2, alpha=0.95, zorder=4)
        ax.plot(path_m[:, 0], path_m[:, 1], "-", color="#00a06a", lw=1.6, zorder=5)
        ax.plot(r["center"][:, 0], r["center"][:, 1], "+", color="#1f5fd0", ms=4,
                mew=1.0, zorder=6)
        pad = 15.0
        ax.set_xlim(max(0.0, path_m[:, 0].min() - pad), min(SCENE_M, path_m[:, 0].max() + pad))
        ax.set_ylim(max(0.0, path_m[:, 1].min() - pad), min(SCENE_M, path_m[:, 1].max() + pad))
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]", fontsize=8)
        ax.set_ylabel("y [m]", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_title("sample %d | stations %d | exact collision %.1f%% | area p50 %.1f m2"
                     % (i, len(r["a"]), 100.0 * (1.0 - r["safe"].mean()),
                        float(np.median(np.pi * r["a"] * r["b"]))), fontsize=9)
    for ax in axes[len(picks):]:
        ax.axis("off")
    handles = [
        plt.Line2D([], [], color="#1f5fd0", lw=1.3, label="predicted ellipse (safe)"),
        plt.Line2D([], [], color="#d02020", lw=1.3, label="predicted ellipse (collision)"),
        plt.Line2D([], [], color="#e8850c", lw=1.0, ls=(0, (4, 2)),
                   label="dataset label (~18 m family)"),
        plt.Line2D([], [], color="#00a06a", lw=1.6, label="PDG-Focal reference path"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle("pathsafe-ellipse 3.0.0 zero-shot on data/160m-k4p-c32q64 (%s, %d traj, "
                 "re-inflate %.1f m)" % (split, len(rows), re_inflate_m), fontsize=11)
    fig.tight_layout(rect=(0, 0.045, 1, 0.96))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    summary["figure"] = os.path.abspath(out_path)
    return summary


def main() -> int:
    parser = base_parser("zero-shot ellipse test on the 160 m CARLA root")
    parser.add_argument("--root", default=os.path.join(PROJECT_ROOT, "data",
                                                       "160m-k4p-c32q64"))
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--n", type=int, default=100, help="0 = the whole split")
    parser.add_argument("--stride", type=int, default=1,
                        help="keep every k-th reference point (stations)")
    parser.add_argument("--re-inflate-m", type=float, default=0.0,
                        help="1.1 = the label pipeline's robot radius + margin (honest)")
    parser.add_argument("--lidar-max-m", type=float, default=8.0)
    parser.add_argument("--fig-samples", type=int, default=4)
    parser.add_argument("--out", default=os.path.join(PROJECT_ROOT, "outputs", "figures",
                                                     "ellipse_160m_val.png"))
    opts = parser.parse_args()
    summary = run(opts.device, opts.root, opts.split, int(opts.n), int(opts.stride),
                  float(opts.re_inflate_m), float(opts.lidar_max_m),
                  int(opts.fig_samples), opts.out)
    print(json.dumps(summary, indent=1, default=float))
    os.makedirs(os.path.join(PROJECT_ROOT, "outputs", "reports"), exist_ok=True)
    name = "ellipse_160m_%s_reinflate%s_stride%d.json" % (
        opts.split, ("%g" % opts.re_inflate_m).replace(".", "p"), int(opts.stride))
    with open(os.path.join(PROJECT_ROOT, "outputs", "reports", name), "w",
              encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=float)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
