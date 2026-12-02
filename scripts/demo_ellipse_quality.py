"""Smoke-test the *installed* pathsafe-ellipse package and draw what it predicts.

Runs the delivered weights (``ellipsenet.assets.default_checkpoint``) on the
package's own bundled sample data and prints/saves:

* the library's own exact (blocked-grid) safety, continuity and crowding numbers
  per trajectory (``ellipsenet.evaluation.metrics.exact_trajectory``),
* IoU / centre error / area against the dataset labels (``diag_*`` fields),
* a figure grid: occupancy + A* path + predicted ellipses (blue = exactly
  collision-free, red = collision) + GT label ellipses (dashed orange).

Usage::

    python scripts/demo_ellipse_quality.py --samples 6 --out outputs/figures/ellipse_quality_grid.png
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
from ellipsenet.data.dataset import TrajectoryDataset, collate  # noqa: E402
from ellipsenet.evaluation.metrics import ellipse_iou_np, exact_trajectory  # noqa: E402
from ellipsenet.models.psenet import PSENet, count_parameters  # noqa: E402


def load_model(device: str, checkpoint: str = ""):
    path = checkpoint or str(assets.default_checkpoint())
    ckpt = torch.load(path, map_location=device, weights_only=False)
    net = PSENet(ckpt["cfg"]).to(device)
    net.load_state_dict(ckpt["model"])
    net.eval()
    return net, path, ckpt


def pick_entries(samples: int, how: str = "group"):
    """``how="group"``: one trajectory per map group (diverse, harder).

    ``how="index"``: the first ``samples`` entries of ``index.jsonl``, i.e. exactly
    what ``ellipsenet eval-sample --limit`` evaluates, so this script can be checked
    against the package's own numbers.
    """
    entries = assets.sample_entries()
    if how == "index":
        return entries, list(range(min(samples, len(entries))))
    seen, picked = set(), []
    for i, e in enumerate(entries):
        group = str(e["map_group"])
        if group in seen:
            continue
        seen.add(group)
        picked.append(i)
        if len(picked) >= samples:
            break
    return entries, picked


def ellipse_xy(c, a, b, theta, n: int = 96):
    t = np.linspace(0.0, 2.0 * np.pi, n)
    local = np.stack([a * np.cos(t), b * np.sin(t)], axis=-1)
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    return c[None, :] + local @ R.T


@torch.no_grad()
def run(device: str, samples: int, out_path: str, how: str = "group") -> dict:
    net, ckpt_path, ckpt = load_model(device)
    entries, picked = pick_entries(samples, how)
    root = assets.sample_data_dir()
    ds = TrajectoryDataset(entries, str(root / "trajectories"), str(root / "distance_fields"))
    batch_np = [ds[i] for i in picked]
    batch = collate(batch_np)
    for key, value in list(batch.items()):
        if torch.is_tensor(value):
            batch[key] = value.to(device)
    out = net(batch)
    dec = net.decode_argmax(out)

    center = dec["center"].cpu().numpy()
    a = dec["a"].cpu().numpy()
    b = dec["b"].cpu().numpy()
    theta = dec["theta"].cpu().numpy()
    prob = dec["prob"].cpu().numpy()
    gt_center = batch["diag_center"].cpu().numpy()
    gt_ab = batch["diag_ab"].cpu().numpy()
    gt_angle = batch["diag_angle"].cpu().numpy()
    gt_valid = batch["diag_valid"].cpu().numpy() > 0.5
    path = batch["path_xy"].cpu().numpy()
    mask = batch["path_mask"].cpu().numpy()
    occ = batch["occupancy"].cpu().numpy()
    res = batch["r_scene"].cpu().numpy()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = 3
    rows = int(np.ceil(len(picked) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.0 * cols, 4.6 * rows))
    axes = np.atleast_1d(axes).ravel()
    report = {"checkpoint": ckpt_path, "params": count_parameters(net),
              "device": device, "samples": []}
    exact_rows = []

    for k, idx in enumerate(picked):
        occ_k = occ[k, 0]
        r = float(res[k])
        H, W = occ_k.shape
        n = int(batch["meta"]["n_points"][k])
        # stations 0..n only: the rest of the collated batch is padding
        exact = exact_trajectory(center[k, :n], a[k, :n], b[k, :n], theta[k, :n],
                                 occ_k, r)
        exact_rows.append(exact)

        ious, centre_err = [], []
        for i in range(n):
            if not gt_valid[k, i]:
                continue
            ious.append(ellipse_iou_np(center[k, i], a[k, i], b[k, i], theta[k, i],
                                       gt_center[k, i], gt_ab[k, i, 0], gt_ab[k, i, 1],
                                       gt_angle[k, i]))
            centre_err.append(float(np.linalg.norm(center[k, i] - gt_center[k, i])))
        ious = np.asarray(ious, np.float64)
        centre_err = np.asarray(centre_err, np.float64)
        area_pred = np.pi * a[k, :n] * b[k, :n]
        area_gt = np.pi * gt_ab[k, :n, 0] * gt_ab[k, :n, 1]

        entry = {
            "file": batch["meta"]["file"][k],
            "map_group": batch["meta"]["map_group"][k],
            "stations": n,
            "resolution_m": r,
            "exact_safe_rate": float(exact["safe"].mean()),
            "exact_collisions": int((~exact["safe"]).sum()),
            "centre_blocked": int(exact["center_blocked"].sum()),
            "continuity_rate": float(exact["pair_ok"].mean()) if len(exact["pair_ok"]) else None,
            "crowding_p50": float(np.median(exact["pair_crowd"]))
            if len(exact["pair_crowd"]) else None,
            "area_m2_p50": float(np.median(area_pred)),
            "gt_area_m2_p50": float(np.median(area_gt[gt_valid[k, :n]]))
            if gt_valid[k, :n].any() else None,
            "iou_vs_label_p50": float(np.median(ious)) if ious.size else None,
            "centre_err_m_p50": float(np.median(centre_err)) if centre_err.size else None,
            "prob_p50": float(np.median(prob[k, :n])),
        }
        report["samples"].append(entry)

    def draw(ax, k, crop: float | None = None):
        """One panel: occupancy + ellipses; ``crop`` = metres of margin around the path."""
        occ_k, r = occ[k, 0], float(res[k])
        H, W = occ_k.shape
        n = int(batch["meta"]["n_points"][k])
        safe_k = exact_rows[k]["safe"]
        ax.imshow(occ_k, origin="lower", cmap="Greys", alpha=0.55,
                  extent=[0.0, W * r, 0.0, H * r], interpolation="nearest")
        for i in range(n):
            if gt_valid[k, i]:
                xy = ellipse_xy(gt_center[k, i], gt_ab[k, i, 0], gt_ab[k, i, 1],
                                gt_angle[k, i])
                ax.plot(xy[:, 0], xy[:, 1], color="#e8850c", lw=0.9, ls=(0, (4, 2)),
                        alpha=0.95, zorder=3)
            xy = ellipse_xy(center[k, i], a[k, i], b[k, i], theta[k, i])
            color = "#1f5fd0" if safe_k[i] else "#d02020"
            ax.plot(xy[:, 0], xy[:, 1], color=color, lw=1.3 if crop else 1.1,
                    alpha=0.95, zorder=4)
            ax.plot(center[k, i, 0], center[k, i, 1], "+", color=color, ms=5,
                    mew=1.2, zorder=5)
        ax.plot(path[k, :n, 0], path[k, :n, 1], "-", color="#00a06a",
                lw=1.6 if crop else 1.4, zorder=6)
        ax.plot(path[k, :n, 0], path[k, :n, 1], "o", color="#00a06a", ms=2.0, zorder=6)
        ax.set_aspect("equal")
        if crop is None:
            ax.set_xlim(0.0, W * r)
            ax.set_ylim(0.0, H * r)
        else:
            lo = path[k, :n].min(axis=0) - crop
            hi = path[k, :n].max(axis=0) + crop
            lo = np.maximum(lo, 0.0)
            hi = np.minimum(hi, np.array([W * r, H * r]))
            ax.set_xlim(lo[0], hi[0])
            ax.set_ylim(lo[1], hi[1])
        ax.tick_params(labelsize=7)
        ax.set_xlabel("x [m]", fontsize=8)
        ax.set_ylabel("y [m]", fontsize=8)

    for k in range(len(picked)):
        entry = report["samples"][k]
        draw(axes[k], k)
        axes[k].set_title("%s | stations %d | exact collision %.1f%% | IoU p50 %s"
                          % (entry["map_group"], entry["stations"],
                             100.0 * (1.0 - entry["exact_safe_rate"]),
                             "n/a" if entry["iou_vs_label_p50"] is None
                             else "%.2f" % entry["iou_vs_label_p50"]), fontsize=9)

    for k in range(len(picked), len(axes)):
        axes[k].axis("off")
    handles = [
        plt.Line2D([], [], color="#1f5fd0", lw=1.4, label="predicted ellipse (exactly safe)"),
        plt.Line2D([], [], color="#d02020", lw=1.4, label="predicted ellipse (collision)"),
        plt.Line2D([], [], color="#e8850c", lw=1.0, ls=(0, (4, 2)), label="dataset label"),
        plt.Line2D([], [], color="#00a06a", lw=1.4, label="A* path / stations"),
        plt.Line2D([], [], color="#000000", marker="+", ls="", label="predicted centre"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=9, frameon=False)
    fig.suptitle("pathsafe-ellipse 3.0.0 (packaged weights, %d params) on its bundled sample data"
                 " — %d trajectories picked by %s" % (count_parameters(net), len(picked), how),
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.045, 1, 0.97))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    report["figure"] = os.path.abspath(out_path)

    # zoom: the two worst and the two best trajectories, cropped around the path
    rates = np.asarray([s["exact_safe_rate"] for s in report["samples"]])
    order = np.argsort(rates)
    zoom = list(order[:2]) + list(order[-2:])
    zoom_fig, zoom_axes = plt.subplots(2, 2, figsize=(11.0, 9.6))
    for ax, k in zip(np.ravel(zoom_axes), zoom):
        draw(ax, int(k), crop=8.0)
        ax.set_title("%s | exact safe %.1f%%" % (report["samples"][k]["map_group"],
                                                 100.0 * rates[k]), fontsize=10)
    zoom_fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=9, frameon=False)
    zoom_fig.suptitle("zoom (path bbox + 8 m): two worst / two best trajectories", fontsize=11)
    zoom_fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    zoom_path = out_path.replace(".png", "_zoom.png")
    zoom_fig.savefig(zoom_path, dpi=140)
    plt.close(zoom_fig)
    report["figure_zoom"] = os.path.abspath(zoom_path)

    safe_all = np.concatenate([np.asarray([s["exact_safe_rate"] * s["stations"]])
                               for s in report["samples"]])
    total = sum(s["stations"] for s in report["samples"])
    report["overall"] = {
        "stations": int(total),
        "exact_safe_rate": float(safe_all.sum() / max(total, 1)),
        "area_m2_p50": float(np.median([s["area_m2_p50"] for s in report["samples"]])),
        "iou_vs_label_p50": float(np.median([s["iou_vs_label_p50"] for s in report["samples"]
                                            if s["iou_vs_label_p50"] is not None])),
        "centre_err_m_p50": float(np.median([s["centre_err_m_p50"] for s in report["samples"]
                                             if s["centre_err_m_p50"] is not None])),
        "checkpoint_epoch": ckpt.get("epoch"), "checkpoint_step": ckpt.get("step"),
    }
    return report


def main() -> int:
    parser = base_parser("run the packaged ellipse network on its sample data and draw it")
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--pick", default="group", choices=["group", "index"],
                        help="group: one trajectory per map group (diverse); "
                             "index: the same entries as `ellipsenet eval-sample`")
    parser.add_argument("--out", default=os.path.join(PROJECT_ROOT, "outputs", "figures",
                                                     "ellipse_quality_grid.png"))
    opts = parser.parse_args()
    report = run(opts.device, int(opts.samples), opts.out, how=opts.pick)
    for s in report["samples"]:
        print("%-46s exact collision %5.1f%%  IoU p50 %s  area p50 %6.1f m2 (gt %s)  "
              "centre err p50 %s m"
              % (s["file"], 100.0 * (1.0 - s["exact_safe_rate"]),
                 "n/a" if s["iou_vs_label_p50"] is None else "%.2f" % s["iou_vs_label_p50"],
                 s["area_m2_p50"],
                 "n/a" if s["gt_area_m2_p50"] is None else "%.1f" % s["gt_area_m2_p50"],
                 "n/a" if s["centre_err_m_p50"] is None else "%.2f" % s["centre_err_m_p50"]))
    print(json.dumps({"overall": report["overall"], "figure": report["figure"]}, indent=1))
    os.makedirs(os.path.join(PROJECT_ROOT, "outputs", "reports"), exist_ok=True)
    with open(os.path.join(PROJECT_ROOT, "outputs", "reports",
                           "ellipse_quality_demo_%s.json" % opts.pick), "w",
              encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=float)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
