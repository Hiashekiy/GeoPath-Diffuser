"""Show Exp-2 guidance snapshots with one tube on the trained DDIM grid."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from _bootstrap import base_parser, load
from run_ellipse_tube_ablation import Ellipse, plt, write_csv
from gp_diffuser.diffusion.ellipse_tube_guidance import ellipse_tube_values
from gp_diffuser.factory import build_pipeline
from gp_diffuser.training.real_dataset import RealTrajectoryDataset


def draw_map(ax, occ, res):
    h, w = occ.shape
    ax.imshow(occ, cmap="Greys", vmin=0, vmax=1.6, origin="lower",
              extent=np.array([-.5, w - .5, -.5, h - .5]) * res)
    ax.set_aspect("equal")


def draw_field(ax, tube, station, rho, predicted, guided, transform):
    weights = tube.log_weights[0, station].exp()
    active = weights > 0
    centers = transform.to_meters(tube.centers[0, station, active].cpu().numpy())
    axes = torch.linalg.svdvals(tube.whitening[0, station, active]).reciprocal()
    radius = float(axes.max()) * transform.scale * rho
    anchors = np.vstack((centers, predicted, guided))
    lo = np.minimum(anchors.min(axis=0), centers.min(axis=0) - radius) - 1.5
    hi = np.maximum(anchors.max(axis=0), centers.max(axis=0) + radius) + 1.5
    half_width = max(hi - lo) / 2
    mid = (hi + lo) / 2
    x, y = np.meshgrid(*(np.linspace(m - half_width, m + half_width, 97) for m in mid))
    xy = np.stack((x.ravel(), y.ravel()), axis=-1)
    points = tube.basis.new_tensor(transform.to_scene(xy))[:, None, :]
    n = len(points)
    # With one station and identity basis the exact control evaluator yields
    # the pointwise field of 1/2 relu(Phi)^2 directly.
    one = replace(tube, basis=points.new_ones((n, 1, 1)),
                  centers=tube.centers[:, station:station+1].expand(n, -1, -1, -1),
                  whitening=tube.whitening[:, station:station+1].expand(n, -1, -1, -1, -1),
                  log_weights=tube.log_weights[:, station:station+1].expand(n, -1, -1),
                  valid=tube.valid[:, station:station+1].expand(n, -1))
    _, raw, grad = ellipse_tube_values(points, one, rho, with_grad=True)
    field = (-grad[:, 0] / transform.scale).cpu().numpy().reshape(*x.shape, 2)
    mag = np.linalg.norm(field, axis=-1)
    color = ax.pcolormesh(x, y, np.ma.masked_where(mag == 0, np.log10(1 + mag)),
                          cmap="viridis", vmin=0, vmax=2, alpha=.72, shading="auto")
    raw = raw.cpu().numpy().reshape(x.shape)
    if raw.min() < 0 < raw.max():
        ax.contour(x, y, raw, levels=[0], colors="#00744a", linewidths=1.4)
    unit = np.divide(field, mag[..., None], out=np.full_like(field, np.nan),
                     where=mag[..., None] > 1e-7)
    arrows = np.s_[4::8, 4::8]
    ax.quiver(x[arrows], y[arrows], unit[..., 0][arrows], unit[..., 1][arrows],
              color="#101526", alpha=.72, scale=18)
    ax.plot(*np.stack((predicted, guided)).T, color="#fff", linewidth=2, zorder=5)
    ax.scatter(*guided, marker="D", facecolors="#e56610", edgecolors="white", s=50, zorder=6)
    ax.scatter(*predicted, facecolors="none", edgecolors="#1c449e", s=114, linewidths=1.8,
               zorder=7)
    ax.set(xlim=(x.min(), x.max()), ylim=(y.min(), y.max()))
    return color


def render(index, occ, res, sampler, out, creation, dest):
    snapshots = list(out["control_snapshots"].items())
    nrows = (len(snapshots) + 1) // 2
    tracks, grid = plt.subplots(nrows, 2, figsize=(10.5, 4.25 * nrows),
                                layout="constrained", squeeze=False)
    fields, detail = plt.subplots(nrows, 2, figsize=(11.2, 4.5 * nrows),
                                  layout="constrained", squeeze=False)
    transform = sampler.transform
    occupancy = torch.from_numpy(occ)[None, None]
    rows = []
    color = None
    geometry, tube = out["ellipse_tube_geometry"], out["ellipse_tube"]
    if geometry is None or not bool(tube.valid.any()):
        raise RuntimeError(f"no verified ellipse tube for sample {index}, forward {creation+1}")
    for i in range(nrows):
        for j, (forward, snap) in enumerate(snapshots[2*i:2*i+2]):
            ax, zoom = grid[i, j], detail[i, j]
            draw_map(ax, occ, res)
            draw_map(zoom, occ, res)
            for x, y, a, b, ct, st in geometry["ellipses_m"][0, geometry["valid"][0]]:
                ax.add_patch(Ellipse((x, y), 2*a, 2*b, angle=np.degrees(.5*np.arctan2(st, ct)),
                                     facecolor="none", edgecolor="#279765", alpha=.35, lw=.7,
                                     label="Verified ellipses"))
            ax.plot(*out["search_path_m"][0].cpu().numpy().T, ":", color="#23303f",
                    label="Search path")
            pred, guided = snap["predicted"], snap["guided"]
            dense = [sampler._decode(q, sampler._dense_verify_points()) for q in (pred, guided)]
            for curve, label, style, ink in zip(dense, ("Prediction", "After ellipse gradient"),
                                                ("--", "-"), ("#2850a7", "#da540f")):
                ax.plot(*transform.to_meters(curve[0].cpu().numpy()).T, style, color=ink,
                        linewidth=1.35, label=label)
            g = snap["guidance"]
            rho = g["ellipse_rho"]
            _, raw, _ = ellipse_tube_values(pred, tube, rho)
            usable = tube.valid[0].clone()
            usable[[0, -1]] = False
            station = int(raw[0].masked_fill(~usable, -torch.inf).argmax())
            basis_row = tube.basis[0, station].to(pred)
            before = transform.to_meters((basis_row @ pred[0]).cpu().numpy())
            after = transform.to_meters((basis_row @ guided[0]).cpu().numpy())
            ax.scatter(*before, facecolors="white", edgecolors="#1c449e", s=28, zorder=5)
            color = draw_field(zoom, tube, station, rho, before, after, transform)
            collisions = [float(sampler._collision_fractions(occupancy, c)[0]) for c in dense]
            heading = f"Built {creation+1} · shown {forward+1} · DDIM t={snap['t']} · ρ={rho:.2f}"
            ax.set_title(heading + f"\nCollision length {collisions[0]:.1%} → {collisions[1]:.1%}",
                         fontsize=10)
            move = float(np.linalg.norm(after - before))
            zoom.plot(*transform.to_meters(dense[0][0].cpu().numpy()).T, "--",
                      color="#2850a7", linewidth=.9, alpha=.8)
            zoom.plot(*transform.to_meters(dense[1][0].cpu().numpy()).T, "-",
                      color="#da540f", linewidth=1, alpha=.85)
            zoom.set_title(heading + f"\nStation {station}/{len(usable)-1} · shift {move:.3f} m",
                           fontsize=10)
            rows.append(dict(sample=index, build_forward=creation+1, shown_forward=forward+1,
                             timestep=snap["t"], model_timestep=snap["model_timestep"],
                             sigma=snap["sigma"], rho=rho, station=station,
                             station_shift_m=move, control_delta_max_m=g["delta_max_m"],
                             loss_before=g["safe_loss_before"], loss_after=g["safe_loss_after"],
                             collision_length_before=collisions[0], collision_length_after=collisions[1],
                             final_qp_collision_length=out["dense_collision_fraction"],
                             qp_status=out["final_qp_status"][0]))
    handles, labels = grid[0, 0].get_legend_handles_labels()
    for unused in range(len(snapshots), nrows * 2):
        grid.flat[unused].set_axis_off()
        detail.flat[unused].set_axis_off()
    legend = dict(zip(labels, handles))
    grid[0, 0].legend(legend.values(), legend.keys(), loc="upper right", fontsize=7)
    tracks.suptitle(f"Sample {index} · prediction and single-step correction")
    fields.suptitle(f"Sample {index} · local descent field at the most violated interior station\n"
                    "Blue ring = predicted, orange diamond = corrected, green = zero-excess boundary")
    fields.colorbar(color, ax=detail, label="log₁₀(1 + point gradient magnitude per metre)",
                    shrink=.48, extend="max")
    for fig, tag in ((tracks, "trajectories"), (fields, "fields")):
        fig.supxlabel("x (m)")
        fig.supylabel("y (m)")
        fig.savefig(dest / f"sample_{index}_{tag}.png", dpi=165)
        plt.close(fig)
    return rows


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--indices", type=int, nargs="+", default=[1, 300])
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--snapshot-forwards", type=int, nargs="+", default=[2, 4, 7, 10, 12],
                        help="one-based denoiser forward numbers")
    parser.add_argument("--out", type=Path,
                        default=Path("outputs/ellipse_field_visualization_t12_forward2"))
    opts = parser.parse_args()
    if not opts.checkpoint.is_file():
        parser.error(f"checkpoint does not exist: {opts.checkpoint}")
    if not all(2 <= i <= opts.steps for i in opts.snapshot_forwards):
        parser.error("snapshots must be between geometry creation at forward 2 and the last forward")
    cfg = load(opts)
    if not 2 <= opts.steps <= int(cfg["diffusion"]["train_diffusion_steps"]):
        parser.error("--steps must fit within the trained noise table")
    cfg["clean_guidance"]["method"] = "ellipse_tube"
    cfg["clean_guidance"]["enabled"] = True
    cfg["clean_guidance"]["ellipse_tube"].update(rho_start=1.5, rho_final=1.0)
    cfg["final_projection"]["enabled"] = True
    cfg["sampling"]["geometry_forward"] = 1
    sampler = build_pipeline(cfg, device=opts.device, checkpoint=str(opts.checkpoint))["sampler"]
    dataset = RealTrajectoryDataset(cfg, "test")
    opts.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for index in opts.indices:
        item = dataset[index]
        out = sampler.sample(
            item["occupancy"][None], item["sdf"][None], item["start_goal"][None],
            heading=item["heading"][None], heading_valid=item["heading_valid"][None],
            safety_mode="cpcg", seed=0, steps=opts.steps, return_trace=False,
            record_control_forwards=tuple(i - 1 for i in opts.snapshot_forwards))
        frames = out["frames"]
        if frames["num_forwards"] != opts.steps or frames["k_safety"] != 1:
            raise RuntimeError("unexpected DDIM forward count or geometry creation forward")
        print(f"Sample {index}, build forward 2: {out['timing']['total_s']:.2f}s", flush=True)
        rows.extend(render(index, item["occupancy"][0].numpy(), dataset.res_m,
                           sampler, out, frames["k_safety"], opts.out))
        write_csv(opts.out / "snapshots.csv", rows)


if __name__ == "__main__":
    main()
