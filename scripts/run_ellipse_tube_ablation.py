"""Run the four paired Stage A guidance configurations with terminal QP."""
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

from _bootstrap import base_parser, load
from run_cpcg_paired import _pack_equals
from gp_diffuser.evaluation.metrics import trajectory_metrics
from gp_diffuser.factory import build_pipeline
from gp_diffuser.training.real_dataset import RealTrajectoryDataset

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Ellipse


GROUPS = {
    "Baseline": ("analytic_squared_hinge_unormalised", 1.0, 1.0),
    "Exp-1": ("ellipse_tube", 1.0, 1.0),
    "Exp-2": ("ellipse_tube", 1.5, 1.0),
    "Exp-3": ("ellipse_tube", 1.5, 0.9),
}
COLORS = dict(zip(GROUPS, ("tab:blue", "tab:orange", "tab:green", "tab:red")))


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_scene(folder, index, occ, res_m, results):
    fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")
    height, width = occ.shape
    ax.imshow(occ, cmap="gray_r", origin="lower",
              extent=np.array([-.5, width - .5, -.5, height - .5]) * res_m)
    geometry = results["Exp-2"]["ellipse_tube_geometry"]
    if geometry is not None:
        valid = geometry["valid"][0]
        for x, y, a, b, cos2t, sin2t in geometry["ellipses_m"][0, valid]:
            ax.add_patch(Ellipse((x, y), 2*a, 2*b,
                                 angle=np.degrees(.5 * np.arctan2(sin2t, cos2t)),
                                 facecolor="none", edgecolor="tab:green",
                                 alpha=.26, linewidth=.8))
        path = results["Exp-2"]["search_path_m"][0].cpu().numpy()
        ax.plot(*path.T, color="black", linestyle=":", label="Reference path")
    for name, out in results.items():
        ax.plot(*out["trajectory_dense_m"][0].numpy().T, linewidth=1.5,
                color=COLORS[name], label=name)
    ax.set(xlabel="x (m)", ylabel="y (m)", title=f"Scene {index} · final trajectories")
    ax.legend()
    fig.savefig(folder / f"scene_{index}_trajectories.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained", sharex=True)
    measures = (("ellipse_violation_rate", "Ellipse violation rate at ρ = 1"),
                ("ellipse_mean_violation", "Mean positive excess at ρ = 1"),
                ("grad_norm", "Control gradient norm"),
                ("ellipse_rho", "Guidance threshold ρ"))
    has_diagnostics = False
    for axis, (key, title) in zip(axes.flat, measures):
        axis.set_title(title)
        for name, out in results.items():
            points = [(s["ellipse_progress"], s[key]) for s in out["guidance_stats"]
                      if s.get(key) is not None and "ellipse_progress" in s
                      and (name != "Baseline" or key != "ellipse_rho")]
            if points:
                axis.plot(*zip(*points), label=name, color=COLORS[name], marker=".", markersize=2)
                has_diagnostics = True
    for axis in axes[-1]:
        axis.set_xlabel("Denoising progress from geometry creation")
    if has_diagnostics:
        handles, labels = axes[1, 0].get_legend_handles_labels()
        axes[1, 0].legend(handles, labels)
    fig.savefig(folder / f"scene_{index}_denoising.png", dpi=180)
    plt.close(fig)


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--indices", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--interpolate-timesteps", action="store_true",
                        help="allow a denser inference grid via fractional trained timesteps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("outputs/ellipse_tube_ablation"))
    opts = parser.parse_args()
    cfg = load(opts)
    train_steps = int(cfg["diffusion"]["train_diffusion_steps"])
    if opts.steps < 2 or (opts.steps > train_steps and not opts.interpolate_timesteps):
        parser.error(f"--steps must be in [2, {train_steps}] unless --interpolate-timesteps is set")
    if not opts.checkpoint.is_file():
        parser.error(f"checkpoint does not exist: {opts.checkpoint}")
    import osqp  # Fail before inference if terminal QP cannot run.

    cfg["clean_guidance"]["enabled"] = True
    cfg["clean_guidance"]["ellipse_tube"]["diagnostics"] = True
    cfg["final_projection"]["enabled"] = True
    pipe = build_pipeline(cfg, device=opts.device, checkpoint=str(opts.checkpoint))
    sampler = pipe["sampler"]
    data = RealTrajectoryDataset(cfg, opts.split)
    res_m = float(cfg["dataset"]["res_m"])
    opts.out.mkdir(parents=True, exist_ok=True)
    summary_rows, step_rows = [], []
    report = {"checkpoint": str(opts.checkpoint.resolve()), "config": str(opts.config),
              "device": opts.device, "split": opts.split, "seed": opts.seed, "steps": opts.steps,
              "train_diffusion_steps": train_steps, "osqp_version": osqp.__version__,
              "inference_grid": ("interpolated_log_snr" if opts.steps > train_steps
                                 else "trained_timesteps"),
              "ellipse_tube_config": dict(cfg["clean_guidance"]["ellipse_tube"]),
              "metrics_reference_rho": 1.0,
              "groups": {name: dict(method=method, rho_start=start, rho_final=end)
                         for name, (method, start, end) in GROUPS.items()}, "scenes": []}
    for index in opts.indices:
        item = data[index]
        occ, sdf = item["occupancy"][0].numpy(), item["sdf"][0].numpy()
        record = data.records[index]
        outputs, scene = {}, {"index": index, "sample_id": record["sample_id"],
                              "map_key": record["map_key"], "groups": {}}
        for name, (method, rho_start, rho_final) in GROUPS.items():
            guide = sampler.cfg["clean_guidance"]
            guide["method"] = method
            guide["ellipse_tube"].update(rho_start=rho_start, rho_final=rho_final)
            out = sampler.sample(
                item["occupancy"][None], item["sdf"][None], item["start_goal"][None],
                heading=item["heading"][None], heading_valid=item["heading_valid"][None],
                steps=opts.steps, safety_mode="cpcg", seed=opts.seed, return_trace=False,
                interpolate_timesteps=opts.interpolate_timesteps)
            frames = out["frames"]
            if frames["num_forwards"] != opts.steps:
                raise RuntimeError(f"Expected {opts.steps} forwards, got {frames['num_forwards']}")
            outputs[name] = out
            geometry = out["ellipse_tube_geometry"]
            tokens = out["ellipses"]
            dense_before_qp = sampler._decode(out["controls_unprojected"],
                                              out["trajectory_dense_m"].shape[1])
            collision_before_qp = float(sampler._collision_fractions(
                item["occupancy"][None], dense_before_qp)[0])
            metrics = trajectory_metrics(out["trajectory_dense_m"][0].numpy(), occ, sdf, res_m)
            row = {"scene": index, "group": name, "valid": out["valid"],
                   "exact_collision": not out["dense_collision_free"],
                   "exact_collision_fraction": out["dense_collision_fraction"],
                   "exact_collision_before_qp": collision_before_qp > 1e-9,
                   "exact_collision_fraction_before_qp": collision_before_qp,
                   "min_clearance_m": metrics["min_clearance_m"], "length_m": metrics["length_m"],
                   "mean_curvature": metrics["mean_curvature"],
                   "max_curvature": metrics["max_curvature"],
                   "runtime_s": out["timing"]["total_s"],
                   "ellipse_tube_s": out["timing"].get("ellipse_tube_s", 0.0),
                   "geometry_forward": frames["k_safety"],
                   "geometry_timestep": frames["geometry_timestep"],
                   "geometry_model_timestep": frames["geometry_model_timestep"],
                   "geometry_sigma": frames["geometry_sigma"],
                   "safety_tokens": int(tokens.shape[1]) if tokens is not None else 0,
                   "tube_ellipses": int(geometry["valid"].shape[1]) if geometry else 0,
                   "ellipse_samples": geometry["sample_count"] if geometry else 0,
                   "guidance_steps": out["guidance_steps"],
                   "qp_status": next(iter(out["final_qp_status"]), None)}
            summary_rows.append(row)
            scene["groups"][name] = {
                **row, "timing": out["timing"],
                "ellipse_geometry": None if geometry is None else geometry["diagnostics"][0],
                "guidance": out["guidance_stats"]}
            for step in out["guidance_stats"]:
                step_rows.append({"scene": index, "group": name, **step})
            print(f"Scene {index} {name}: {row['runtime_s']:.2f}s, "
                  f"collision={row['exact_collision_fraction']:.4f}, QP={row['qp_status']}",
                  flush=True)
        baseline = outputs["Baseline"]
        for out in outputs.values():
            if not _pack_equals(baseline["pack"], out["pack"]):
                raise RuntimeError(f"Scene {index} has different terminal QP geometry across groups")
            if baseline["ellipses"] is not None:
                torch.testing.assert_close(out["ellipses"], baseline["ellipses"], rtol=0, atol=0)
        report["scenes"].append(scene)
        plot_scene(opts.out, index, occ, res_m, outputs)

    report["aggregate"] = {}
    for name in GROUPS:
        rows = [r for r in summary_rows if r["group"] == name]
        report["aggregate"][name] = {
            "count": len(rows),
            "exact_collision_rate": float(np.mean([r["exact_collision"] for r in rows])),
            "exact_collision_rate_before_qp": float(
                np.mean([r["exact_collision_before_qp"] for r in rows])),
            **{key: float(np.mean([r[key] for r in rows]))
               for key in ("exact_collision_fraction", "exact_collision_fraction_before_qp",
                           "min_clearance_m", "length_m",
                           "mean_curvature", "max_curvature", "runtime_s")}}
    (opts.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_csv(opts.out / "summary.csv", summary_rows)
    write_csv(opts.out / "denoising.csv", step_rows)


if __name__ == "__main__":
    main()
