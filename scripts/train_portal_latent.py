"""Train branch B: the Portal latent diffusion model (Stage C).

    python scripts/train_portal_latent.py --config configs/portal_latent_v1.yaml \
        --split train --epochs 100 --batch-size 8 --device cuda

The cache must come from ``build_portal_cache.py`` (Stage B) with the SAME frozen
branch A checkpoint: branch B's condition is branch A's prediction, never the GT
path (spec §6.1).  Every epoch the script samples a few training samples, decodes
them and reports the geometric certificate + how often the Portal ellipses contain
the decoded points (spec §9 Stage C step 5).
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
from gp_diffuser.diffusion.schedule import NoiseSchedule  # noqa: E402
from gp_diffuser.models.portal_latent_dit import PortalLatentDiT  # noqa: E402
from gp_diffuser.training.portal_cache import load_portal_cache  # noqa: E402
from gp_diffuser.training.portal_dataset import PortalCacheDataset  # noqa: E402
from gp_diffuser.training.portal_trainer import PortalTrainer  # noqa: E402


def build_portal_model(cfg: dict) -> PortalLatentDiT:
    model_cfg = dict(cfg.get("portal_latent") or {})
    return PortalLatentDiT(
        hidden_dim=int(model_cfg.get("hidden_dim", 384)),
        depth=int(model_cfg.get("depth", 12)),
        num_heads=int(model_cfg.get("num_heads", 6)),
        mlp_ratio=float(model_cfg.get("mlp_ratio", 4)),
        ellipse_feature_dim=int(model_cfg.get("ellipse_feature_dim", 6)),
        dropout=float(model_cfg.get("dropout", 0.0)),
        max_portals=int(model_cfg.get("max_portals", 512)))


def build_portal_schedule(cfg: dict) -> NoiseSchedule:
    return NoiseSchedule(int((cfg.get("diffusion") or {}).get(
        "train_diffusion_steps", 12)),
        str((cfg.get("diffusion") or {}).get("beta_schedule", "squaredcos_cap_v2")))


def main() -> int:
    parser = base_parser("train the Portal latent diffusion model (branch B)")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--steps", type=int, default=0,
                        help="max optimizer steps (0 = the whole epoch)")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--num-portals", type=int, default=None,
                        help="override the Portal count taken from the cache")
    parser.add_argument("--save", default=None,
                        help="checkpoint path (default <ckpt_dir>/portal_final.pt)")
    parser.add_argument("--ckpt-dir", default=None)
    parser.add_argument("--ckpt-every", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--monitor-samples", type=int, default=4,
                        help="samples decoded + certified after every epoch")
    parser.add_argument("--lambda-phys", type=float, default=None,
                        help="override portal_loss_weights.lambda_p")
    parser.add_argument("--lambda-turn", type=float, default=None,
                        help="override portal_loss_weights.lambda_t")
    parser.add_argument("--lambda-curv", type=float, default=None,
                        help="override portal_loss_weights.lambda_k")
    opts = parser.parse_args()

    cfg = load(opts)
    loss_weights = cfg.setdefault("portal_loss_weights", {})
    for flag, key in ((opts.lambda_phys, "lambda_p"),
                      (opts.lambda_turn, "lambda_t"),
                      (opts.lambda_curv, "lambda_k")):
        if flag is not None:
            loss_weights[key] = float(flag)
    train_cfg = cfg.setdefault("portal_training", {})
    if opts.epochs is not None:
        train_cfg["epochs"] = int(opts.epochs)
    if opts.batch_size is not None:
        train_cfg["batch_size"] = int(opts.batch_size)
    if opts.lr is not None:
        train_cfg["lr"] = float(opts.lr)
    if opts.log_every is not None:
        train_cfg["log_every"] = int(opts.log_every)
    ckpt_dir = opts.ckpt_dir or train_cfg.get("ckpt_dir", "outputs/checkpoints")
    ckpt_dir = ckpt_dir if os.path.isabs(ckpt_dir) else os.path.join(PROJECT_ROOT,
                                                                    ckpt_dir)

    cache = load_portal_cache(cfg, opts.split)
    if cache is None:
        print("no usable Portal cache for split %r - run build_portal_cache.py first"
              % opts.split)
        return 2
    dataset = PortalCacheDataset(cache, num_portals=opts.num_portals)
    print("portal dataset: %s" % json.dumps(dataset.summary(), ensure_ascii=False))
    if len(dataset) < 2:
        print("fewer than 2 usable samples - rebuild the cache or widen "
              "--num-portals")
        return 2
    items = [dataset[i] for i in range(len(dataset))]

    torch.manual_seed(int(opts.seed))
    model = build_portal_model(cfg)
    schedule = build_portal_schedule(cfg)
    trainer = PortalTrainer(cfg, model, schedule, device=opts.device,
                            scene_scale=float(
                                (cache.get("_meta") or {}).get("scene_scale", 32.0)))
    print("branch B: %d trainable parameters | N=%d portals | steps=%d"
          % (trainer.trainable_parameter_count(), dataset.num_portals,
             int(schedule.num_timesteps)))

    sampler = PortalSampler(model, schedule, device=opts.device, cfg=cfg)

    def monitor(trainer_ref) -> dict:
        rows = []
        for i in range(min(int(opts.monitor_samples), len(dataset))):
            item = dataset[i]
            out = sampler.sample(
                item["centers"][None], item["matrices"][None],
                item["features"][None], item["start_goal"][None],
                heading=item["heading"][None],
                heading_valid=item["heading_valid"][None], seed=0,
                regions=[dataset.regions(dataset.sample_index(i))])
            certificate = out["certificates"][0]
            gt_points = item["gt_points"].to(out["points"].device)
            rows.append({"index": int(item["index"]),
                         "certificate_ok": bool(certificate["ok"]),
                         "worst_violation_scene": float(
                             certificate["worst_violation_scene"]),
                         "physical_error_scene": float(torch.linalg.norm(
                             out["points"][0] - gt_points, dim=-1).mean()),
                         "latent_norm_max": float(torch.linalg.norm(
                             out["latents"][0], dim=-1).max())})
        rate = float(np.mean([row["certificate_ok"] for row in rows])) if rows else 0.0
        print("[monitor] certificate pass rate %.3f | physical error mean %.5f"
              % (rate, float(np.mean([r["physical_error_scene"] for r in rows]))
                 if rows else 0.0), flush=True)
        return {"rows": rows, "certificate_pass_rate": rate}

    summary = trainer.fit(items, epochs=int(train_cfg.get("epochs", 1)),
                         batch_size=int(train_cfg.get("batch_size", 4)),
                         log_every=int(train_cfg.get("log_every", 10)),
                         seed=int(opts.seed), max_steps=(opts.steps or None),
                         ckpt_dir=ckpt_dir, ckpt_every=int(opts.ckpt_every),
                         sampler_fn=monitor)
    print(json.dumps({k: v for k, v in summary.items() if k != "last"}, indent=2))
    print("last:", json.dumps(summary.get("last") or {}, indent=2))

    save_path = opts.save or os.path.join(ckpt_dir, "portal_final.pt")
    trainer.save_checkpoint(save_path, int(train_cfg.get("epochs", 1)),
                            summary["steps"],
                            extra={"portal_dataset": dataset.summary(),
                                   "cache_fingerprint": (cache.get("_meta") or {}).get(
                                       "fingerprint")})
    print("checkpoint:", save_path)

    report_dir = os.path.join(PROJECT_ROOT, (cfg.get("evaluation") or {}).get(
        "report_dir", "outputs/reports"))
    os.makedirs(report_dir, exist_ok=True)
    with open(os.path.join(report_dir, "portal_train_history.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"dataset": dataset.summary(), "summary": summary,
                   "monitor": trainer.reconstruction,
                   "loss_weights": trainer.weights,
                   "history": trainer.history}, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
