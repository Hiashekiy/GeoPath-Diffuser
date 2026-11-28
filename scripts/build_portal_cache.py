"""Build the Portal cache of one split (Stage B of the two-stage design).

    python scripts/build_portal_cache.py --config configs/portal_latent_v1.yaml \
        --dataset real --split train --limit 256 --device cuda

Requires a FROZEN branch A checkpoint (``--guide-checkpoint``); without it branch A
is randomly initialised and the produced geometry is only useful as a plumbing
test, which the script says out loud.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bootstrap import PROJECT_ROOT, base_parser, load  # noqa: E402

from gp_diffuser.factory import build_pipeline  # noqa: E402
from gp_diffuser.training.dataset import SyntheticTrajectoryDataset  # noqa: E402
from gp_diffuser.training.portal_cache import build_portal_cache  # noqa: E402


def main() -> int:
    parser = base_parser("build the Portal cache (branch A -> geometry -> labels)")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--dataset", default="real", choices=["real", "synthetic"])
    parser.add_argument("--limit", type=int, default=None,
                        help="only the first N samples of the split")
    parser.add_argument("--guide-checkpoint", default=None,
                        help="frozen branch A checkpoint (strongly recommended)")
    parser.add_argument("--num-ellipses", type=int, default=None,
                        help="PathSafe queries == number of cells (default 64)")
    parser.add_argument("--timestep", type=int, default=None,
                        help="t_g: forward timestep of the branch A x0 prediction")
    parser.add_argument("--steps", type=int, default=None,
                        help="executed reverse steps of branch A")
    parser.add_argument("--seed", type=int, default=None)
    opts = parser.parse_args()

    cfg = load(opts)
    portal = cfg.setdefault("portal", {})
    if opts.num_ellipses is not None:
        portal["num_ellipses"] = int(opts.num_ellipses)
    guide = portal.setdefault("guide", {})
    if opts.timestep is not None:
        guide["timestep"] = int(opts.timestep)
    if opts.steps is not None:
        guide["steps"] = int(opts.steps)
    if opts.seed is not None:
        guide["seed"] = int(opts.seed)

    if opts.dataset == "real":
        from gp_diffuser.training.real_dataset import RealTrajectoryDataset
        dataset = RealTrajectoryDataset(cfg, opts.split, limit=opts.limit)
        print("real dataset: %s" % json.dumps(dataset.summary(), ensure_ascii=False))
    else:
        dataset = SyntheticTrajectoryDataset(cfg, opts.split, size=opts.limit)
    if opts.guide_checkpoint is None:
        print("[warn] no --guide-checkpoint: branch A is RANDOMLY initialised, so the"
              " Portal geometry is a plumbing test, not a usable training cache")

    pipe = build_pipeline(cfg, device=opts.device,
                          checkpoint=opts.guide_checkpoint)
    out = build_portal_cache(dataset, cfg, pipe, opts.split, limit=opts.limit,
                             guide_checkpoint=opts.guide_checkpoint)
    meta = out["meta"]
    print(json.dumps({k: meta[k] for k in
                      ("samples", "valid_samples", "num_portals_mode",
                       "num_cells_max", "status_counts", "fingerprint")},
                     indent=2, ensure_ascii=False))
    print("cache:", os.path.relpath(out["path"], PROJECT_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
