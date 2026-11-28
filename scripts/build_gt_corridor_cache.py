"""Build the frozen GT corridor cache used by branch A corridor supervision.

Two-stage design spec §2.2 / §2.5.  For every sample of a split this script

    GT path -> num_regions arc-length anchors -> EllipseRegionBuilder
            -> one ordered convex cell per anchor (half-spaces + progress)

and stores the tables in ``outputs/cache/gt_corridor_<split>.npz`` with a
fingerprint, so the training loop never rebuilds (and never differentiates
through) the constraint set.

Example::

    python scripts/build_gt_corridor_cache.py --split train --size 16
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bootstrap import PROJECT_ROOT, base_parser, load  # noqa: E402

from gp_diffuser.training.corridor_loss import build_gt_corridor_cache  # noqa: E402
from gp_diffuser.training.dataset import SyntheticTrajectoryDataset  # noqa: E402


def main() -> int:
    parser = base_parser("build the frozen GT corridor cache (branch A)")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--dataset", default="synthetic", choices=["synthetic", "real"])
    parser.add_argument("--size", type=int, default=None,
                        help="only build the first N samples of the split")
    parser.add_argument("--limit", type=int, default=None,
                        help="alias of --size for the real dataset loader")
    parser.add_argument("--num-regions", type=int, default=None,
                        help="anchors / cells along the GT path (default 64)")
    opts = parser.parse_args()

    cfg = load(opts)
    if opts.num_regions is not None:
        cfg.setdefault("gt_corridor", {})["num_regions"] = int(opts.num_regions)

    if opts.dataset == "real":
        from gp_diffuser.training.real_dataset import RealTrajectoryDataset
        limit = opts.size if opts.size is not None else opts.limit
        dataset = RealTrajectoryDataset(cfg, opts.split, limit=limit)
    else:
        dataset = SyntheticTrajectoryDataset(cfg, opts.split, size=opts.size)

    out = build_gt_corridor_cache(dataset, cfg, opts.split)
    print(json.dumps(out["meta"], indent=2, ensure_ascii=False)[:4000])
    print("cache:", os.path.relpath(out["path"], PROJECT_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
