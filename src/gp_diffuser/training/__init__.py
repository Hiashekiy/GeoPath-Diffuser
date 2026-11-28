"""Training package: dataset, offline caches, branch A / branch B trainers."""
from .corridor_loss import (build_gt_corridor_cache, corridor_violation,
                            load_gt_corridor_cache)
from .dataset import SyntheticTrajectoryDataset, collate_scenes, make_scene
from .dual_branch_trainer import DualBranchTrainer
from .portal_dataset import PortalCacheDataset
from .portal_trainer import PortalTrainer

__all__ = ["SyntheticTrajectoryDataset", "collate_scenes", "make_scene",
           "DualBranchTrainer", "corridor_violation", "build_gt_corridor_cache",
           "load_gt_corridor_cache", "PortalCacheDataset", "PortalTrainer"]
