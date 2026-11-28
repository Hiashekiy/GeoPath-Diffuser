"""Portal cache dataset for branch B (spec §4.4 / §6 / §11).

Batch shapes are only well defined when the Portal count is uniform, and the spec
allows exactly one way to get there: after filtering the VALID samples, use the
count the dataset itself supports -- never pad different Portal sequences into one
batch and pretend they mean the same thing (spec §4.4).

So this dataset picks ``num_portals`` as the most frequent valid count (or the
value the caller asks for), keeps only samples with exactly that count, and
reports how many samples (and why) it dropped.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

__all__ = ["PortalCacheDataset"]


class PortalCacheDataset(Dataset):
    """Valid Portal samples of one split with a single Portal count."""

    def __init__(self, cache: Dict[str, np.ndarray], num_portals: Optional[int] = None,
                 require_valid: bool = True):
        self.cache = cache
        self.valid = np.asarray(cache["valid"], dtype=bool)
        counts = np.asarray(cache["num_portals"], dtype=np.int64)
        candidates = counts[self.valid] if require_valid else counts
        if candidates.size == 0:
            raise ValueError("the Portal cache has no valid sample")
        if num_portals is None:
            values, freq = np.unique(candidates, return_counts=True)
            num_portals = int(values[int(np.argmax(freq))])
        self.num_portals = int(num_portals)
        indices = np.arange(len(counts))
        keep = counts == self.num_portals
        if require_valid:
            keep &= self.valid
        self.indices = indices[keep]
        self.dropped_invalid = int((~self.valid).sum())
        self.dropped_other_count = int((self.valid & (counts != self.num_portals)).sum())
        self.status_counts = self._status_counts()

    # ------------------------------------------------------------------ helpers
    def _status_counts(self) -> Dict[str, int]:
        status = np.asarray(self.cache.get("status", np.array([], dtype="U64")))
        if status.size == 0:
            return {}
        values, freq = np.unique(status, return_counts=True)
        return {str(v): int(f) for v, f in zip(values, freq)}

    def __len__(self) -> int:
        return int(self.indices.size)

    def sample_index(self, item: int) -> int:
        return int(self.indices[int(item)])

    def __getitem__(self, item: int) -> Dict[str, torch.Tensor]:
        i = self.sample_index(item)
        cache = self.cache
        n = int(cache["num_portals"][i])
        if n != self.num_portals:
            raise ValueError("sample %d has %d Portals, dataset fixes %d"
                             % (i, n, self.num_portals))
        return {
            "index": torch.tensor(i, dtype=torch.long),
            "latents_gt": torch.as_tensor(cache["portal_u_gt"][i, :n],
                                          dtype=torch.float32),
            "gt_points": torch.as_tensor(cache["portal_gt_xy"][i, :n],
                                         dtype=torch.float32),
            "centers": torch.as_tensor(cache["portal_center"][i, :n],
                                       dtype=torch.float32),
            "matrices": torch.as_tensor(cache["portal_B"][i, :n],
                                        dtype=torch.float32),
            "features": torch.as_tensor(cache["portal_feature"][i, :n],
                                        dtype=torch.float32),
            "progress": torch.as_tensor(cache["portal_progress"][i, :n],
                                        dtype=torch.float32),
            "start_goal": torch.as_tensor(cache["start_goal_scene"][i],
                                          dtype=torch.float32),
            "heading": torch.as_tensor(cache["heading"][i], dtype=torch.float32),
            "heading_valid": torch.as_tensor(cache["heading_valid"][i],
                                             dtype=torch.bool),
            "gt_spacing": torch.tensor(float(cache["gt_spacing_scene"][i]),
                                       dtype=torch.float32),
        }

    # ------------------------------------------------------------------ regions
    def regions(self, index: int) -> List[Dict]:
        """Ordered convex cells of one sample (for the certificate)."""
        cache = self.cache
        k = int(cache["num_cells"][index])
        A = np.asarray(cache["region_A"][index], dtype=np.float64)
        b = np.asarray(cache["region_b"][index], dtype=np.float64)
        mask = np.asarray(cache["region_mask"][index], dtype=bool)
        anchor = np.asarray(cache["region_anchor"][index], dtype=np.float64)
        regions = []
        for i in range(k):
            if not mask[i]:
                continue
            faces = A[i][np.isfinite(A[i]).all(axis=1) & np.isfinite(b[i])]
            rhs = b[i][np.isfinite(A[i]).all(axis=1) & np.isfinite(b[i])]
            regions.append({"A": faces, "b": rhs, "anchor": float(anchor[i]),
                            "index": len(regions)})
        return regions

    def summary(self) -> Dict:
        return {
            "samples": int(len(self)),
            "num_portals": int(self.num_portals),
            "dropped_invalid": int(self.dropped_invalid),
            "dropped_other_portal_count": int(self.dropped_other_count),
            "status_counts": self.status_counts,
        }
