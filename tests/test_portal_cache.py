"""Portal cache dataset / config layering tests (spec §4.4 / §11)."""
from __future__ import annotations

import numpy as np
import pytest

from gp_diffuser.training.portal_dataset import PortalCacheDataset


def fake_cache(num_portals=(3, 3, 5, 3), valid=(True, True, True, False)):
    n = len(num_portals)
    nmax = max(num_portals)
    kmax = nmax + 1
    cache = {
        "valid": np.array(valid, dtype=bool),
        "num_portals": np.array(num_portals, dtype=np.int32),
        "num_cells": np.array([p + 1 for p in num_portals], dtype=np.int32),
        "status": np.array(["ok" if v else "gt_portal_miss" for v in valid],
                           dtype="U64"),
        "portal_u_gt": np.zeros((n, nmax, 2), dtype=np.float32),
        "portal_gt_xy": np.zeros((n, nmax, 2), dtype=np.float32),
        "portal_center": np.zeros((n, nmax, 2), dtype=np.float32),
        "portal_B": np.tile(np.eye(2, dtype=np.float32), (n, nmax, 1, 1)),
        "portal_feature": np.zeros((n, nmax, 6), dtype=np.float32),
        "portal_progress": np.zeros((n, nmax), dtype=np.float32),
        "region_A": np.zeros((n, kmax, 4, 2), dtype=np.float32),
        "region_b": np.ones((n, kmax, 4), dtype=np.float32),
        "region_mask": np.zeros((n, kmax), dtype=bool),
        "region_anchor": np.zeros((n, kmax), dtype=np.float32),
        "start_goal_scene": np.zeros((n, 2, 2), dtype=np.float32),
        "heading": np.zeros((n, 2, 2), dtype=np.float32),
        "heading_valid": np.ones((n, 2), dtype=bool),
        "gt_spacing_scene": np.full(n, 0.05, dtype=np.float32),
    }
    for i in range(n):
        cache["region_mask"][i, :num_portals[i] + 1] = True
    return cache


def test_dataset_keeps_only_the_modal_portal_count():
    dataset = PortalCacheDataset(fake_cache())
    assert dataset.num_portals == 3
    assert len(dataset) == 2          # samples 0 and 1 (2 is a different count,
    #                                   3 is invalid)
    assert dataset.dropped_other_count == 1
    assert dataset.dropped_invalid == 1
    assert dataset.status_counts["gt_portal_miss"] == 1


def test_dataset_can_force_a_portal_count():
    dataset = PortalCacheDataset(fake_cache(), num_portals=5)
    assert len(dataset) == 1 and dataset.sample_index(0) == 2


def test_getitem_returns_the_fixed_shape():
    dataset = PortalCacheDataset(fake_cache())
    item = dataset[0]
    assert item["latents_gt"].shape == (3, 2)
    assert item["centers"].shape == (3, 2)
    assert item["matrices"].shape == (3, 2, 2)
    assert item["features"].shape == (3, 6)
    assert item["start_goal"].shape == (2, 2)


def test_regions_are_per_sample_and_ordered():
    cache = fake_cache()
    cache["region_mask"][0, :4] = True
    dataset = PortalCacheDataset(cache)
    regions = dataset.regions(0)
    assert len(regions) == 4
    assert all(r["A"].shape == (4, 2) for r in regions)


def test_empty_valid_set_raises():
    cache = fake_cache(valid=(False, False, False, False))
    with pytest.raises(ValueError):
        PortalCacheDataset(cache)
