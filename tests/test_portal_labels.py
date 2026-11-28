"""Portal label tests (spec §6.2-§6.4 / §13.2)."""
from __future__ import annotations

import numpy as np
import pytest

from gp_diffuser.safety.portal_geometry import (build_portal_set,
                                                ellipse_containment,
                                                extract_gt_portal_labels,
                                                points_inside_region)


def arc_regions(count: int = 5, radius: float = 0.35, half: float = 0.10):
    """Boxes along a quarter arc so the ordering is not axis aligned."""
    regions = []
    for i in range(count):
        angle = 0.5 * np.pi * i / max(1, count - 1)
        cx, cy = radius * np.cos(angle), radius * np.sin(angle)
        A = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
        b = np.array([cx + half, -cx + half, cy + half, -cy + half])
        regions.append({"A": A, "b": b, "anchor": i / max(1, count - 1),
                        "index": i})
    return regions


def test_curved_gt_labels_are_inside_their_ellipses_and_ordered():
    regions = arc_regions(5)
    portals = build_portal_set(regions)
    assert portals.valid, portals.failure_reason
    angles = np.linspace(0.0, 0.5 * np.pi, 200)
    gt = np.stack([0.35 * np.cos(angles), 0.35 * np.sin(angles)], axis=-1)
    labels = extract_gt_portal_labels(gt, portals)
    assert labels["valid"], labels["reason"]
    assert np.all(np.diff(labels["progress"]) > 0)
    assert labels["coverage"] == pytest.approx(1.0)
    for i in range(portals.num_portals):
        assert bool(ellipse_containment(portals.centers[i], portals.matrices[i],
                                        labels["xy"][i][None], tol=1e-6)[0])
        assert np.linalg.norm(labels["latents"][i]) <= 1.0 + 1e-6


def test_missed_portal_is_never_projected():
    regions = arc_regions(5)
    portals = build_portal_set(regions)
    angles = np.linspace(0.0, 0.1, 60)          # the GT stops right at the start
    gt = np.stack([0.35 * np.cos(angles), 0.35 * np.sin(angles)], axis=-1)
    labels = extract_gt_portal_labels(gt, portals)
    assert not labels["valid"]
    assert labels["reason"] == "gt_portal_miss"
    assert labels["miss_index"] >= 0
    # the label that was not found is left EMPTY (all zeros), not snapped to the
    # ellipse boundary (spec §6.3)
    assert float(np.linalg.norm(labels["xy"][labels["miss"]], axis=1).max()) == 0.0


def test_start_and_goal_membership_checks():
    regions = arc_regions(4)
    portals = build_portal_set(regions)
    start = portals.centers[0]
    goal = portals.centers[-1]
    assert float(points_inside_region(start[None], regions[0]["A"],
                                      regions[0]["b"])[0]) <= 0.0
    assert float(points_inside_region(goal[None], regions[-1]["A"],
                                      regions[-1]["b"])[0]) <= 0.0
    outside = np.array([[5.0, 5.0]])
    assert float(points_inside_region(outside, regions[0]["A"],
                                      regions[0]["b"])[0]) > 0.0
