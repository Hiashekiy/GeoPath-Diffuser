"""Portal intersection / GT-label / certificate tests (spec §13.2)."""
from __future__ import annotations

import numpy as np
import pytest

from gp_diffuser.safety.portal_geometry import (PortalSet, affine_decode,
                                                build_portal_set,
                                                ellipse_containment,
                                                ellipse_feature,
                                                ellipse_inside_halfspaces,
                                                extract_gt_portal_labels,
                                                path_safety_certificate,
                                                project_to_unit_disk,
                                                region_intersection,
                                                regions_from_corridor,
                                                segment_ellipse_interval)


def box(cx: float, cy: float, half: float):
    """Axis-aligned box as ``(A, b)``."""
    A = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    b = np.array([cx + half, -cx + half, cy + half, -cy + half])
    return A, b


def regions_along_line(count: int, spacing: float = 0.1, half: float = 0.08):
    regions = []
    for i in range(count):
        A, b = box(0.0, -0.3 + i * spacing, half)
        regions.append({"A": A, "b": b, "anchor": i / max(1, count - 1),
                        "polygon": None, "source": "network", "index": i})
    return regions


# --------------------------------------------------------------------------- #
# intersections
# --------------------------------------------------------------------------- #
def test_intersection_with_positive_area():
    A_a, b_a = box(0.0, 0.0, 0.2)
    A_b, b_b = box(0.1, 0.0, 0.2)
    out = region_intersection(A_a, b_a, A_b, b_b)
    assert out["valid"]
    # x in [-0.1, 0.2] (width 0.3), y in [-0.2, 0.2] (height 0.4)
    assert out["area"] == pytest.approx(0.3 * 0.4, abs=1e-9)
    assert out["vertices"] is not None and len(out["vertices"]) == 4


def test_edge_contact_is_rejected():
    A_a, b_a = box(-0.2, 0.0, 0.2)      # x in [-0.4, 0.0]
    A_b, b_b = box(0.2, 0.0, 0.2)       # x in [0.0, 0.4]
    out = region_intersection(A_a, b_a, A_b, b_b)
    assert not out["valid"]
    assert out["reason"] in ("degenerate_intersection", "empty_intersection")
    assert out["area"] <= 1e-12


def test_point_contact_is_rejected():
    A_a, b_a = box(-0.2, -0.2, 0.2)
    A_b, b_b = box(0.2, 0.2, 0.2)
    out = region_intersection(A_a, b_a, A_b, b_b)
    assert not out["valid"]
    assert out["area"] <= 1e-12


def test_disjoint_regions_are_rejected():
    A_a, b_a = box(-0.5, 0.0, 0.1)
    A_b, b_b = box(0.5, 0.0, 0.1)
    out = region_intersection(A_a, b_a, A_b, b_b)
    assert not out["valid"]
    assert out["reason"] in ("degenerate_intersection", "empty_intersection")


def test_degenerate_polygon_input_is_rejected():
    A = np.array([[1.0, 0.0], [0.0, 1.0]])
    b = np.array([0.1, 0.1])
    out = region_intersection(A, b, A, b)
    assert not out["valid"] and out["reason"] == "not_enough_faces"


# --------------------------------------------------------------------------- #
# Portal set
# --------------------------------------------------------------------------- #
def test_portal_count_is_k_minus_one_and_ordered():
    portals = build_portal_set(regions_along_line(6))
    assert portals.valid, portals.failure_reason
    assert portals.num_portals == 5
    assert np.all(np.diff(portals.centers[:, 1]) > 0)
    assert np.all(portals.residuals <= 1e-4)
    assert portals.features.shape == (5, 6)


def test_single_region_has_no_portal():
    portals = build_portal_set(regions_along_line(1))
    assert not portals.valid
    assert portals.failure_reason == "not_enough_regions:1"
    assert portals.num_portals == 0


def test_disjoint_regions_invalidate_the_sample():
    regions = regions_along_line(2, half=0.02)
    regions[1]["A"], regions[1]["b"] = box(0.9, 0.9, 0.02)
    portals = build_portal_set(regions)
    assert not portals.valid
    assert portals.failure_reason.startswith("portal_0")


def test_ellipse_feature_round_trip():
    matrix = np.array([[0.04, 0.0], [0.0, 0.01]])
    feature = ellipse_feature(np.array([0.1, -0.2]), matrix)
    assert feature[0] == pytest.approx(0.1)
    assert feature[2] == pytest.approx(0.2, rel=1e-6)   # sqrt(0.04)
    assert feature[3] == pytest.approx(0.1, rel=1e-6)   # sqrt(0.01)
    assert feature[4] == pytest.approx(1.0, abs=1e-6)   # cos(0)
    assert feature[5] == pytest.approx(0.0, abs=1e-6)


def test_regions_from_corridor_refuses_bridges_and_skips():
    class Cell:
        def __init__(self):
            A, b = box(0.0, 0.0, 0.2)
            self.A, self.b, self.anchor_s, self.polygon = A, b, 0.0, None
            self.source, self.valid = "network", True

    class Corridor:
        def __init__(self, **kw):
            self.cells = [Cell(), Cell()]
            self.valid, self.failure_reason = True, None
            self.skipped_cells, self.bridge_cell_count = [], 0
            self.__dict__.update(kw)

    assert regions_from_corridor(Corridor())[1] is None
    assert regions_from_corridor(Corridor(bridge_cell_count=1))[1] == \
        "bridge_cells_present"
    assert regions_from_corridor(Corridor(skipped_cells=[1]))[1] == \
        "degenerate_cells_dropped"
    assert regions_from_corridor(Corridor(valid=False))[1].startswith(
        "corridor_invalid")


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #
def test_affine_decode_and_disk_projection():
    centers = np.array([[0.0, 0.0], [0.5, 0.5]])
    matrices = np.array([np.eye(2) * 0.1, np.eye(2) * 0.2])
    latents = np.array([[1.0, 0.0], [0.0, 0.5]])
    decoded = affine_decode(centers, matrices, latents)
    assert np.allclose(decoded, [[0.1, 0.0], [0.5, 0.6]])
    projected = project_to_unit_disk(np.array([[5.0, 0.0], [0.1, 0.0]]))
    assert np.linalg.norm(projected[0]) < 1.0
    assert np.allclose(projected[1], [0.1, 0.0])


def test_containment_and_halfspace_residual():
    center = np.array([0.0, 0.0])
    matrix = np.eye(2) * 0.1
    inside = np.array([[0.05, 0.05], [0.5, 0.0]])
    mask = ellipse_containment(center, matrix, inside)
    assert bool(mask[0]) and not bool(mask[1])
    A, b = box(0.0, 0.0, 0.2)
    assert ellipse_inside_halfspaces(center, matrix, A, b) < 0.0
    assert ellipse_inside_halfspaces(center, np.eye(2) * 0.5, A, b) > 0.0


def test_segment_ellipse_interval():
    center, matrix = np.array([0.0, 0.0]), np.eye(2) * 0.5
    interval = segment_ellipse_interval(np.array([-1.0, 0.0]),
                                        np.array([1.0, 0.0]), center, matrix)
    assert interval is not None
    lo, hi = interval
    assert lo == pytest.approx(0.25) and hi == pytest.approx(0.75)
    assert segment_ellipse_interval(np.array([2.0, 0.0]), np.array([3.0, 0.0]),
                                    center, matrix) is None


# --------------------------------------------------------------------------- #
# GT labels
# --------------------------------------------------------------------------- #
def test_gt_portal_labels_are_monotone():
    portals = build_portal_set(regions_along_line(6, spacing=0.1, half=0.1))
    assert portals.valid
    gt = np.stack([np.zeros(200), np.linspace(-0.32, 0.25, 200)], axis=-1)
    labels = extract_gt_portal_labels(gt, portals)
    assert labels["valid"], labels["reason"]
    assert np.all(np.diff(labels["progress"]) > 0)
    assert np.all(np.linalg.norm(labels["latents"], axis=1) <= 1.0 + 1e-6)
    assert labels["coverage"] == pytest.approx(1.0)


def test_gt_portal_miss_is_reported_not_projected():
    portals = build_portal_set(regions_along_line(4, spacing=0.1, half=0.08))
    assert portals.valid, portals.failure_reason
    # the GT stops before the first Portal ellipse (y >= -0.28) is entered
    gt = np.stack([np.zeros(50), np.linspace(-0.35, -0.30, 50)], axis=-1)
    labels = extract_gt_portal_labels(gt, portals)
    assert not labels["valid"]
    assert labels["reason"] == "gt_portal_miss"
    assert labels["miss_index"] == 0
    assert np.all(labels["miss"])


def test_gt_portal_order_violation_is_rejected(monkeypatch):
    """The monotone cursor guarantees ordering; the guard still has to fire.

    The cursor makes a *decreasing* label sequence impossible through the normal
    path, so the guard is exercised with a corrupted progress vector - the
    realistic failure mode (a GT polyline with a broken arc-length table).
    """
    big = np.eye(2) * 20.0
    portals = PortalSet(centers=np.array([[0.0, -0.2], [0.0, -0.1]]),
                        matrices=np.stack([big, big]),
                        features=np.zeros((2, 6)), progress=np.array([0.3, 0.6]),
                        residuals=np.zeros(2), intersection_area=np.ones(2),
                        regions=[{"A": np.eye(2), "b": np.ones(2), "anchor": 0.0},
                                 {"A": np.eye(2), "b": np.ones(2), "anchor": 0.5},
                                 {"A": np.eye(2), "b": np.ones(2), "anchor": 1.0}])
    gt = np.stack([np.zeros(200), np.linspace(-0.32, 0.1, 200)], axis=-1)
    import gp_diffuser.safety.portal_geometry as module

    def broken_progress(path):
        return np.linspace(1.0, 0.0, len(path))      # decreasing arc length

    monkeypatch.setattr(module, "_cumulative_progress", broken_progress)
    labels = module.extract_gt_portal_labels(gt, portals)
    assert not labels["valid"]
    assert labels["reason"] == "gt_portal_order_not_monotone"


# --------------------------------------------------------------------------- #
# certificate
# --------------------------------------------------------------------------- #
def test_path_certificate_accepts_a_path_inside_the_regions():
    portals = build_portal_set(regions_along_line(5, spacing=0.1, half=0.12))
    assert portals.valid
    path = np.concatenate([[[0.0, -0.36]], portals.centers, [[0.0, 0.1]]])
    out = path_safety_certificate(path, portals)
    assert out["ok"], out
    assert out["segments"] == len(portals.regions)


def test_path_certificate_rejects_a_point_outside_its_region():
    portals = build_portal_set(regions_along_line(5, spacing=0.1, half=0.12))
    path = np.concatenate([[[0.0, -0.36]], portals.centers, [[0.0, 0.1]]])
    path[2] = path[2] + np.array([0.5, 0.0])
    out = path_safety_certificate(path, portals)
    assert not out["ok"]
    assert out["worst_violation_scene"] > 0.0


def test_start_goal_membership_of_first_and_last_region():
    regions = regions_along_line(4, spacing=0.1, half=0.1)
    start, goal = np.array([0.0, -0.3]), np.array([0.0, 0.0])
    from gp_diffuser.safety.portal_geometry import points_inside_region

    assert float(points_inside_region(start[None], regions[0]["A"],
                                      regions[0]["b"])[0]) <= 0.0
    assert float(points_inside_region(goal[None], regions[-1]["A"],
                                      regions[-1]["b"])[0]) <= 0.0
    assert float(points_inside_region(np.array([[0.9, 0.9]]), regions[0]["A"],
                                      regions[0]["b"])[0]) > 0.0
