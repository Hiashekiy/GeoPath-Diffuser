"""Geometric safety certificate tests (spec §8 / §13.4)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from gp_diffuser.safety.portal_geometry import (affine_decode, build_portal_set,
                                                path_safety_certificate,
                                                points_inside_region,
                                                project_to_unit_disk)


def regions_along_line(count: int = 5, spacing: float = 0.12, half: float = 0.10):
    regions = []
    for i in range(count):
        cy = -0.24 + i * spacing
        A = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
        b = np.array([half, half, cy + half, -cy + half])
        regions.append({"A": A, "b": b, "anchor": i / max(1, count - 1),
                        "index": i})
    return regions


def test_every_decoded_point_lies_in_both_adjacent_regions():
    regions = regions_along_line(5)
    portals = build_portal_set(regions)
    assert portals.valid
    rng = np.random.default_rng(0)
    latents = project_to_unit_disk(rng.normal(size=(200, portals.num_portals, 2)))
    points = affine_decode(portals.centers, portals.matrices, latents)
    for i in range(portals.num_portals):
        assert float(points_inside_region(points[:, i], regions[i]["A"],
                                          regions[i]["b"]).max()) <= 1e-9
        assert float(points_inside_region(points[:, i], regions[i + 1]["A"],
                                          regions[i + 1]["b"]).max()) <= 1e-9


def test_certificate_passes_for_all_in_disk_latents():
    regions = regions_along_line(5)
    portals = build_portal_set(regions)
    start = np.array([0.0, -0.30])
    goal = np.array([0.0, 0.30])
    rng = np.random.default_rng(1)
    for _ in range(20):
        latents = project_to_unit_disk(rng.normal(size=(portals.num_portals, 2)))
        points = affine_decode(portals.centers, portals.matrices, latents)
        path = np.concatenate([start[None], points, goal[None]])
        out = path_safety_certificate(path, portals)
        assert out["ok"], out
        assert out["segments"] == len(regions)


def test_certificate_detects_a_point_outside_its_region():
    regions = regions_along_line(4)
    portals = build_portal_set(regions)
    path = np.concatenate([[[0.0, -0.30]], portals.centers, [[0.0, 0.30]]])
    path[2] = path[2] + np.array([0.4, 0.0])
    out = path_safety_certificate(path, portals)
    assert not out["ok"]
    assert out["worst_violation_scene"] > 0.0
    assert any(not segment["ok"] for segment in out["per_segment"])


def test_certificate_rejects_a_path_with_the_wrong_length():
    regions = regions_along_line(4)
    portals = build_portal_set(regions)
    out = path_safety_certificate(np.zeros((3, 2)), portals)
    assert not out["ok"]
    assert out["reason"] == "segment_count_mismatch"


# --------------------------------------------------------------------------- #
# the real PathSafe chain (Stage B front end)
# --------------------------------------------------------------------------- #
def test_portal_geometry_from_a_guide_path(pipeline, cfg, sample):
    """Guide path -> ellipses -> cells -> portals, on a real frozen network."""
    from gp_diffuser.training.portal_cache import build_portal_geometry

    item, dataset = sample
    scene = dataset.raw_scene(0)
    occupancy = torch.as_tensor(np.asarray(scene["occupancy"], dtype=np.float32))
    sdf = torch.as_tensor(np.asarray(scene["sdf"], dtype=np.float32))
    guide = torch.as_tensor(np.asarray(item["path_gt_scene"], dtype=np.float32))
    cfg = dict(cfg)
    cfg["portal"] = {
        "corridor": {"min_overlap_ratio": 0.02},
        "geometry": {"mvie_margin_scene": 1.0e-3, "mvie_tol_scene": 1.0e-3},
    }
    out = build_portal_geometry(guide, occupancy, sdf, pipeline["safety_generator"],
                               pipeline["transform"], cfg, num_ellipses=32)
    assert out["num_cells"] >= 0
    if out["status"] is not None:
        # an invalid geometry is reported with a reason - never silently repaired
        assert isinstance(out["status"], str) and out["status"]
        return
    portals = out["portal"]
    assert portals is not None and portals.valid
    assert portals.num_portals == len(out["regions"]) - 1
    tol = 1.0e-3
    assert float(portals.residuals.max()) <= tol
    # every MVIE centre lies in both regions it separates (the §8 argument)
    for i in range(portals.num_portals):
        assert float(points_inside_region(portals.centers[i][None],
                                          out["regions"][i]["A"],
                                          out["regions"][i]["b"])[0]) <= 1e-6
        assert float(points_inside_region(portals.centers[i][None],
                                          out["regions"][i + 1]["A"],
                                          out["regions"][i + 1]["b"])[0]) <= 1e-6
