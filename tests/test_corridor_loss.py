"""Branch A corridor supervision tests (spec §2.2-§2.5)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from gp_diffuser.training.corridor_loss import (build_gt_corridor_table,
                                                corridor_violation,
                                                corridor_violation_stats,
                                                uniform_arclength_samples)


def free_occupancy(size: int = 64) -> torch.Tensor:
    return torch.zeros(1, 1, size, size)


def straight_curve(count: int = 16, length: float = 0.8) -> torch.Tensor:
    y = torch.linspace(-length / 2, length / 2, count)
    return torch.stack([torch.zeros_like(y), y], dim=-1)[None]


# --------------------------------------------------------------------------- #
# sampling
# --------------------------------------------------------------------------- #
def test_uniform_arclength_samples_are_uniform_and_monotone():
    curve = straight_curve()
    points, progress = uniform_arclength_samples(curve, 32)
    assert points.shape == (1, 32, 2)
    steps = torch.linalg.norm(points[0, 1:] - points[0, :-1], dim=-1)
    assert torch.allclose(steps, steps.mean(), atol=1e-5)
    assert bool((progress[0, 1:] > progress[0, :-1]).all())
    assert progress[0, 0].item() == pytest.approx(0.0, abs=1e-6)
    assert progress[0, -1].item() == pytest.approx(1.0, abs=1e-6)


def test_uniform_arclength_samples_are_differentiable():
    curve = straight_curve().clone().requires_grad_(True)
    points, _ = uniform_arclength_samples(curve, 16)
    points.sum().backward()
    assert curve.grad is not None and torch.isfinite(curve.grad).all()
    assert float(curve.grad.abs().sum()) > 0.0


def test_non_uniform_curve_sampling_skips_dense_regions():
    # 15 points crammed into the first tenth, 2 points in the last tenth
    dense = torch.stack([torch.zeros(15), torch.linspace(-0.5, -0.4, 15)], dim=-1)
    sparse = torch.stack([torch.zeros(2), torch.linspace(-0.4, 0.5, 2)], dim=-1)
    curve = torch.cat([dense, sparse[1:]], dim=0)[None]
    points, progress = uniform_arclength_samples(curve, 8)
    steps = torch.linalg.norm(points[0, 1:] - points[0, :-1], dim=-1)
    assert torch.allclose(steps, steps.mean(), atol=1e-5)
    assert progress.shape == (1, 8)


# --------------------------------------------------------------------------- #
# GT corridor tables
# --------------------------------------------------------------------------- #
def test_gt_corridor_table_covers_the_gt_path():
    gt = torch.cat([torch.zeros(32, 1), torch.linspace(-0.6, 0.6, 32)[:, None]],
                   dim=-1)
    table = build_gt_corridor_table(free_occupancy(), gt, num_regions=16)
    assert table["valid"], table["status"]
    assert table["cell_mask"].all()
    assert table["cell_A"].shape[0] == 16
    assert table["progress_lo"].shape == (16,)
    assert float(table["progress_lo"][0]) == 0.0
    assert float(table["progress_hi"][-1]) == pytest.approx(1.0)
    # increasing progress intervals
    assert np.all(np.diff(0.5 * (table["progress_lo"] + table["progress_hi"])) > 0)


def test_gt_corridor_table_marks_a_walled_path_invalid():
    occupancy = torch.zeros(1, 1, 64, 64)
    occupancy[0, 0, :, 30:34] = 1.0         # a wall across the path
    gt = torch.cat([torch.zeros(32, 1), torch.linspace(-0.6, 0.6, 32)[:, None]],
                   dim=-1)
    table = build_gt_corridor_table(occupancy, gt, num_regions=8,
                                    region_config={"obstacle_window_half": 0.2})
    # some anchors sit inside the wall -> their own cell cannot contain them
    assert not table["valid"]
    assert table["status"].startswith("invalid_region")
    assert table["invalid_regions"]


# --------------------------------------------------------------------------- #
# loss
# --------------------------------------------------------------------------- #
def _tables(table, batch: int = 1):
    def stack(key):
        return torch.as_tensor(np.stack([table[key]] * batch))
    return {"cell_A": stack("cell_A"), "cell_b": stack("cell_b"),
            "cell_mask": stack("cell_mask"),
            "progress_lo": stack("progress_lo"),
            "progress_hi": stack("progress_hi"),
            "valid": torch.tensor([bool(table["valid"])] * batch)}


def test_corridor_violation_is_zero_inside_and_positive_outside():
    gt = torch.cat([torch.zeros(32, 1), torch.linspace(-0.6, 0.6, 32)[:, None]],
                   dim=-1)
    table = build_gt_corridor_table(free_occupancy(), gt, num_regions=12)
    tables = _tables(table)
    inside = straight_curve().clone()
    loss_inside = corridor_violation(inside, tables, num_samples=64)
    assert float(loss_inside) == pytest.approx(0.0, abs=1e-9)

    outside = inside.clone()
    outside[0, :, 0] += 0.5          # push the whole curve sideways
    loss_outside = corridor_violation(outside, tables, num_samples=64)
    assert float(loss_outside) > 0.0
    stats = corridor_violation_stats(outside, tables, num_samples=64, scene_scale=32.0)
    assert stats["corridor_violation_fraction"] > 0.5
    assert stats["corridor_violation_max_m"] == pytest.approx(
        stats["corridor_violation_max_scene"] * 32.0, rel=1e-5)


def test_corridor_violation_gradient_reaches_the_curve():
    gt = torch.cat([torch.zeros(32, 1), torch.linspace(-0.6, 0.6, 32)[:, None]],
                   dim=-1)
    tables = _tables(build_gt_corridor_table(free_occupancy(), gt, num_regions=12))
    curve = straight_curve().clone()
    curve[0, :, 0] += 0.5
    curve.requires_grad_(True)
    loss = corridor_violation(curve, tables, num_samples=64)
    loss.backward()
    assert curve.grad is not None
    assert float(curve.grad.abs().sum()) > 0.0


def test_invalid_table_contributes_exactly_zero():
    gts = torch.cat([torch.zeros(32, 1), torch.linspace(-0.6, 0.6, 32)[:, None]],
                    dim=-1)
    occupancy = torch.zeros(1, 1, 64, 64)
    occupancy[0, 0, :, 30:34] = 1.0
    table = build_gt_corridor_table(occupancy, gts, num_regions=8,
                                    region_config={"obstacle_window_half": 0.2})
    assert not table["valid"]
    tables = _tables(table)
    curve = straight_curve().clone().requires_grad_(True)
    loss = corridor_violation(curve, tables, num_samples=32)
    assert float(loss.detach()) == pytest.approx(0.0)
    loss.backward()
    assert float(curve.grad.abs().sum()) == pytest.approx(0.0)


def test_batch_reduction_uses_only_valid_samples():
    gts = torch.cat([torch.zeros(32, 1), torch.linspace(-0.6, 0.6, 32)[:, None]],
                    dim=-1)
    table = build_gt_corridor_table(free_occupancy(), gts, num_regions=12)
    tables = _tables(table, batch=2)
    tables["valid"] = torch.tensor([True, False])
    curve = straight_curve().repeat(2, 1, 1)
    curve[0, :, 0] += 0.5
    curve[1, :, 0] += 5.0            # invalid sample: must not influence the mean
    per = corridor_violation(curve, tables, num_samples=32, reduction="none")
    assert float(per[1]) == pytest.approx(0.0)
    mean = corridor_violation(curve, tables, num_samples=32)
    assert float(mean) == pytest.approx(float(per[0]), rel=1e-5)
