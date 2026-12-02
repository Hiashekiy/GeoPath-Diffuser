import numpy as np
import pytest
import torch

from gp_diffuser.diffusion.clean_guidance import clean_prediction_guidance
from gp_diffuser.diffusion.ellipse_tube_guidance import (
    build_ellipse_tube, contraction_at_sigma, ellipse_tube_values)
from gp_diffuser.map_encoder.frozen_encoder import FrozenMapEncoder
from gp_diffuser.models.boundary import BoundaryDecoder
from gp_diffuser.safety.ellipse_validation import validate_ellipses
from gp_diffuser.safety.safety_features import SafetyConditionGenerator, load_pathsafe
from gp_diffuser.trajectory.bspline import BSplineCodec


def _tube(reference, ellipses, valid=None, samples=5):
    codec = BSplineCodec(degree=1, num_controls=3, curve_points=5)
    geometry = reference.new_tensor(ellipses)[None]
    if valid is None:
        valid = [True] * len(ellipses)
    return build_ellipse_tube(codec, reference, geometry, torch.tensor([valid]),
                              torch.linspace(0, 1, len(ellipses)), num_samples=samples)


def test_analytic_gradient_matches_finite_differences_and_backtracking():
    reference = torch.tensor([[[0., 0.], [1., 0.], [2., 0.]]], dtype=torch.double)
    controls = reference.clone()
    controls[0, 1, 1] = 0.8
    ellipses = [[0, 0, .6, .3, 0, 1], [1, 0, .7, .4, .6, .8],
                [2, 0, .6, .3, 1, 0]]
    tube = _tube(reference, ellipses, samples=17)
    loss, _, grad = ellipse_tube_values(controls, tube, 1.0, with_grad=True)
    for j in range(3):
        for d in range(2):
            delta = torch.zeros_like(controls)
            delta[0, j, d] = 1e-6
            plus = ellipse_tube_values(controls + delta, tube, 1.0)[0]
            minus = ellipse_tube_values(controls - delta, tube, 1.0)[0]
            assert grad[0, j, d].item() == pytest.approx(
                ((plus - minus) / 2e-6).item(), abs=1e-7)
    start_goal = controls[:, [0, -1]]
    accepted, stats = clean_prediction_guidance(
        controls, tube, BoundaryDecoder(), start_goal, step_size=20,
        ellipse_rho=1.0, max_delta_scene=0.1)
    assert stats["accepted"].item()
    assert stats["safe_loss_after"].item() < loss.item()
    assert stats["delta_max_scene"].item() <= 0.1 + 1e-12
    torch.testing.assert_close(accepted[:, [0, -1]], start_goal)


def test_fixed_order_endpoint_weights_and_invalid_station():
    reference = torch.tensor([[[0., 0.], [1., 0.], [2., 0.]]], dtype=torch.double)
    ellipses = [[0, 0, 1, 1, 1, 0], [50, 0, 1, 1, 1, 0], [1, 0, 1, 1, 1, 0]]
    tube = _tube(reference, ellipses)
    _, raw, _ = ellipse_tube_values(reference, tube, 1.0)
    assert raw[0, 2].item() == pytest.approx(48.0)
    assert raw[0, 0].item() == pytest.approx(-1.0, abs=2e-6)
    assert raw[0, 4].item() == pytest.approx(0.0, abs=1e-10)
    ellipses[1] = [float("nan")] * 6
    tube = _tube(reference, ellipses, valid=[True, False, True])
    assert tube.valid.tolist() == [[True, True, False, True, True]]
    loss, _, grad = ellipse_tube_values(reference, tube, 1.0, with_grad=True)
    assert loss.item() == pytest.approx(0.0, abs=1e-12)
    torch.testing.assert_close(grad, torch.zeros_like(grad), atol=1e-10, rtol=0)


def test_contained_off_center_controls_have_zero_gradient():
    controls = torch.tensor([[[0., .3], [1., .3], [2., .3]]], dtype=torch.double)
    ellipses = [[x, 0, 2, 1, 1, 0] for x in (0, 1, 2)]
    tube = _tube(controls, ellipses)
    loss, _, grad = ellipse_tube_values(controls, tube, 1.0, with_grad=True)
    assert loss.item() == 0
    assert torch.count_nonzero(grad) == 0


def test_soft_min_uses_barycentric_weights_between_stations():
    controls = torch.tensor([[[0., 0.], [1., 0.], [2., 0.]]], dtype=torch.double)
    tube = _tube(controls, [[0, 0, 1, 1, 1, 0], [2, 0, 1, 1, 1, 0]])
    _, raw, _ = ellipse_tube_values(controls, tube, 1.0)
    expected = -0.5 - 0.02 * np.log(0.75 + 0.25 * np.exp(-1.0 / 0.02))
    assert raw[0, 1].item() == pytest.approx(expected, abs=1e-10)
    assert raw[0, 2].item() == pytest.approx(0.0, abs=1e-10)


def test_contraction_uses_actual_noise_and_reaches_configured_endpoints():
    assert contraction_at_sigma(10, 10, 2) == (0.0, 1.5)
    assert contraction_at_sigma(2, 10, 2) == (1.0, 1.0)
    assert contraction_at_sigma(6, 10, 2)[1] == pytest.approx(1.1767767)
    assert contraction_at_sigma(0, 10, 2, rho_final=.9) == (1.0, .9)
    assert contraction_at_sigma(2, 2, 2) == (1.0, 1.0)


def test_validation_shrinks_axes_checks_map_bounds_and_reports_gaps():
    occupancy = np.zeros((12, 12))
    occupancy[5, 5] = 1
    predicted = [[3, 5, 2, .5, 1, 0], [8, 5, .5, .4, 1, 0],
                 [5, 5, 1, 1, 1, 0], [0, 0, 1, 1, 1, 0]]
    repaired, valid, stats = validate_ellipses(predicted, [True] * 4, occupancy, 1)
    assert valid.tolist() == [True, True, False, True]
    assert repaired[0, 2] == pytest.approx(1.5, abs=2e-6)
    assert repaired[0, 2] < 1.5
    assert repaired[0, 2] / repaired[0, 3] == 4
    assert repaired[3, 2] < .5
    assert stats == {"valid_count": 3, "shrunk_count": 2, "gap_pair_indices": [0],
                     "invalid_pair_indices": [1, 2]}


def test_pretrained_pathsafe_supports_128_queries_with_64_token_default(cfg):
    net = load_pathsafe(cfg)
    generator = SafetyConditionGenerator(net, num_queries=64, res_m=.25)
    occupancy = torch.zeros(1, 1, 32, 32)
    sdf = torch.ones_like(occupancy)
    t = torch.linspace(0, 1, 128).square()
    path = torch.stack((1 + 5 * t, 1 + 3 * t), dim=-1)[None]
    features = FrozenMapEncoder(net).encode(occupancy, sdf)
    guidance = generator(occupancy, sdf, path, features=features, num_queries=128)
    tokens = generator(occupancy, sdf, path, features=features)
    assert guidance["ellipse"].shape == (1, 128, 6)
    assert guidance["valid"].all()
    assert tokens["ellipse"].shape == (1, 64, 6)
    assert torch.isfinite(guidance["ellipse"]).all()
    steps = guidance["query"].diff(dim=1).norm(dim=-1)
    torch.testing.assert_close(steps, steps.mean().expand_as(steps), atol=2e-6, rtol=0)
