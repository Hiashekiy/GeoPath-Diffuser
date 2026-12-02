import numpy as np
import pytest
import torch

from gp_diffuser.diffusion.clean_guidance import clean_prediction_guidance
from gp_diffuser.diffusion.ellipse_tube_guidance import (
    ENERGY_METHODS, build_ellipse_tube, contraction_at_sigma,
    ellipse_nearest_point_distance, ellipse_tube_energy, ellipse_tube_values)
from gp_diffuser.map_encoder.frozen_encoder import FrozenMapEncoder
from gp_diffuser.models.boundary import BoundaryDecoder
from gp_diffuser.safety.ellipse_validation import validate_ellipses
from gp_diffuser.safety.safety_features import SafetyConditionGenerator, load_pathsafe
from gp_diffuser.trajectory.bspline import BSplineCodec


def _tube(reference, ellipses, valid=None, samples=5, temperature=0.02):
    codec = BSplineCodec(degree=1, num_controls=3, curve_points=5)
    geometry = reference.new_tensor(ellipses)[None]
    if valid is None:
        valid = [True] * len(ellipses)
    return build_ellipse_tube(codec, reference, geometry, torch.tensor([valid]),
                              torch.linspace(0, 1, len(ellipses)), num_samples=samples,
                              temperature=temperature)


#: the straight 0 -> 2 reference: with ``samples=5`` the curve points are x = 0,.5,1,1.5,2
_STRAIGHT = torch.tensor([[[0., 0.], [1., 0.], [2., 0.]]], dtype=torch.double)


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


# --------------------------------------------------------------------------- #
# union energies: containment, tie-break, gaps, invalid stations
# --------------------------------------------------------------------------- #
UNION_METHODS = ("union_gauge", "exact_euclidean_union")


def test_contained_points_have_zero_energy_for_the_union_methods():
    """A sample inside an adjacent ellipse is safe - the union energies say so."""
    ellipses = [[0.5, 0., 2., 2., 1, 0], [50., 0., 1., 1., 1, 0]]
    tube = _tube(_STRAIGHT, ellipses, temperature=0.5)
    for method in UNION_METHODS:
        energy = ellipse_tube_energy(_STRAIGHT, tube, 1.0, method=method, with_grad=True)
        assert float(energy.loss[0]) == 0.0
        assert torch.count_nonzero(energy.grad) == 0
        assert float(energy.coverage_fraction[0]) == 1.0


def test_legacy_softmin_can_flag_a_contained_point_that_the_union_does_not():
    """The documented Soft-Min defect, pinned down as a regression test.

    The query point is INSIDE ellipse 0 (gauge ``0.99`` with ``rho = 1``) but its
    barycentric weight on station 0 is only ``0.75``, so the temperature-scaled
    blend still pushes the reported excess above zero.  ``min(q_i, q_i+1)`` cannot
    do that.
    """
    ellipses = [[0.5, 0.99, 1., 1., 1, 0], [100., 0., 1., 1., 1, 0]]
    tube = _tube(_STRAIGHT, ellipses, temperature=0.5)
    legacy = ellipse_tube_energy(_STRAIGHT, tube, 1.0, method="softmin")
    assert float(legacy.raw[0, 1]) > 0.0
    for method in UNION_METHODS:
        energy = ellipse_tube_energy(_STRAIGHT, tube, 1.0, method=method)
        assert float(energy.raw[0, 1]) <= 0.0


def test_exact_tie_picks_one_branch_instead_of_averaging_opposing_gradients():
    """Two equidistant stations on opposite sides: the left branch wins, no cancellation.

    With ``rho = 0.5`` only the midpoint ``x = 1`` is outside both unit ellipses, so
    the total gradient isolates the tied sample.
    """
    ellipses = [[0., 0., 1., 1., 1, 0], [2., 0., 1., 1., 1, 0]]
    tube = _tube(_STRAIGHT, ellipses)
    for method in UNION_METHODS:
        energy = ellipse_tube_energy(_STRAIGHT, tube, 0.5, method=method, with_grad=True)
        assert int(energy.nearest_branch_ties[0]) == 1
        assert int(energy.selected[0, 2]) == 0, "an exact tie must resolve to the left"
        assert float(energy.raw[0, 2]) == pytest.approx(0.5)
        assert energy.grad[0, 1].norm().item() > 0.0
        assert float(energy.grad[0, 1, 0]) > 0.0, "the step points at the LEFT ellipse"
        assert float(energy.grad[0, 1, 1]) == pytest.approx(0.0, abs=1e-12)
    legacy = ellipse_tube_energy(_STRAIGHT, tube, 0.5, method="softmin", with_grad=True)
    assert float(legacy.raw[0, 2]) == pytest.approx(0.5)
    # the blend averages the two opposing branches, so the tied sample's own
    # contribution vanishes: the middle control point gets NO gradient at all
    assert float(legacy.grad[0, 1, 0]) == pytest.approx(0.0, abs=1e-12)


def test_a_point_in_the_gap_is_pushed_towards_the_nearest_ellipse():
    ellipses = [[0., 0., .4, .4, 1, 0], [2., 0., .4, .4, 1, 0]]
    tube = _tube(_STRAIGHT, ellipses)
    for method in UNION_METHODS:
        energy = ellipse_tube_energy(_STRAIGHT, tube, 1.0, method=method, with_grad=True)
        assert float(energy.raw[0, 2]) > 0.0, "a gap point is outside the union"
        assert int(energy.selected[0, 2]) == 0
        assert float(energy.grad[0, 1, 0]) > 0.0, "+x: towards the nearest (left) ellipse"


def test_invalid_station_falls_back_to_the_only_valid_neighbour():
    ellipses = [[0., 0., 1., 1., 1, 0], [100., 0., 1., 1., 1, 0]]
    tube = _tube(_STRAIGHT, ellipses, valid=[True, False])
    for method in UNION_METHODS:
        energy = ellipse_tube_energy(_STRAIGHT, tube, 1.0, method=method)
        assert not bool(energy.valid_pair[0, :, 1].any())
        assert not bool(energy.uncovered[0].any())
        assert float(energy.coverage_fraction[0]) == 1.0
        # every sample is judged against ellipse 0 only: x = 2 -> excess 1
        assert float(energy.raw[0, 4]) == pytest.approx(1.0, abs=1e-6)


def test_two_invalid_stations_are_uncovered_not_safe():
    ellipses = [[0., 0., 1., 1., 1, 0], [2., 0., 1., 1., 1, 0]]
    tube = _tube(_STRAIGHT, ellipses, valid=[False, False])
    assert not bool(tube.valid.any())
    for method in ENERGY_METHODS:
        energy = ellipse_tube_energy(_STRAIGHT, tube, 1.0, method=method, with_grad=True)
        assert float(energy.loss[0]) == 0.0
        assert bool(energy.uncovered[0].all())
        assert float(energy.coverage_fraction[0]) == 0.0
        assert int(energy.selected[0, 0]) == -1
        assert torch.count_nonzero(energy.grad) == 0


# --------------------------------------------------------------------------- #
# exact Euclidean nearest point: independent numerical reference
# --------------------------------------------------------------------------- #
def _brute_ellipse_distance(query, axes, rho):
    """Independent reference: minimise ``|q - (A cos t, B sin t)|`` over the boundary."""
    from scipy.optimize import minimize

    A, B = rho * axes[0], rho * axes[1]

    def cost(t):
        value = float(np.ravel(t)[0])
        return float(np.hypot(A * np.cos(value) - query[0], B * np.sin(value) - query[1]))

    return min(minimize(cost, [t0], method="Nelder-Mead",
                        options={"xatol": 1e-13, "fatol": 1e-15}).fun
               for t0 in np.linspace(0.0, 2 * np.pi, 8, endpoint=False))


@pytest.mark.parametrize("axes,rho,query", [
    ((1., 1.), 1.0, (1.2, 0.3)),          # circle
    ((2., .5), 1.0, (3.0, 0.1)),          # axis aligned
    ((10., .2), 1.0, (0.1, 1.5)),         # extreme aspect ratio
    ((1.5, .9), 1.5, (-2.4, 0.7)),        # expanded, negative side
    ((.3, .3), 2.0, (1.0, 1.0)),          # small circle, large rho
])
def test_nearest_point_distance_matches_a_numerical_reference(axes, rho, query):
    z = torch.tensor([query], dtype=torch.double)
    distance, nearest, outside = ellipse_nearest_point_distance(
        z, torch.tensor([axes], dtype=torch.double), rho)
    assert bool(outside[0])
    assert distance[0].item() == pytest.approx(_brute_ellipse_distance(query, axes, rho),
                                              rel=1e-7, abs=1e-9)
    assert np.linalg.norm(nearest[0].numpy() - np.array(query)) == pytest.approx(
        distance[0].item(), abs=1e-9), "the nearest point must be d away from the query"


@pytest.mark.parametrize("query", [(0., 0.), (0.5, 0.2), (1.0, 0.0), (-1.0, 0.0)])
def test_nearest_point_inside_the_filled_ellipse_is_exactly_zero(query):
    distance, _, outside = ellipse_nearest_point_distance(
        torch.tensor([query], dtype=torch.double),
        torch.tensor([[1., 1.]], dtype=torch.double), 1.0)
    assert not bool(outside[0])
    assert float(distance[0]) == 0.0


def test_rotated_ellipse_distance_is_rotation_invariant():
    """Rotating the whole scene by phi must not change any energy."""
    phi = 0.4
    rotation = torch.tensor([[np.cos(phi), -np.sin(phi)],
                             [np.sin(phi), np.cos(phi)]], dtype=torch.double)
    straight = _STRAIGHT.clone()
    straight[0, 1, 1] = 0.9
    axis_ellipses = [[0., 0., 2., .5, 1., 0.], [2., 0., 2., .5, 1., 0.]]
    rotated_ellipses = [[0., 0., 2., .5, np.cos(2 * phi), np.sin(2 * phi)],
                        [*(rotation.numpy() @ np.array([2., 0.])).tolist(),
                         2., .5, np.cos(2 * phi), np.sin(2 * phi)]]
    rotated_controls = (rotation @ straight[0].T).T[None]
    tube_axis = _tube(straight, axis_ellipses, samples=17)
    tube_rot = _tube(rotated_controls, rotated_ellipses, samples=17)
    for method in UNION_METHODS:
        a = ellipse_tube_energy(straight, tube_axis, 1.0, method=method)
        b = ellipse_tube_energy(rotated_controls, tube_rot, 1.0, method=method)
        torch.testing.assert_close(a.loss, b.loss, rtol=1e-9, atol=1e-12)
        torch.testing.assert_close(a.raw, b.raw, rtol=1e-9, atol=1e-12)
    assert torch.isfinite(tube_rot.basis).all()


def test_exact_euclidean_gradient_matches_finite_differences():
    controls = _STRAIGHT.clone()
    controls[0, 1, 1] = 0.6
    ellipses = [[0., 0., .6, .3, 0., 1.], [1., 0., .7, .4, .6, .8],
                [2., 0., .6, .3, 1., 0.]]
    tube = _tube(controls, ellipses, samples=17)
    energy = ellipse_tube_energy(controls, tube, 1.0,
                                 method="exact_euclidean_union", with_grad=True)
    assert float(energy.loss[0]) > 0.0
    for j in range(3):
        for d in range(2):
            delta = torch.zeros_like(controls)
            delta[0, j, d] = 1e-6
            plus = ellipse_tube_energy(controls + delta, tube, 1.0,
                                       method="exact_euclidean_union",
                                       with_grad=False).loss
            minus = ellipse_tube_energy(controls - delta, tube, 1.0,
                                        method="exact_euclidean_union",
                                        with_grad=False).loss
            assert energy.grad[0, j, d].item() == pytest.approx(
                float((plus - minus) / 2e-6), abs=1e-6)


def test_rho_expansion_and_length_scaling():
    """``rho`` expands the filled set; the distance is a length (it scales)."""
    z = torch.tensor([[1.2, 0.]], dtype=torch.double)
    axes = torch.tensor([[1., 1.]], dtype=torch.double)
    d1, _, out1 = ellipse_nearest_point_distance(z, axes, 1.0)
    d15, _, out15 = ellipse_nearest_point_distance(z, axes, 1.5)
    assert bool(out1[0]) and not bool(out15[0])
    assert float(d1[0]) == pytest.approx(0.2, abs=1e-9)
    assert float(d15[0]) == 0.0
    # scene -> metre is a pure scale factor: doubling every length doubles the distance
    d2, _, _ = ellipse_nearest_point_distance(2 * z, 2 * axes, 1.0)
    assert float(d2[0]) == pytest.approx(0.4, abs=1e-9)


@pytest.mark.parametrize("method", UNION_METHODS)
def test_endpoints_stay_fixed_and_backtracking_never_increases_the_energy(method):
    controls = _STRAIGHT.clone()
    controls[0, 1, 1] = 0.7
    ellipses = [[0., 0., .8, .8, 1., 0.], [2., 0., .8, .8, 1., 0.]]
    tube = _tube(controls, ellipses, samples=21)
    start_goal = controls[:, [0, -1]]
    guided, stats = clean_prediction_guidance(
        controls, tube, BoundaryDecoder(), start_goal, step_size=20.0,
        ellipse_rho=1.0, ellipse_method=method, max_delta_scene=0.1)
    assert bool(stats["accepted"][0])
    assert float(stats["safe_loss_after"]) < float(stats["safe_loss_before"])
    assert float(stats["delta_max_scene"]) <= 0.1 + 1e-12
    assert float(stats["applied_delta_max_scene"]) <= 0.1 + 1e-12
    assert float(stats["raw_delta_max_scene"]) >= float(stats["applied_delta_max_scene"])
    assert 0.0 < float(stats["clip_scale"]) <= 1.0
    assert torch.isfinite(stats["grad_nonzero_fraction"]).all()
    torch.testing.assert_close(guided[:, [0, -1]], start_goal)
    # and above the cap nothing moves
    frozen, uncapped = clean_prediction_guidance(
        controls, tube, BoundaryDecoder(), start_goal, step_size=20.0,
        ellipse_rho=1.0, ellipse_method=method, max_delta_scene=None)
    assert float(uncapped["applied_delta_max_scene"]) >= float(
        stats["applied_delta_max_scene"])
    assert torch.isfinite(frozen).all()


def test_energies_are_finite_on_every_device_available():
    controls = _STRAIGHT.clone()
    controls[0, 1, 1] = 0.6
    ellipses = [[0., 0., .6, .3, 0., 1.], [1., 0., .7, .4, .6, .8]]
    tube = _tube(controls, ellipses, samples=17)
    reference = {}
    for method in ENERGY_METHODS:
        energy = ellipse_tube_energy(controls, tube, 1.2, method=method, with_grad=True)
        assert torch.isfinite(energy.loss).all()
        assert torch.isfinite(energy.raw).all()
        assert torch.isfinite(energy.grad).all()
        reference[method] = (energy.loss.clone(), energy.raw.clone())
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    for method in ENERGY_METHODS:
        energy = ellipse_tube_energy(controls.cuda(), tube, 1.2, method=method,
                                     with_grad=True)
        assert torch.isfinite(energy.grad).all()
        torch.testing.assert_close(energy.loss.cpu(), reference[method][0],
                                   rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(energy.raw.cpu(), reference[method][1],
                                   rtol=1e-5, atol=1e-7)
