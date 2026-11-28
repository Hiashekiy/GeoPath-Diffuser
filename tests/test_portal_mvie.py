"""MVIE solver tests (spec §4.3 / §13.2)."""
from __future__ import annotations

import numpy as np
import pytest

from gp_diffuser.safety.portal_geometry import (ellipse_inside_halfspaces,
                                                env_info, solve_mvie,
                                                solver_available)

pytestmark = pytest.mark.skipif(not solver_available("CLARABEL"),
                                reason="CLARABEL is not installed")


def square(half: float = 1.0):
    A = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    return A, np.full(4, half)


def rectangle(half_x: float, half_y: float):
    A = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    return A, np.array([half_x, half_x, half_y, half_y])


def test_mvie_of_a_square_is_the_inscribed_disk():
    A, b = square(1.0)
    out = solve_mvie(A, b, margin=0.0, tol=1e-6)
    assert out["ok"], out["status"]
    assert np.allclose(out["center"], 0.0, atol=1e-5)
    eig = np.linalg.eigvalsh(out["matrix"])
    assert np.allclose(eig, 1.0, atol=1e-4)


def test_mvie_of_a_rectangle_uses_both_axes():
    A, b = rectangle(1.0, 0.25)
    out = solve_mvie(A, b, margin=0.0, tol=1e-6)
    assert out["ok"]
    # eigenvalues of B ARE the semi-axis lengths (a = 1, b = 0.25)
    eig = np.sort(np.linalg.eigvalsh(out["matrix"]))
    assert eig[0] == pytest.approx(0.25, rel=5e-3)
    assert eig[1] == pytest.approx(1.0, rel=1e-2)


def test_mvie_margin_is_respected_and_the_residual_is_reported():
    A, b = square(1.0)
    margin = 0.05
    out = solve_mvie(A, b, margin=margin, tol=1e-6)
    assert out["ok"]
    residual = ellipse_inside_halfspaces(out["center"], out["matrix"], A, b)
    # the ellipse stops at b - margin, so the plain support residual is negative
    assert residual <= -margin + 1e-4
    assert out["residual"] <= 0.0


def test_mvie_reports_failure_on_a_degenerate_constraint_set():
    A = np.array([[1.0, 0.0], [0.0, 1.0]])
    b = np.array([0.1, 0.1])
    out = solve_mvie(A, b)
    assert not out["ok"]
    assert out["status"] == "not_enough_faces"


def test_mvie_reports_failure_on_an_empty_polytope():
    # x <= -1 and x >= 1 : no feasible point at all
    A = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    b = np.array([-1.0, -1.0, 1.0, 1.0])
    out = solve_mvie(A, b)
    assert not out["ok"]
    assert out["center"] is None


def test_mvie_is_scale_invariant_to_unnormalised_faces():
    A, b = square(0.5)
    scaled = solve_mvie(A, b, tol=1e-6)
    A2 = A * np.array([[2.0], [3.0], [5.0], [7.0]])
    b2 = b * np.array([2.0, 3.0, 5.0, 7.0])
    other = solve_mvie(A2, b2, tol=1e-6)
    assert scaled["ok"] and other["ok"]
    assert np.allclose(np.linalg.eigvalsh(scaled["matrix"]),
                       np.linalg.eigvalsh(other["matrix"]), atol=1e-4)


def test_env_info_records_the_solver():
    info = env_info()
    assert info["cvxpy"]
    assert "CLARABEL" in [s.upper() for s in info["solvers"]]
