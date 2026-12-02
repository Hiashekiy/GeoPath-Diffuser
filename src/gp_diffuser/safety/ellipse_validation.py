"""Continuous ellipse checks against occupied grid squares in metres."""
import numpy as np
from scipy.optimize import minimize_scalar


def validate_ellipses(ellipses, valid, occupancy, res_m, shrink_iterations=20):
    """Certify full ellipses, uniformly shrink colliding axes, and report gaps."""
    from ellipsenet.geometry.exact import exact_clearance

    repaired = np.array(ellipses, dtype=np.float64, copy=True)
    valid = np.array(valid, dtype=bool, copy=True)
    shrunk = np.zeros_like(valid)
    occupancy = np.asarray(occupancy) > 0.5
    height, width = occupancy.shape
    if height != width:
        raise ValueError("PathSafe exact clearance requires a square occupancy grid")
    lower = -0.5 * res_m
    upper = (np.array([width, height]) - 0.5) * res_m
    shapes = np.zeros((len(repaired), 2, 2))
    for i in np.flatnonzero(valid):
        ellipse = repaired[i]
        center, axes = ellipse[:2], ellipse[2:4]
        if not np.isfinite(ellipse).all() or np.any(axes <= 0):
            valid[i] = False
            continue
        border = np.minimum(center - lower, upper - center)
        if np.any(border <= 0):
            valid[i] = False
            continue
        theta = 0.5 * np.arctan2(ellipse[5], ellipse[4])
        c, s = np.cos(theta), np.sin(theta)
        rotation = np.array([[c, -s], [s, c]])
        shape = (rotation * axes**2) @ rotation.T
        radii = np.sqrt(np.diag(shape))
        clear, min_q, _, _ = exact_clearance(shape, center, occupancy, res_m)
        if min_q <= 0:
            valid[i] = False
            continue
        if not clear or np.any(radii >= border):
            lo, hi = 0.0, 1.0
            for _ in range(shrink_iterations):
                mid = (lo + hi) / 2
                if np.all(mid * radii < border) and exact_clearance(
                        mid**2 * shape, center, occupancy, res_m)[0]:
                    lo = mid
                else:
                    hi = mid
            if lo == 0:
                valid[i] = False
                continue
            axes *= lo
            shape *= lo**2
            shrunk[i] = True
        shapes[i] = shape

    gaps = []
    invalid_pairs = []
    for i in range(len(repaired) - 1):
        if not (valid[i] and valid[i + 1]):
            invalid_pairs.append(i)
            continue
        delta = repaired[i + 1, :2] - repaired[i, :2]

        # The maximum ellipsoid contact function exceeds one iff disjoint.
        def negative_contact(weight):
            mixture = (1 - weight) * shapes[i] + weight * shapes[i + 1]
            return -weight * (1 - weight) * (delta @ np.linalg.solve(mixture, delta))

        contact = minimize_scalar(negative_contact, bounds=(0, 1), method="bounded")
        if -contact.fun > 1.0 + 1e-9:
            gaps.append(i)
    return repaired, valid, {"valid_count": int(valid.sum()),
                             "shrunk_count": int(shrunk.sum()),
                             "gap_pair_indices": gaps,
                             "invalid_pair_indices": invalid_pairs}
