"""Coverage of population intervals: how often the true field lies inside them."""

from __future__ import annotations

import numpy as np

from wf_stfm_rl.belief.population import weighted_quantiles


def interval_coverage(
    values: np.ndarray, weights: np.ndarray, theta_true: np.ndarray, levels=(0.5, 0.9), eps=1e-9
) -> dict:
    """values (P, E, d), weights (P, E), theta_true (E, d).

    Central intervals per field and coordinate. Returns {level: {"covered": (E, d) bool,
    "width": (E, d)}} and ``"valid"`` (E, d): the true value lies strictly inside the unit
    box. Truths on a bound (e.g. runoff y0 = 0 in every field) are covered only by a
    population with mass exactly on the bound, so coverage is scored on valid entries.
    """
    out = {"valid": (theta_true > eps) & (theta_true < 1 - eps)}
    for level in levels:
        lo, hi = weighted_quantiles(values, weights, [(1 - level) / 2, 1 - (1 - level) / 2])
        covered = (theta_true >= lo - eps) & (theta_true <= hi + eps)
        out[level] = {"covered": covered, "width": hi - lo}
    return out


def calibration_error(cov50: float, cov90: float) -> float:
    """|coverage - nominal| summed over the 50% and 90% intervals."""
    return abs(cov50 - 0.5) + abs(cov90 - 0.9)
