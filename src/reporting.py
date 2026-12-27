"""Reporting helpers for post-calibration analysis.

These functions are for DESCRIPTIVE reporting only (e.g., Rung 2 evaluation).
They are NOT used in the frozen calibration procedure.
"""

from typing import Tuple
from scipy import stats


def clopper_pearson_interval(k: int, n: int, confidence: float) -> Tuple[float, float]:
    """
    Compute two-sided Clopper-Pearson exact confidence interval for binomial proportion.

    This is a REPORTING-ONLY helper. The frozen calibration procedure uses
    one-sided Clopper-Pearson upper bounds via calibrate.clopper_pearson_upper_bound.

    Args:
        k: number of violations
        n: number of returned images
        confidence: confidence level (e.g., 0.95)

    Returns:
        (lower_bound, upper_bound) on true violation probability
    """
    if n == 0:
        return (0.0, 1.0)
    if k == 0:
        lower = 0.0
        upper = stats.beta.ppf((1 + confidence) / 2, 1, n)
    elif k == n:
        lower = stats.beta.ppf((1 - confidence) / 2, n, 1)
        upper = 1.0
    else:
        lower = stats.beta.ppf((1 - confidence) / 2, k, n - k + 1)
        upper = stats.beta.ppf((1 + confidence) / 2, k + 1, n - k)
    return (lower, upper)