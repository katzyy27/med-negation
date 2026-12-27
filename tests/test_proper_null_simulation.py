#!/usr/bin/env python3
"""
Proper null simulation: every nonempty candidate threshold has true violation risk = 0.15.
Tests whether the fixed-sequence CP procedure violates delta=0.10 when true risk > alpha.
"""

import numpy as np
from scipy import stats
from dataclasses import dataclass
from typing import List, Optional, Tuple
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.calibrate import (
    clopper_pearson_upper_bound,
    certify_threshold,
    select_threshold_fixed_sequence,
    compute_yield_and_violations,
    ThresholdGrid,
    CalibrationResult,
    run_calibration_single,
)

# =============================================================================
# Quantile Grid Construction (from amendment)
# =============================================================================

BIOMEDCLIP_QUANTILE_LEVELS = np.array([
    0.01, 0.02, 0.03, 0.04, 0.05,
    0.075, 0.10, 0.125, 0.15, 0.175, 0.20,
    0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70, 0.75, 0.80,
    0.85, 0.90, 0.925, 0.95, 0.975, 0.99
])

MIN_N_RETURNED = 50
MIN_GRID_LENGTH = 5


def build_biomedclip_quantile_grid(
    dev_scores: np.ndarray,
    quantile_levels: np.ndarray = BIOMEDCLIP_QUANTILE_LEVELS,
    min_n_returned: int = MIN_N_RETURNED,
) -> np.ndarray:
    """Build prespecified quantile grid from development scores."""
    raw_thresholds = np.percentile(dev_scores, quantile_levels * 100)
    thresholds = np.unique(raw_thresholds)
    thresholds = np.sort(thresholds)

    n_dev = len(dev_scores)
    if len(thresholds) > 0:
        n_ret_at_strictest = (dev_scores <= thresholds[0]).sum()
        if n_ret_at_strictest < min_n_returned:
            for q in quantile_levels:
                candidate_thresh = np.percentile(dev_scores, q * 100)
                n_ret = (dev_scores <= candidate_thresh).sum()
                if n_ret >= min_n_returned:
                    thresholds = np.array([t for t in thresholds if (dev_scores <= t).sum() >= min_n_returned])
                    if len(thresholds) == 0:
                        thresholds = np.array([candidate_thresh])
                    else:
                        thresholds = np.unique(np.concatenate([thresholds, [candidate_thresh]]))
                    thresholds = np.sort(thresholds)
                    break

    return thresholds.astype(np.float32)


# =============================================================================
# Proper Null Simulation: TRUE RISK = 0.15 AT EVERY NONEMPTY THRESHOLD
# =============================================================================

def generate_proper_null(
    n_dev: int,
    n_cal: int,
    true_risk: float = 0.15,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate data where EVERY threshold that returns images has violation probability = true_risk.

    This is achieved by: scores ~ Uniform[0,1], labels ~ Bernoulli(true_risk) INDEPENDENTLY of scores.
    """
    rng = np.random.default_rng(seed)

    # Development scores
    dev_scores = rng.uniform(0, 1, n_dev)
    dev_labels = rng.binomial(1, true_risk, n_dev)

    # Calibration scores (independent draw from same distribution)
    cal_scores = rng.uniform(0, 1, n_cal)
    cal_labels = rng.binomial(1, true_risk, n_cal)

    return dev_scores, dev_labels, cal_scores, cal_labels


@dataclass
class NullSimulationResult:
    scenario: str
    true_risk: float
    alpha: float
    delta: float
    n_reps: int
    false_certify_count: int
    false_certify_rate: float
    abstain_count: int
    abstain_rate: float
    ci_lower: float
    ci_upper: float
    mean_selected_threshold: float
    mean_yield: float


def run_null_simulation(
    scenario_name: str,
    true_risk: float,
    alpha: float = 0.10,
    delta: float = 0.10,
    n_reps: int = 1000,
    n_dev: int = 45000,
    n_cal: int = 9680,
) -> NullSimulationResult:
    """Run calibration over many independent seeds under proper null."""

    false_certify = 0
    abstained = 0
    selected_thresholds = []
    yields = []

    for rep in range(n_reps):
        seed = 20261106 + rep * 1000  # Deterministic, non-overlapping seeds

        dev_scores, dev_labels, cal_scores, cal_labels = generate_proper_null(
            n_dev, n_cal, true_risk, seed
        )

        # Build quantile grid from development scores
        grid = build_biomedclip_quantile_grid(dev_scores)

        if len(grid) < MIN_GRID_LENGTH:
            abstained += 1
            continue

        threshold_grid = ThresholdGrid(
            values=grid,
            source="BiomedCLIP",
            concept="test",
            description="Quantile grid from development"
        )

        result = run_calibration_single(
            cal_scores, cal_labels, threshold_grid, alpha, delta,
            "BiomedCLIP", "test"
        )

        if result.abstained:
            abstained += 1
        else:
            false_certify += 1
            selected_thresholds.append(result.selected_threshold)
            yields.append(result.yield_at_selected)

    false_certify_rate = false_certify / n_reps

    # Wilson score interval for binomial proportion (no statsmodels dependency)
    p = false_certify_rate
    n = n_reps
    z = stats.norm.ppf(0.95)
    denominator = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denominator
    half_width = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    ci_lower = max(0.0, centre - half_width)
    ci_upper = min(1.0, centre + half_width)

    return NullSimulationResult(
        scenario=scenario_name,
        true_risk=true_risk,
        alpha=alpha,
        delta=delta,
        n_reps=n_reps,
        false_certify_count=false_certify,
        false_certify_rate=false_certify_rate,
        abstain_count=abstained,
        abstain_rate=abstained / n_reps,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        mean_selected_threshold=np.mean(selected_thresholds) if selected_thresholds else np.nan,
        mean_yield=np.mean(yields) if yields else np.nan,
    )


# =============================================================================
# Compare with flawed simulation (original test)
# =============================================================================

def generate_flawed_null(
    n_dev: int,
    n_cal: int,
    true_risk: float,
    score_boundary: float = 0.5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Original flawed generator: r(t)=0 for t<boundary, r(t)=true_risk for t>=boundary.
    """
    rng = np.random.default_rng(seed)

    dev_scores = rng.uniform(0, 1, n_dev)
    dev_labels = np.zeros(n_dev, dtype=int)
    dev_returned = dev_scores >= score_boundary
    n_dev_ret = dev_returned.sum()
    dev_labels[dev_returned] = rng.binomial(1, true_risk, n_dev_ret)

    cal_scores = rng.uniform(0, 1, n_cal)
    cal_labels = np.zeros(n_cal, dtype=int)
    cal_returned = cal_scores >= score_boundary
    n_cal_ret = cal_returned.sum()
    cal_labels[cal_returned] = rng.binomial(1, true_risk, n_cal_ret)

    return dev_scores, dev_labels, cal_scores, cal_labels


def run_flawed_simulation(
    true_risk: float = 0.15,
    alpha: float = 0.10,
    delta: float = 0.10,
    n_reps: int = 1000,
    n_dev: int = 45000,
    n_cal: int = 9680,
) -> NullSimulationResult:
    """Run with flawed data generator."""

    false_certify = 0
    abstained = 0
    selected_thresholds = []
    yields = []

    for rep in range(n_reps):
        seed = 20261106 + rep * 1000

        dev_scores, dev_labels, cal_scores, cal_labels = generate_flawed_null(
            n_dev, n_cal, true_risk, 0.5, seed
        )

        grid = build_biomedclip_quantile_grid(dev_scores)

        if len(grid) < MIN_GRID_LENGTH:
            abstained += 1
            continue

        threshold_grid = ThresholdGrid(
            values=grid,
            source="BiomedCLIP",
            concept="test",
            description="Quantile grid from development"
        )

        result = run_calibration_single(
            cal_scores, cal_labels, threshold_grid, alpha, delta,
            "BiomedCLIP", "test"
        )

        if result.abstained:
            abstained += 1
        else:
            false_certify += 1
            selected_thresholds.append(result.selected_threshold)
            yields.append(result.yield_at_selected)

    false_certify_rate = false_certify / n_reps

    # Wilson score interval (no statsmodels dependency)
    p = false_certify_rate
    n = n_reps
    z = stats.norm.ppf(0.95)
    denominator = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denominator
    half_width = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    ci_lower = max(0.0, centre - half_width)
    ci_upper = min(1.0, centre + half_width)

    return NullSimulationResult(
        scenario="FLAWED: r(t)=0 for t<0.5, r(t)=0.15 for t>=0.5",
        true_risk=true_risk,
        alpha=alpha,
        delta=delta,
        n_reps=n_reps,
        false_certify_count=false_certify,
        false_certify_rate=false_certify_rate,
        abstain_count=abstained,
        abstain_rate=abstained / n_reps,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        mean_selected_threshold=np.mean(selected_thresholds) if selected_thresholds else np.nan,
        mean_yield=np.mean(yields) if yields else np.nan,
    )


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 70)
    print("PROPER NULL SIMULATION: TRUE RISK = 0.15 AT ALL NONEMPTY THRESHOLDS")
    print("=" * 70)
    print(f"True violation risk: 0.15 (alpha=0.10, delta=0.10)")
    print(f"Dev size: 45000, Cal size: 9680")
    print(f"Replications: 1000")
    print()

    # Run proper null
    print("Running PROPER null (independent scores & labels)...")
    proper = run_null_simulation(
        "PROPER: labels independent of scores, true_risk=0.15 everywhere",
        true_risk=0.15, alpha=0.10, delta=0.10, n_reps=1000
    )

    print(f"False-certification count: {proper.false_certify_count} / {proper.n_reps}")
    print(f"False-certification rate: {proper.false_certify_rate:.4f}")
    print(f"90% Wilson CI: [{proper.ci_lower:.4f}, {proper.ci_upper:.4f}]")
    print(f"Abstention rate: {proper.abstain_rate:.4f}")
    print(f"Mean selected threshold: {proper.mean_selected_threshold:.4f}")
    print(f"Mean yield: {proper.mean_yield:.4f}")
    print()

    # Check against delta
    if proper.ci_upper > 0.10:
        print(">>> BLOCKER: 90% CI upper bound EXCEEDS delta=0.10")
        print(">>> Procedure violates the nominal confidence guarantee under the null.")
    else:
        print(">>> OK: 90% CI upper bound within delta=0.10")

    print()

    # Run flawed for comparison
    print("Running FLAWED null (r(t)=0 for t<0.5, r(t)=0.15 for t>=0.5)...")
    flawed = run_flawed_simulation(
        true_risk=0.15, alpha=0.10, delta=0.10, n_reps=1000
    )

    print(f"False-certification count: {flawed.false_certify_count} / {flawed.n_reps}")
    print(f"False-certification rate: {flawed.false_certify_rate:.4f}")
    print(f"90% Wilson CI: [{flawed.ci_lower:.4f}, {flawed.ci_upper:.4f}]")
    print(f"Abstention rate: {flawed.abstain_rate:.4f}")
    print(f"Mean selected threshold: {flawed.mean_selected_threshold:.4f}")
    print(f"Mean yield: {flawed.mean_yield:.4f}")
    print()

    print("=" * 70)
    print("COMPARISON")
    print("=" * 70)
    print(f"Proper null false-cert rate:  {proper.false_certify_rate:.4f} (CI: [{proper.ci_lower:.4f}, {proper.ci_upper:.4f}])")
    print(f"Flawed null false-cert rate:  {flawed.false_certify_rate:.4f} (CI: [{flawed.ci_lower:.4f}, {flawed.ci_upper:.4f}])")
    print()
    print("EXPLANATION:")
    print("The flawed generator creates a score boundary at 0.5. Thresholds < 0.5 return")
    print("NO images (skipped by calibration). The first threshold that returns images")
    print("is at ~0.5, where true risk IS 0.15. But the grid continues to 0.99 where")
    print("the observed violation rate is just sampling noise around 0.15. With large n,")
    print("the CP upper bound at loose thresholds can drop below alpha=0.10 due to")
    print("the large n_returned, causing FALSE CERTIFICATION.")
    print()
    print("The proper null has violation risk 0.15 at ALL thresholds, correctly")
    print("simulating a case where the evidence score has NO discriminative power.")

    return proper, flawed


# =============================================================================
# Pytest entry points
# =============================================================================

def test_proper_null_false_certification_rate():
    """Test that proper null simulation has false-certification rate within delta=0.10."""
    result = run_null_simulation(
        "PROPER: labels independent of scores, true_risk=0.15 everywhere",
        true_risk=0.15, alpha=0.10, delta=0.10, n_reps=500  # Smaller for CI speed
    )

    # False certification rate should be well within delta
    assert result.false_certify_rate < 0.10, f"False cert rate {result.false_certify_rate:.4f} exceeds delta=0.10"
    # Upper CI should be within delta
    assert result.ci_upper < 0.10, f"90% CI upper {result.ci_upper:.4f} exceeds delta=0.10"


def test_flawed_null_shows_false_certification():
    """Demonstrate that flawed generator produces false certifications."""
    result = run_flawed_simulation(
        true_risk=0.15, alpha=0.10, delta=0.10, n_reps=500
    )

    # Flawed generator should show high false certification
    assert result.false_certify_rate > 0.5, f"Flawed generator should show high false cert, got {result.false_certify_rate:.4f}"


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])