#!/usr/bin/env python3
"""Exact-risk synthetic tests for the BiomedCLIP quantile-grid amendment.

Tests the proposed development-score-quantile grid with the fixed-sequence
calibration procedure under known true violation rates.
"""

import numpy as np
from scipy import stats
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any

# Import calibration functions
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
            # Search through quantile levels to find one that returns >= min_n_returned
            for q in quantile_levels:
                candidate_thresh = np.percentile(dev_scores, q * 100)
                n_ret = (dev_scores <= candidate_thresh).sum()
                if n_ret >= min_n_returned:
                    # Remove the too-strict threshold and insert the adjusted one
                    # (or just replace and re-unique-sort)
                    thresholds = np.array([t for t in thresholds if (dev_scores <= t).sum() >= min_n_returned])
                    if len(thresholds) == 0:
                        thresholds = np.array([candidate_thresh])
                    else:
                        # Ensure candidate_thresh is included
                        thresholds = np.unique(np.concatenate([thresholds, [candidate_thresh]]))
                    thresholds = np.sort(thresholds)
                    break
            # If no quantile level gives enough, keep original (will fail certification)

    return thresholds.astype(np.float32)


# =============================================================================
# Synthetic Data Generation with Known True Risk
# =============================================================================

def generate_synthetic_dev_and_cal(
    n_dev: int,
    n_cal: int,
    true_risk: float,
    score_boundary: float,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate synthetic development and calibration data with known true violation rate.

    Data generation:
    - Scores uniform in [0, 1] for both dev and cal
    - True r(t) = 0 for t < score_boundary (no images returned in this region)
    - True r(t) = true_risk for t >= score_boundary
    - This is achieved by: labels = 1 with prob true_risk when score >= boundary, else 0

    Returns:
        dev_scores, dev_labels, cal_scores, cal_labels
    """
    rng = np.random.default_rng(seed)

    # Development scores
    dev_scores = rng.uniform(0, 1, n_dev)
    dev_labels = np.zeros(n_dev, dtype=int)
    dev_returned = dev_scores >= score_boundary
    n_dev_ret = dev_returned.sum()
    dev_labels[dev_returned] = rng.binomial(1, true_risk, n_dev_ret)

    # Calibration scores (independent draw from same distribution)
    cal_scores = rng.uniform(0, 1, n_cal)
    cal_labels = np.zeros(n_cal, dtype=int)
    cal_returned = cal_scores >= score_boundary
    n_cal_ret = cal_returned.sum()
    cal_labels[cal_returned] = rng.binomial(1, true_risk, n_cal_ret)

    return dev_scores, dev_labels, cal_scores, cal_labels


def generate_synthetic_tied_scores(
    n_dev: int,
    n_cal: int,
    true_risk: float,
    n_unique_values: int = 10,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate synthetic data with many tied scores (few unique values).
    """
    rng = np.random.default_rng(seed)

    # Create discrete score levels
    score_levels = np.linspace(0.1, 0.9, n_unique_values)

    dev_scores = rng.choice(score_levels, n_dev)
    dev_labels = np.zeros(n_dev, dtype=int)
    # True risk applies to scores >= 0.5
    dev_returned = dev_scores >= 0.5
    n_dev_ret = dev_returned.sum()
    dev_labels[dev_returned] = rng.binomial(1, true_risk, n_dev_ret)

    cal_scores = rng.choice(score_levels, n_cal)
    cal_labels = np.zeros(n_cal, dtype=int)
    cal_returned = cal_scores >= 0.5
    n_cal_ret = cal_returned.sum()
    cal_labels[cal_returned] = rng.binomial(1, true_risk, n_cal_ret)

    return dev_scores, dev_labels, cal_scores, cal_labels


# =============================================================================
# Test Scenarios
# =============================================================================

@dataclass
class ScenarioResult:
    scenario_name: str
    true_risk: float
    alpha: float
    n_seeds: int
    certify_rate: float
    abstain_rate: float
    mean_selected_threshold: Optional[float]
    mean_yield: float
    mean_grid_length: float
    median_grid_length: float
    min_grid_length: int
    max_grid_length: int


def run_scenario(
    scenario_name: str,
    dev_scores_gen,
    true_risk: float,
    alpha: float = 0.10,
    delta: float = 0.10,
    n_seeds: int = 1000,
    n_dev: int = 45000,
    n_cal: int = 9680,
) -> ScenarioResult:
    """Run calibration over many seeds for a scenario."""

    certified_count = 0
    abstained_count = 0
    selected_thresholds = []
    yields = []
    grid_lengths = []

    for seed in range(n_seeds):
        dev_scores, dev_labels, cal_scores, cal_labels = dev_scores_gen(seed)

        # Build quantile grid from development scores
        grid = build_biomedclip_quantile_grid(dev_scores)
        grid_lengths.append(len(grid))

        if len(grid) < MIN_GRID_LENGTH:
            abstained_count += 1
            continue

        threshold_grid = ThresholdGrid(
            values=grid,
            source="BiomedCLIP",
            concept="test",
            description="Quantile grid from development"
        )

        # Run calibration
        result = run_calibration_single(
            cal_scores, cal_labels, threshold_grid, alpha, delta,
            "BiomedCLIP", "test"
        )

        if result.abstained:
            abstained_count += 1
        else:
            certified_count += 1
            selected_thresholds.append(result.selected_threshold)
            yields.append(result.yield_at_selected)

    certify_rate = certified_count / n_seeds
    abstain_rate = abstained_count / n_seeds
    mean_thresh = np.mean(selected_thresholds) if selected_thresholds else None
    mean_yield = np.mean(yields) if yields else 0.0

    return ScenarioResult(
        scenario_name=scenario_name,
        true_risk=true_risk,
        alpha=alpha,
        n_seeds=n_seeds,
        certify_rate=certify_rate,
        abstain_rate=abstain_rate,
        mean_selected_threshold=mean_thresh,
        mean_yield=mean_yield,
        mean_grid_length=np.mean(grid_lengths),
        median_grid_length=np.median(grid_lengths),
        min_grid_length=int(np.min(grid_lengths)),
        max_grid_length=int(np.max(grid_lengths)),
    )


def scenario_zero_return_strictest(seed: int):
    """Scenario: strictest threshold returns 0 images (all dev scores > first quantile)."""
    # Make all scores > 0.5, so first few quantiles return nothing
    rng = np.random.default_rng(seed)
    n_dev, n_cal = 45000, 9680
    dev_scores = rng.uniform(0.6, 1.0, n_dev)
    dev_labels = rng.binomial(1, 0.10, n_dev)  # Risk doesn't matter for zero-return
    cal_scores = rng.uniform(0.6, 1.0, n_cal)
    cal_labels = rng.binomial(1, 0.10, n_cal)
    return dev_scores, dev_labels, cal_scores, cal_labels


def scenario_risk_at_alpha(seed: int):
    """Scenario: true violation rate = alpha (0.10) for t >= boundary."""
    return generate_synthetic_dev_and_cal(45000, 9680, true_risk=0.10, score_boundary=0.5, seed=seed)


def scenario_risk_below_alpha(seed: int):
    """Scenario: true violation rate < alpha (0.05 < 0.10)."""
    return generate_synthetic_dev_and_cal(45000, 9680, true_risk=0.05, score_boundary=0.5, seed=seed)


def scenario_risk_above_alpha(seed: int):
    """Scenario: true violation rate > alpha (0.15 > 0.10)."""
    return generate_synthetic_dev_and_cal(45000, 9680, true_risk=0.15, score_boundary=0.5, seed=seed)


def scenario_tied_scores_risk_below_alpha(seed: int):
    """Scenario: many tied scores, true risk < alpha."""
    return generate_synthetic_tied_scores(45000, 9680, true_risk=0.05, n_unique_values=10, seed=seed)


def scenario_tied_scores_risk_at_alpha(seed: int):
    """Scenario: many tied scores, true risk = alpha."""
    return generate_synthetic_tied_scores(45000, 9680, true_risk=0.10, n_unique_values=10, seed=seed)


# =============================================================================
# Main Test Runner
# =============================================================================

def main():
    print("=" * 70)
    print("EXACT-RISK SYNTHETIC TESTS FOR QUANTILE-GRID AMENDMENT")
    print("=" * 70)
    print(f"Quantile levels: {len(BIOMEDCLIP_QUANTILE_LEVELS)} points")
    print(f"Min retrieval at strictest: {MIN_N_RETURNED}")
    print(f"Min grid length: {MIN_GRID_LENGTH}")
    print(f"Alpha: 0.10, Delta: 0.10")
    print(f"Dev size: 45000, Cal size: 9680")
    print()

    scenarios = [
        ("Zero-return at strictest", scenario_zero_return_strictest, 0.10),
        ("Risk = alpha (0.10)", scenario_risk_at_alpha, 0.10),
        ("Risk < alpha (0.05)", scenario_risk_below_alpha, 0.05),
        ("Risk > alpha (0.15)", scenario_risk_above_alpha, 0.15),
        ("Tied scores, risk < alpha", scenario_tied_scores_risk_below_alpha, 0.05),
        ("Tied scores, risk = alpha", scenario_tied_scores_risk_at_alpha, 0.10),
    ]

    results = []
    for name, gen_fn, true_risk in scenarios:
        print(f"Running: {name}...")
        result = run_scenario(name, gen_fn, true_risk, alpha=0.10, n_seeds=500)
        results.append(result)

        print(f"  Certify rate: {result.certify_rate:.3f}")
        print(f"  Abstain rate: {result.abstain_rate:.3f}")
        print(f"  Mean selected threshold: {result.mean_selected_threshold}")
        print(f"  Mean yield: {result.mean_yield:.4f}")
        print(f"  Grid length: mean={result.mean_grid_length:.1f}, "
              f"median={result.median_grid_length}, "
              f"min={result.min_grid_length}, max={result.max_grid_length}")
        print()

    # Summary table
    print("=" * 70)
    print("SUMMARY TABLE")
    print("=" * 70)
    print(f"{'Scenario':30s} | {'Certify':>7s} | {'Abstain':>7s} | {'MeanThresh':>10s} | {'MeanYield':>9s} | {'GridLen':>7s}")
    print("-" * 95)
    for r in results:
        thresh_str = f"{r.mean_selected_threshold:.3f}" if r.mean_selected_threshold is not None else "N/A"
        print(f"{r.scenario_name:30s} | {r.certify_rate:7.3f} | {r.abstain_rate:7.3f} | {thresh_str:>10s} | {r.mean_yield:9.4f} | {r.mean_grid_length:7.1f}")

    # Verification criteria
    print()
    print("=" * 70)
    print("VERIFICATION CRITERIA")
    print("=" * 70)

    # Scenario 1: Zero-return should not crash, should continue or abstain
    r1 = results[0]
    print(f"1. Zero-return at strictest: No crash OK (abstain_rate={r1.abstain_rate:.3f})")

    # Scenario 2: Risk = alpha should certify with high probability
    r2 = results[1]
    print(f"2. Risk = alpha: Certify rate = {r2.certify_rate:.3f} (expect high)")

    # Scenario 3: Risk < alpha should certify with good yield
    r3 = results[2]
    print(f"3. Risk < alpha: Certify rate = {r3.certify_rate:.3f}, Mean yield = {r3.mean_yield:.3f}")

    # Scenario 4: Risk > alpha should mostly abstain or select stricter
    r4 = results[3]
    print(f"4. Risk > alpha: Certify rate = {r4.certify_rate:.3f}, Abstain rate = {r4.abstain_rate:.3f}")

    # Scenario 5: Tied scores should not break grid
    r5 = results[4]
    print(f"5. Tied scores (risk < alpha): Grid len min={r5.min_grid_length}, "
          f"max={r5.max_grid_length}, certify={r5.certify_rate:.3f}")

    # Scenario 6: Tied scores at alpha
    r6 = results[5]
    print(f"6. Tied scores (risk = alpha): Grid len min={r6.min_grid_length}, "
          f"max={r6.max_grid_length}, certify={r6.certify_rate:.3f}")

    print()
    print("All synthetic tests completed.")

    return results


# =============================================================================
# Pytest-style test functions
# =============================================================================

def test_quantile_grid_zero_return_strictest():
    """Test quantile grid handles zero-return at strictest threshold."""
    # Use the zero-return scenario
    dev_scores, dev_labels, cal_scores, cal_labels = scenario_zero_return_strictest(42)
    grid = build_biomedclip_quantile_grid(dev_scores)

    # Grid should still be built (deduped)
    assert len(grid) > 0
    assert len(grid) == 29  # All quantiles unique in uniform data

    # Run calibration
    threshold_grid = ThresholdGrid(
        values=grid,
        source="BiomedCLIP",
        concept="test",
        description="Quantile grid from development"
    )
    result = run_calibration_single(
        cal_scores, cal_labels, threshold_grid, 0.10, 0.10,
        "BiomedCLIP", "test"
    )

    # Should either certify a later threshold or abstain
    # (doesn't crash)
    assert result.abstained or result.selected_threshold is not None


def test_quantile_grid_risk_at_alpha():
    """Test calibration certifies when true risk = alpha."""
    dev_scores, dev_labels, cal_scores, cal_labels = scenario_risk_at_alpha(42)
    grid = build_biomedclip_quantile_grid(dev_scores)

    threshold_grid = ThresholdGrid(
        values=grid,
        source="BiomedCLIP",
        concept="test",
        description="Quantile grid from development"
    )
    result = run_calibration_single(
        cal_scores, cal_labels, threshold_grid, 0.10, 0.10,
        "BiomedCLIP", "test"
    )

    # Should certify with high probability
    assert not result.abstained
    assert result.yield_at_selected > 0.5  # High yield expected


def test_quantile_grid_risk_below_alpha():
    """Test calibration certifies with good yield when true risk < alpha."""
    dev_scores, dev_labels, cal_scores, cal_labels = scenario_risk_below_alpha(42)
    grid = build_biomedclip_quantile_grid(dev_scores)

    threshold_grid = ThresholdGrid(
        values=grid,
        source="BiomedCLIP",
        concept="test",
        description="Quantile grid from development"
    )
    result = run_calibration_single(
        cal_scores, cal_labels, threshold_grid, 0.10, 0.10,
        "BiomedCLIP", "test"
    )

    assert not result.abstained
    assert result.yield_at_selected > 0.5


def test_quantile_grid_tied_scores():
    """Test quantile grid handles tied scores correctly."""
    dev_scores, dev_labels, cal_scores, cal_labels = scenario_tied_scores_risk_below_alpha(42)
    grid = build_biomedclip_quantile_grid(dev_scores)

    # Grid should be deduplicated
    assert len(grid) <= 10  # At most n_unique_values
    assert len(grid) >= 5   # Min grid length enforced

    threshold_grid = ThresholdGrid(
        values=grid,
        source="BiomedCLIP",
        concept="test",
        description="Quantile grid from development"
    )
    result = run_calibration_single(
        cal_scores, cal_labels, threshold_grid, 0.10, 0.10,
        "BiomedCLIP", "test"
    )

    # Should not crash
    assert result.abstained or result.selected_threshold is not None


def test_quantile_grid_min_retrieval_adjustment():
    """Test min_n_returned adjustment raises strictest threshold."""
    # Create dev scores where first quantile returns < 50 images
    # With 45000 dev images, 1st percentile (0.01) = ~450 images
    # But if we use very strict quantile levels...
    rng = np.random.default_rng(42)
    n_dev = 1000  # Small dev set for testing
    dev_scores = rng.uniform(0.8, 1.0, n_dev)  # All scores high
    dev_labels = np.zeros(n_dev, dtype=int)

    # Use custom quantile levels that start very low
    custom_qs = np.array([0.0001, 0.001, 0.01, 0.05, 0.1, 0.2, 0.5])
    grid = build_biomedclip_quantile_grid(dev_scores, quantile_levels=custom_qs, min_n_returned=50)

    # First threshold should be adjusted to return >= 50
    n_ret = (dev_scores <= grid[0]).sum()
    assert n_ret >= 50
    assert len(grid) > 0


def test_quantile_grid_deterministic():
    """Test quantile grid is deterministic given same dev scores."""
    dev_scores = np.random.default_rng(42).uniform(0, 1, 1000)

    grid1 = build_biomedclip_quantile_grid(dev_scores)
    grid2 = build_biomedclip_quantile_grid(dev_scores)

    assert np.array_equal(grid1, grid2)


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])