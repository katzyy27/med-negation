"""Calibration module for Stage A: exact-binomial fixed-sequence threshold selection.

Implements the calibration procedure from the formulation:
- For each source-concept-target (alpha), test thresholds in strict-to-loose order
- Use one-sided exact Clopper-Pearson upper confidence bound at confidence 1-delta
- Certify threshold t if U_t <= alpha (where U_t is the 1-delta upper bound on violation risk)
- Stop at first non-certification; select last certified threshold
- If first threshold fails, return ABSTAIN (no images returned)
- Threshold grids must be prespecified from development data or fixed values, NEVER from calibration data
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any
from scipy import stats


@dataclass
class CalibrationResult:
    """Result of calibration for one source-concept-target combination."""
    source: str  # "CLIP" or "YOLO"
    concept: str
    alpha: float  # target violation risk
    delta: float  # confidence parameter (1 - delta)
    selected_threshold: Optional[float]  # None means ABSTAIN
    selected_threshold_idx: Optional[int]  # index in threshold grid
    certified_thresholds: List[float]  # thresholds that passed
    failed_thresholds: List[float]  # thresholds that failed (including first failure)
    calibration_n: int  # number of calibration images
    calibration_positives: int  # number of positive images in calibration set
    yield_at_selected: float  # fraction of calibration images returned
    n_returned_at_selected: int  # number of images returned
    n_violations_at_selected: int  # number of violations among returned
    abstained: bool  # True if no threshold certified


@dataclass
class ThresholdGrid:
    """Prespecified threshold grid with metadata."""
    values: np.ndarray  # sorted strictest to loosest
    source: str
    concept: str
    description: str  # how grid was generated


def clopper_pearson_upper_bound(k: int, n: int, confidence: float) -> float:
    """
    Compute one-sided Clopper-Pearson exact upper confidence bound for binomial proportion.

    For k successes in n trials, returns U such that P(K >= k | p=U) = 1 - confidence/2
    Actually, the standard Clopper-Pearson upper bound uses:
    U = Beta.ppf(confidence, k+1, n-k)  for k < n
    U = 1.0 for k = n

    Args:
        k: number of violations (successes in binomial sense)
        n: number of returned images (trials)
        confidence: confidence level (e.g., 0.90 for delta=0.10)

    Returns:
        Upper bound on true violation probability
    """
    if n == 0:
        return 1.0  # No data -> no certification possible
    if k == n:
        return 1.0  # All returned are violations -> upper bound is 1
    if k == 0:
        # No violations observed
        return stats.beta.ppf(confidence, 1, n)
    # General case
    return stats.beta.ppf(confidence, k + 1, n - k)


def clopper_pearson_lower_bound(k: int, n: int, confidence: float) -> float:
    """
    Compute one-sided Clopper-Pearson exact lower confidence bound for binomial proportion.

    Args:
        k: number of violations
        n: number of returned images
        confidence: confidence level

    Returns:
        Lower bound on true violation probability
    """
    if n == 0:
        return 0.0
    if k == 0:
        return 0.0
    if k == n:
        return stats.beta.ppf(1 - confidence, n, 1)
    return stats.beta.ppf(1 - confidence, k, n - k + 1)


def certify_threshold(k: int, n: int, alpha: float, delta: float) -> bool:
    """
    Test if threshold t is certified: U_t <= alpha.

    H0: r(t) > alpha
    Reject H0 (certify) if upper bound U_t <= alpha

    Args:
        k: number of violations among returned
        n: number of returned images
        alpha: target violation risk
        delta: significance level (1 - confidence)

    Returns:
        True if certified (upper bound <= alpha)
    """
    if n == 0:
        return False  # Cannot certify threshold that returns no images
    confidence = 1.0 - delta
    upper_bound = clopper_pearson_upper_bound(k, n, confidence)
    return upper_bound <= alpha


def compute_yield_and_violations(scores: np.ndarray, labels: np.ndarray, threshold: float) -> Tuple[int, int, int]:
    """
    Compute number returned, violations, and total for a given threshold.

    Returns: (n_returned, n_violations, n_total_calibration)
    """
    returned_mask = scores <= threshold
    n_returned = int(returned_mask.sum())
    if n_returned == 0:
        return 0, 0, len(scores)
    n_violations = int(labels[returned_mask].sum())
    return n_returned, n_violations, len(scores)


def select_threshold_fixed_sequence(
    scores: np.ndarray,
    labels: np.ndarray,
    threshold_grid: np.ndarray,
    alpha: float,
    delta: float,
) -> Tuple[Optional[float], Optional[int], List[float], List[float], Dict]:
    """
    Fixed-sequence threshold selection: test in order, stop at first failure.

    Args:
        scores: presence scores for calibration images (higher = more presence)
        labels: binary labels (1 = concept present, 0 = absent)
        threshold_grid: array of candidate thresholds, strictest to loosest
        alpha: target violation risk
        delta: confidence parameter

    Returns:
        (selected_threshold, selected_idx, certified_list, failed_list, diagnostics)
        selected_threshold is None if ABSTAIN
    """
    certified = []
    failed = []
    diagnostics = []

    for idx, t in enumerate(threshold_grid):
        n_ret, n_viol, n_total = compute_yield_and_violations(scores, labels, t)
        certified_flag = certify_threshold(n_viol, n_ret, alpha, delta)

        diag = {
            "threshold": float(t),
            "index": idx,
            "n_returned": n_ret,
            "n_violations": n_viol,
            "n_total": n_total,
            "yield": n_ret / n_total if n_total > 0 else 0.0,
            "empirical_violation_rate": n_viol / n_ret if n_ret > 0 else None,
            "upper_bound": clopper_pearson_upper_bound(n_viol, n_ret, 1 - delta) if n_ret > 0 else 1.0,
            "certified": certified_flag,
        }
        diagnostics.append(diag)

        if certified_flag:
            certified.append(float(t))
        else:
            failed.append(float(t))
            # Stop at first failure (fixed-sequence rule)
            break

    # Select last certified threshold
    if len(certified) == 0:
        return None, None, certified, failed, {"diagnostics": diagnostics}

    selected_t = certified[-1]
    selected_idx = int(np.where(threshold_grid == selected_t)[0][0])

    return selected_t, selected_idx, certified, failed, {"diagnostics": diagnostics}


def generate_threshold_grid_from_development(
    dev_scores: np.ndarray,
    dev_labels: np.ndarray,
    source: str,
    concept: str,
    n_grid: int = 20,
    include_zero_for_yolo: bool = True,
) -> ThresholdGrid:
    """
    Generate prespecified threshold grid from development data (NOT calibration data).

    For CLIP: use quantiles of scores on development set
    For YOLO: use quantiles plus explicit t=0

    Args:
        dev_scores: scores on development set
        dev_labels: labels on development set
        source: "CLIP" or "YOLO"
        concept: concept name
        n_grid: number of threshold candidates
        include_zero_for_yolo: whether to include t=0 for YOLO

    Returns:
        ThresholdGrid with values sorted strictest to loosest
    """
    # Use quantiles of development scores
    # Strictest = lowest scores (most conservative filter)
    # Loosest = highest scores (most permissive)

    # Generate candidate thresholds from quantiles of dev scores
    quantiles = np.linspace(0, 100, n_grid + 2)[1:-1]  # exclude 0% and 100%
    thresholds = np.percentile(dev_scores, quantiles)
    thresholds = np.unique(thresholds)

    if source == "YOLO" and include_zero_for_yolo:
        # Ensure t=0 is included (strictest possible for YOLO)
        if 0.0 not in thresholds:
            thresholds = np.concatenate([[0.0], thresholds])
        thresholds = np.unique(thresholds)

    # Sort strictest to loosest (lowest to highest)
    thresholds = np.sort(thresholds)

    desc = f"Quantile grid from development set ({n_grid} points"
    if source == "YOLO" and include_zero_for_yolo:
        desc += " + t=0"
    desc += ")"

    return ThresholdGrid(
        values=thresholds,
        source=source,
        concept=concept,
        description=desc,
    )


def generate_fixed_threshold_grid(
    source: str,
    concept: str,
) -> ThresholdGrid:
    """
    Generate fixed absolute threshold grid (not data-dependent).

    This is an alternative to development-set quantile grids.
    The grid must be frozen before calibration labels are inspected.
    """
    if source in ("CLIP", "BiomedCLIP"):
        # CLIP/BiomedCLIP cosine similarities are in [-1, 1], but typically [0, 1] for presence
        # Use fixed grid from 0.0 to 1.0
        thresholds = np.linspace(0.0, 1.0, 21)
    elif source == "YOLO":
        # YOLO scores are in [0, 1], with many zeros
        thresholds = np.concatenate([
            [0.0],
            np.linspace(0.05, 1.0, 20)
        ])
    else:
        raise ValueError(f"Unknown source: {source}")

    thresholds = np.unique(np.sort(thresholds))

    return ThresholdGrid(
        values=thresholds,
        source=source,
        concept=concept,
        description=f"Fixed absolute grid for {source} {concept}",
    )


def run_calibration_single(
    cal_scores: np.ndarray,
    cal_labels: np.ndarray,
    threshold_grid: ThresholdGrid,
    alpha: float,
    delta: float,
    source: str,
    concept: str,
) -> CalibrationResult:
    """
    Run calibration for a single source-concept-target combination.

    Args:
        cal_scores: presence scores for calibration images
        cal_labels: binary labels for calibration images
        threshold_grid: prespecified threshold grid
        alpha: target violation risk
        delta: confidence parameter
        source: evidence source name
        concept: concept name

    Returns:
        CalibrationResult
    """
    selected_t, selected_idx, certified, failed, diag_info = select_threshold_fixed_sequence(
        cal_scores, cal_labels, threshold_grid.values, alpha, delta
    )

    diagnostics = diag_info["diagnostics"]

    # Compute yield and violations at selected threshold
    if selected_t is not None:
        n_ret, n_viol, n_total = compute_yield_and_violations(cal_scores, cal_labels, selected_t)
        yield_at_selected = n_ret / n_total
        abstained = False
    else:
        n_ret = n_viol = n_total = 0
        yield_at_selected = 0.0
        abstained = True

    return CalibrationResult(
        source=source,
        concept=concept,
        alpha=alpha,
        delta=delta,
        selected_threshold=selected_t,
        selected_threshold_idx=selected_idx,
        certified_thresholds=certified,
        failed_thresholds=failed,
        calibration_n=len(cal_scores),
        calibration_positives=int(cal_labels.sum()),
        yield_at_selected=yield_at_selected,
        n_returned_at_selected=n_ret,
        n_violations_at_selected=n_viol,
        abstained=abstained,
    )


# ============================================================================
# Synthetic data generators for unit tests
# ============================================================================

def generate_synthetic_calibration_data(
    n_images: int,
    true_violation_rate: float,
    score_threshold: float,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic calibration data with known violation rate.

    Creates scores and labels such that:
    - Images with score <= score_threshold have violation probability = true_violation_rate
    - Images with score > score_threshold have violation probability = 0 (conservative)

    This allows exact computation of true r(t) for testing.

    Returns:
        (scores, labels)
    """
    rng = np.random.default_rng(seed)

    # Generate scores uniformly in [0, 1]
    scores = rng.uniform(0, 1, n_images)

    # Generate labels based on true violation rate for returned images
    labels = np.zeros(n_images, dtype=int)
    returned_mask = scores <= score_threshold
    n_returned = returned_mask.sum()

    # Violations among returned follow Bernoulli(true_violation_rate)
    violations = rng.binomial(1, true_violation_rate, n_returned)
    labels[returned_mask] = violations

    # Non-returned have no violations (perfect filter above threshold)
    # This makes true r(t) = true_violation_rate for t >= score_threshold
    # and r(t) = 0 for t < score_threshold (since no images returned)

    return scores, labels


def compute_true_violation_rate(
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float,
) -> Optional[float]:
    """
    Compute true violation rate for a threshold on synthetic data.

    Returns None if no images returned.
    """
    returned = scores <= threshold
    n_ret = returned.sum()
    if n_ret == 0:
        return None
    return labels[returned].mean()


def verify_calibration_on_synthetic(
    n_images: int = 2000,
    true_risk: float = 0.05,
    alpha: float = 0.05,
    delta: float = 0.10,
    score_threshold: float = 0.5,
    seed: int = 42,
    grid_start: float = 0.1,
) -> Dict[str, Any]:
    """
    Verify calibration procedure on synthetic data with known true risk.

    Under the data generation:
    - True r(t) = true_risk for t >= score_threshold
    - True r(t) = 0 for t < score_threshold (no images returned)

    We generate a grid around score_threshold and check if calibration
    correctly certifies/does not certify.
    """
    scores, labels = generate_synthetic_calibration_data(
        n_images, true_risk, score_threshold, seed
    )

    # Create threshold grid starting from grid_start (to ensure enough samples)
    grid = np.linspace(grid_start, 0.9, 17)
    threshold_grid = ThresholdGrid(
        values=grid,
        source="synthetic",
        concept="test",
        description="Uniform grid for synthetic test",
    )

    result = run_calibration_single(
        scores, labels, threshold_grid, alpha, delta,
        "synthetic", "test"
    )

    # Check: for thresholds < score_threshold, no images returned -> not certified
    # For thresholds >= score_threshold, r(t) = true_risk
    # If true_risk <= alpha, these should be certified (with high probability)
    # If true_risk > alpha, these should NOT be certified

    return {
        "result": result,
        "scores": scores,
        "labels": labels,
        "true_risk": true_risk,
        "alpha": alpha,
        "delta": delta,
    }


# ============================================================================
# Main entry point for calibration runs
# ============================================================================

def main():
    """CLI for testing calibration module."""
    import argparse

    parser = argparse.ArgumentParser(description="Test calibration on synthetic data")
    parser.add_argument("--n-images", type=int, default=2000, help="Calibration set size")
    parser.add_argument("--true-risk", type=float, default=0.05, help="True violation rate")
    parser.add_argument("--alpha", type=float, default=0.05, help="Target alpha")
    parser.add_argument("--delta", type=float, default=0.10, help="Delta (1 - confidence)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    print(f"Testing calibration on synthetic data...")
    print(f"  n_images={args.n_images}, true_risk={args.true_risk}, alpha={args.alpha}, delta={args.delta}")

    # Use a grid that starts high enough to have sufficient samples
    # For true_risk=0.03 and n=2000, we want first threshold to return ~500+ images
    # So threshold should be around 0.25 or higher
    result = verify_calibration_on_synthetic(
        n_images=args.n_images,
        true_risk=args.true_risk,
        alpha=args.alpha,
        delta=args.delta,
        score_threshold=0.5,
        seed=args.seed,
        grid_start=0.3,  # Start grid at 0.3 to ensure enough samples
    )

    cal_result = result["result"]
    print(f"\nCalibration Result:")
    print(f"  Selected threshold: {cal_result.selected_threshold}")
    print(f"  Selected index: {cal_result.selected_threshold_idx}")
    print(f"  Certified thresholds: {cal_result.certified_thresholds}")
    print(f"  Failed thresholds: {cal_result.failed_thresholds}")
    print(f"  Yield at selected: {cal_result.yield_at_selected:.4f}")
    print(f"  N returned: {cal_result.n_returned_at_selected}")
    print(f"  N violations: {cal_result.n_violations_at_selected}")
    print(f"  Abstained: {cal_result.abstained}")

    # Verify expected behavior
    if args.true_risk <= args.alpha:
        print(f"\nExpected: true_risk ({args.true_risk}) <= alpha ({args.alpha}) -> should certify")
        if not cal_result.abstained:
            print("  PASS: Did not abstain")
        else:
            print("  FAIL: Abstained when should have certified")
    else:
        print(f"\nExpected: true_risk ({args.true_risk}) > alpha ({args.alpha}) -> may abstain or select stricter")
        if cal_result.abstained:
            print("  PASS: Abstained when true_risk > alpha")
        else:
            print("  Note: Selected threshold (may be stricter than true boundary)")


if __name__ == "__main__":
    main()