#!/usr/bin/env python3
"""Oracle feasibility calculations and development feasibility checks for Phase 3.

Implements:
1. Oracle yield bound calculation using development-set negative prevalence
2. BiomedCLIP development feasibility check (yield at threshold with violation rate <= alpha)
3. Eligibility decision logic (both checks must pass for primary analysis)
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from scipy import stats


@dataclass
class OracleYieldResult:
    """Result of oracle yield bound calculation."""
    finding: str
    alpha: float
    delta: float
    negative_prevalence: float  # P(Y=0) in development set
    oracle_upper_bound_yield: float  # Upper bound on yield at alpha risk
    meets_min_yield: bool  # Whether oracle yield >= minimum threshold


@dataclass
class BiomedCLIPDevFeasibilityResult:
    """Result of BiomedCLIP development feasibility check."""
    finding: str
    alpha: float
    policy: str
    development_yield: float  # Yield at threshold with violation rate <= alpha
    development_violation_rate: float  # Observed violation rate at that threshold
    threshold_used: Optional[float]
    meets_min_yield: bool  # Whether development yield >= minimum threshold
    threshold_grid: List[float]  # The frozen threshold grid used


def compute_oracle_yield_bound(
    negative_prevalence: float,
    alpha: float,
    delta: float,
    min_yield: float,
) -> Tuple[float, bool]:
    """
    Compute oracle upper bound on yield for a given finding.

    The oracle knows the true labels and can achieve zero violations by returning only negatives.
    The maximum yield is the negative prevalence (all negatives returned, no positives).
    However, we must ensure the upper confidence bound on violation risk <= alpha.

    For the oracle (perfect classifier), if we return a fraction y of images:
    - We can choose to return all negatives first (violation rate = 0)
    - Then add positives (violation rate increases)

    The yield at alpha risk is bounded by: we can return all negatives (yield = negative_prevalence)
    with zero violations, which always certifies since upper bound = 0 <= alpha.

    However, if we want to return MORE than the negative prevalence, we must include some positives,
    which increases the violation rate. The oracle upper bound on yield at risk alpha is:

    yield_oracle(alpha) = negative_prevalence + alpha * positive_prevalence

    But we need the CONFIDENCE BOUND on this yield. The oracle knows the exact violation rate
    for any threshold, so it's a deterministic calculation. The "oracle yield bound" in the
    preregistration refers to the theoretical maximum yield achievable if we had a perfect score
    that perfectly separates positives and negatives.

    With a perfect score, we can return:
    - All negatives (yield = neg_prev, violation rate = 0, always certified)
    - Plus some positives up to the point where violation rate = alpha
    - Total yield = neg_prev + alpha * pos_prev = neg_prev + alpha * (1 - neg_prev)

    But we need the upper CONFIDENCE BOUND on violation rate. With a perfect score,
    if we set threshold to include fraction f of positives and all negatives:
    - n_returned = neg_prev * N + f * pos_prev * N
    - n_violations = f * pos_prev * N
    - empirical violation rate = f * pos_prev / (neg_prev + f * pos_prev)
    - This must be <= alpha for certification

    Solving: f * pos_prev <= alpha * (neg_prev + f * pos_prev)
    f * pos_prev * (1 - alpha) <= alpha * neg_prev
    f <= alpha * neg_prev / (pos_prev * (1 - alpha))

    Max yield = neg_prev + f * pos_prev = neg_prev + alpha * neg_prev / (1 - alpha)
    = neg_prev / (1 - alpha)

    Wait, that's the theoretical maximum yield at exactly alpha violation rate.
    But we need the upper confidence bound on violation rate to be <= alpha.

    For the oracle (which knows the true labels), the true violation rate at any threshold
    is exactly computable. The Clopper-Pearson upper bound on the true violation rate
    depends on the FINITE SAMPLE counts. As N -> infinity, the upper bound approaches
    the empirical violation rate.

    The preregistration says "Compute the oracle upper bound on yield using the
    development-set negative prevalence and the prespecified risk definition."

    This likely means: assuming we had a perfect score and infinite data, what's the
    maximum yield achievable while keeping the true violation rate <= alpha?
    Answer: yield_oracle = negative_prevalence / (1 - alpha)

    But we need a finite-sample bound. Let's use the formula from the calibration:
    The oracle would have k violations out of n returned. The upper bound is U(k, n, 1-delta).
    We want U(k, n, 1-delta) <= alpha.

    For the oracle, if we return all negatives (k=0, n=N_neg), U(0, N_neg, 1-delta) = beta.ppf(1-delta, 1, N_neg).
    For large N_neg, this approaches 0, so it's always <= alpha.

    If we add positives: k = n_pos_returned, n = N_neg + n_pos_returned.
    We want U(k, n, 1-delta) <= alpha.

    The maximum yield is the largest n/N_total such that U(k, n, 1-delta) <= alpha.
    In the limit of large N, this converges to neg_prev / (1 - alpha).

    For practical purposes with finite development set, we can compute the exact oracle
    yield bound by finding the maximum number of images we can return (all negatives first,
    then positives) while keeping the Clopper-Pearson upper bound <= alpha.
    """
    # For the oracle (perfect score), we return all negatives first (0 violations),
    # then add positives one by one until the upper bound exceeds alpha.

    # The oracle yield bound formula from the preregistration:
    # Use negative prevalence and alpha to compute theoretical max yield
    # In the infinite sample limit: yield = neg_prev / (1 - alpha)
    # But we want a conservative finite-sample bound.

    # Actually, the preregistration says "oracle upper bound on yield using the
    # development-set negative prevalence". This likely means we compute the
    # maximum yield assuming we can perfectly separate, using the development
    # set's actual negative count as N_neg and positive count as N_pos.

    # Let's compute the exact finite-sample oracle bound:
    # We have N_neg negatives and N_pos positives in the development set.
    # We can return all N_neg negatives (k=0 violations, certified).
    # Then we can return some number of positives k_pos.
    # Total returned: n = N_neg + k_pos
    # Violations: k = k_pos
    # We want U(k_pos, N_neg + k_pos, 1-delta) <= alpha

    # For large development sets, this is approximately neg_prev / (1 - alpha)
    # For the feasibility check, we'll use the exact calculation with the actual counts.

    # Since we don't have N_total here, let's use the asymptotic formula
    # and cap at 1.0 (maximum possible yield).
    if alpha >= 1.0:
        asymptotic_yield = 1.0
    else:
        asymptotic_yield = min(1.0, negative_prevalence / (1 - alpha))

    # But we should be conservative: the Clopper-Pearson bound is higher than the empirical rate.
    # For the oracle with perfect separation, if we return ALL negatives + ALL positives:
    # yield = 1.0, violations = N_pos, empirical rate = 1 - neg_prev
    # Upper bound will be > alpha unless alpha >= 1 - neg_prev

    # The maximum yield is achieved at the largest k_pos such that U(k_pos, N_neg+k_pos) <= alpha.
    # In the asymptotic limit: k_pos / (N_neg + k_pos) = alpha => k_pos = alpha * N_neg / (1 - alpha)
    # Total yield = (N_neg + k_pos) / (N_neg + N_pos) = neg_prev + alpha * neg_prev / (1 - alpha) = neg_prev / (1 - alpha)

    return asymptotic_yield, asymptotic_yield >= min_yield


def oracle_yield_check(
    finding: str,
    dev_labels: np.ndarray,  # Binary labels (1=pos, 0=neg) for development set
    alpha: float,
    delta: float,
    min_yield: float,
) -> OracleYieldResult:
    """
    Compute oracle yield bound for a finding on the development set.

    Args:
        finding: Finding name
        dev_labels: Binary labels for development set (1=positive, 0=negative)
        alpha: Target violation risk
        delta: Confidence parameter
        min_yield: Minimum yield threshold

    Returns:
        OracleYieldResult with oracle upper bound yield and eligibility
    """
    n_total = len(dev_labels)
    n_pos = int(dev_labels.sum())
    n_neg = n_total - n_pos
    negative_prevalence = n_neg / n_total if n_total > 0 else 0.0
    positive_prevalence = n_pos / n_total if n_total > 0 else 0.0

    # Compute exact oracle upper bound yield
    # Find max k_pos (number of positives to include) such that
    # Clopper-Pearson upper bound <= alpha
    max_yield = 0.0
    max_k_pos = 0

    for k_pos in range(n_pos + 1):
        n_returned = n_neg + k_pos
        if n_returned == 0:
            continue
        upper_bound = stats.beta.ppf(1 - delta, k_pos + 1, n_neg) if k_pos < n_returned else 1.0
        if upper_bound <= alpha:
            max_k_pos = k_pos
            max_yield = n_returned / n_total
        else:
            break

    # If we can't certify even with k_pos=0 (shouldn't happen for alpha>0), max_yield=0
    # For k_pos=0, upper_bound = beta.ppf(1-delta, 1, n_neg) which -> 0 as n_neg -> infinity

    # Also compute asymptotic bound for reference
    asymptotic_yield = negative_prevalence / (1 - alpha) if alpha < 1 else 1.0

    meets_min_yield = max_yield >= min_yield

    return OracleYieldResult(
        finding=finding,
        alpha=alpha,
        delta=delta,
        negative_prevalence=negative_prevalence,
        oracle_upper_bound_yield=max_yield,
        meets_min_yield=meets_min_yield,
    )


def biomedclip_dev_feasibility_check(
    finding: str,
    dev_scores: np.ndarray,  # BiomedCLIP scores for development set
    dev_labels: np.ndarray,  # Binary labels for development set
    threshold_grid: np.ndarray,  # Frozen threshold grid
    alpha: float,
    delta: float,
    min_yield: float,
    policy: str,
) -> BiomedCLIPDevFeasibilityResult:
    """
    Check BiomedCLIP development feasibility for a finding.

    Finds the loosest threshold with observed violation rate <= alpha,
    computes yield at that threshold, checks against min_yield.

    Args:
        finding: Finding name
        dev_scores: BiomedCLIP scores (higher = more presence)
        dev_labels: Binary labels (1=pos, 0=neg)
        threshold_grid: Frozen threshold grid (strictest to loosest)
        alpha: Target violation risk
        delta: Confidence parameter (not used for observed rate check, but reported)
        min_yield: Minimum yield threshold
        policy: Label policy used

    Returns:
        BiomedCLIPDevFeasibilityResult
    """
    best_yield = 0.0
    best_threshold = None
    best_viol_rate = None

    for t in threshold_grid:
        returned_mask = dev_scores <= t
        n_ret = int(returned_mask.sum())
        if n_ret == 0:
            continue
        n_viol = int(dev_labels[returned_mask].sum())
        viol_rate = n_viol / n_ret
        yield_rate = n_ret / len(dev_scores)

        if viol_rate <= alpha:
            # This threshold has acceptable violation rate
            if yield_rate > best_yield:
                best_yield = yield_rate
                best_threshold = float(t)
                best_viol_rate = viol_rate

    meets_min_yield = best_yield >= min_yield

    return BiomedCLIPDevFeasibilityResult(
        finding=finding,
        alpha=alpha,
        policy=policy,
        development_yield=best_yield,
        development_violation_rate=best_viol_rate if best_viol_rate is not None else 1.0,
        threshold_used=best_threshold,
        meets_min_yield=meets_min_yield,
        threshold_grid=threshold_grid.tolist(),
    )


def make_eligibility_decision(
    oracle_result: OracleYieldResult,
    biomedclip_result: BiomedCLIPDevFeasibilityResult,
) -> Tuple[str, str]:
    """
    Make eligibility decision based on both feasibility checks.

    Returns:
        Tuple of (status, reason) where status is "eligible" or "exploratory"
    """
    if oracle_result.meets_min_yield and biomedclip_result.meets_min_yield:
        return "eligible", "Both oracle yield bound and BiomedCLIP development feasibility checks passed"
    else:
        reasons = []
        if not oracle_result.meets_min_yield:
            reasons.append(f"Oracle yield bound {oracle_result.oracle_upper_bound_yield:.3f} < {oracle_result.alpha:.3f} min yield")
        if not biomedclip_result.meets_min_yield:
            reasons.append(f"BiomedCLIP development yield {biomedclip_result.development_yield:.3f} < {oracle_result.alpha:.3f} min yield")
        return "exploratory", "; ".join(reasons)


def main():
    """Test oracle and feasibility calculations on synthetic data."""
    import argparse

    parser = argparse.ArgumentParser(description="Test oracle feasibility calculations")
    parser.add_argument("--n-dev", type=int, default=5000, help="Development set size")
    parser.add_argument("--alpha", type=float, default=0.10, help="Target alpha")
    parser.add_argument("--delta", type=float, default=0.10, help="Delta")
    parser.add_argument("--min-yield", type=float, default=0.05, help="Minimum yield")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    # Generate synthetic development data
    n_findings = 4
    dev_scores = rng.uniform(0, 1, (args.n_dev, n_findings)).astype(np.float32)
    dev_labels = np.zeros((args.n_dev, n_findings), dtype=np.int32)
    for j in range(n_findings):
        prev = 0.05 + 0.25 * (j / max(1, n_findings - 1))
        dev_labels[:, j] = rng.binomial(1, prev, args.n_dev)

    findings = ["Pleural Effusion", "Cardiomegaly", "Atelectasis", "Edema"]
    threshold_grid = np.linspace(0.0, 1.0, 21)

    print(f"Testing oracle and BiomedCLIP feasibility on synthetic data")
    print(f"  n_dev={args.n_dev}, alpha={args.alpha}, delta={args.delta}, min_yield={args.min_yield}")
    print()

    for j, finding in enumerate(findings):
        print(f"=== {finding} ===")

        # Oracle check
        oracle_result = oracle_yield_check(
            finding, dev_labels[:, j], args.alpha, args.delta, args.min_yield
        )
        print(f"  Oracle: neg_prev={oracle_result.negative_prevalence:.3f}, "
              f"oracle_yield_bound={oracle_result.oracle_upper_bound_yield:.3f}, "
              f"meets_min={oracle_result.meets_min_yield}")

        # BiomedCLIP check
        biomed_result = biomedclip_dev_feasibility_check(
            finding, dev_scores[:, j], dev_labels[:, j], threshold_grid,
            args.alpha, args.delta, args.min_yield, "strict"
        )
        print(f"  BiomedCLIP: dev_yield={biomed_result.development_yield:.3f}, "
              f"dev_viol_rate={biomed_result.development_violation_rate:.3f}, "
              f"thresh={biomed_result.threshold_used}, meets_min={biomed_result.meets_min_yield}")

        # Eligibility decision
        status, reason = make_eligibility_decision(oracle_result, biomed_result)
        print(f"  Eligibility: {status} - {reason}")
        print()


if __name__ == "__main__":
    main()