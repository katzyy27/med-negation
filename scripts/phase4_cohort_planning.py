#!/usr/bin/env python3
"""
Phase 4 MIMIC External Transfer Cohort Size Planning Calculations v0.4
=======================================================================
Exact binomial calculations for cohort size decision support.
All calculations are hypothetical planning assumptions — NOT MIMIC outcomes.

Highly optimized using vectorized operations and direct threshold calculation.
"""

import math
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
from scipy.stats import beta, binom
import numpy as np


# =============================================================================
# FROZEN PARAMETERS FROM CHEXPERT CALIBRATION
# =============================================================================

FROZEN_THRESHOLDS = {
    'Pleural Effusion': 0.4199945032596588,
    'Cardiomegaly': 0.9083016514778137,
    'Edema': 0.621562659740448,
}

# CheXpert blank-as-negative return yields (planning assumptions)
PLANNING_YIELDS = {
    'Pleural Effusion': 0.40,
    'Cardiomegaly': 0.80,
    'Edema': 0.50,
}

# Sensitivity yield scenarios
YIELD_SENSITIVITY = {
    'Pleural Effusion': [0.20, 0.30, 0.40],
    'Cardiomegaly': [0.60, 0.70, 0.80],
    'Edema': [0.40, 0.45, 0.50],
}

# True violation rates for planning
PLANNING_TRUE_RATES = [0.07, 0.08, 0.09, 0.10]

# Statistical parameters
ALPHA = 0.10
DELTA = 0.10
MIN_RETURNED_FOR_SUPPORTED = 30

# Maximum N to search (practical upper bound for MIMIC)
MAX_N_SEARCH = 8000


# =============================================================================
# EXACT BINOMIAL FUNCTIONS - OPTIMIZED
# =============================================================================

# Cache: (delta, alpha, n_ret) -> max_v
# Lazy computation with memoization to avoid heavy precomputation at import
_MAX_VIOL_CACHE = {}


def max_viol_for_supported(n_ret: int, delta: float = DELTA, alpha: float = ALPHA) -> int:
    """Maximum violations compatible with CP upper bound <= alpha.

    Args:
        n_ret: Number of returned images
        delta: Confidence tail probability (default 0.10 for 90% UB)
        alpha: Risk target for decision (default 0.10)

    Returns:
        Maximum k such that CP_upper(k, n_ret, delta) <= alpha, or -1 if n_ret < 30
    """
    if n_ret < MIN_RETURNED_FOR_SUPPORTED:
        return -1

    cache_key = (delta, alpha, n_ret)
    if cache_key in _MAX_VIOL_CACHE:
        return _MAX_VIOL_CACHE[cache_key]

    confidence = 1.0 - delta
    # Binary search for maximum v where CP_UB <= alpha
    lo, hi = 0, n_ret
    max_v = -1
    while lo <= hi:
        mid = (lo + hi) // 2
        ub = beta.ppf(confidence, mid + 1, n_ret - mid)
        if ub <= alpha:
            max_v = mid
            lo = mid + 1
        else:
            hi = mid - 1

    _MAX_VIOL_CACHE[cache_key] = max_v
    return max_v




def cp_upper_bound(n_viol: int, n_returned: int, delta: float = DELTA) -> float:
    """One-sided 100*(1-delta)% Clopper-Pearson upper bound.

    Args:
        n_viol: Number of violations
        n_returned: Number of returned images
        delta: Confidence tail probability (default 0.10 for 90% UB)
    """
    if n_returned == 0:
        return 1.0
    if n_viol == n_returned:
        return 1.0
    confidence = 1.0 - delta
    return float(beta.ppf(confidence, n_viol + 1, n_returned - n_viol))


def prob_supported_fixed(n_ret: int, p_true: float, delta: float = DELTA, alpha: float = ALPHA) -> float:
    """P(SUPPORTED | fixed n_returned, true violation rate p_true).

    Args:
        n_ret: Number of returned images
        p_true: True violation probability
        delta: Confidence tail probability (default 0.10 for 90% UB)
        alpha: Risk target for decision (default 0.10)
    """
    max_v = max_viol_for_supported(n_ret, delta, alpha)
    if max_v < 0:
        return 0.0
    return float(binom.cdf(max_v, n_ret, p_true))


def prob_supported_random(N: int, yield_rate: float, p_true: float,
                           delta: float = DELTA, alpha: float = ALPHA) -> float:
    """
    P(SUPPORTED) integrating over random returned count R ~ Binomial(N, yield_rate).

    Uses focused range around the mean (5 sigma) for numerical efficiency.

    Args:
        N: Cohort size (number of patients)
        yield_rate: Expected yield (fraction of patients returned)
        p_true: True violation probability
        delta: Confidence tail probability (default 0.10 for 90% UB)
        alpha: Risk target for decision (default 0.10)
    """
    mean_r = N * yield_rate
    if mean_r < MIN_RETURNED_FOR_SUPPORTED:
        return 0.0

    std_r = math.sqrt(N * yield_rate * (1 - yield_rate))
    r_min = max(MIN_RETURNED_FOR_SUPPORTED, int(mean_r - 5 * std_r))
    r_max = min(N, int(mean_r + 5 * std_r))

    r_values = np.arange(r_min, r_max + 1)
    if len(r_values) == 0:
        return 0.0

    prob_r = binom.pmf(r_values, N, yield_rate)
    probs = np.array([prob_supported_fixed(int(r), p_true, delta, alpha) for r in r_values])

    return float(np.sum(prob_r * probs))


@dataclass
class CohortResult:
    """Result for a single finding at a given cohort size."""
    finding: str
    N: int
    yield_rate: float
    n_returned_fixed: int
    max_violations: int
    max_viol_rate: float
    cp_ub_at_max: float
    prob_supported_fixed: Dict[float, float]
    prob_supported_random: Dict[float, float]


def evaluate_finding_at_N(finding: str, N: int, yield_rate: float,
                          true_rates: List[float] = PLANNING_TRUE_RATES,
                          delta: float = DELTA, alpha: float = ALPHA) -> CohortResult:
    """Evaluate one finding at one cohort size with given yield."""
    n_ret_fixed = int(math.floor(N * yield_rate))
    max_v = max_viol_for_supported(n_ret_fixed, delta, alpha)

    fixed_probs = {}
    random_probs = {}

    for p in true_rates:
        fixed_probs[p] = prob_supported_fixed(n_ret_fixed, p, delta, alpha)
        random_probs[p] = prob_supported_random(N, yield_rate, p, delta, alpha)

    cp_ub = cp_upper_bound(max_v, n_ret_fixed, delta) if max_v >= 0 else 1.0

    return CohortResult(
        finding=finding,
        N=N,
        yield_rate=yield_rate,
        n_returned_fixed=n_ret_fixed,
        max_violations=max_v,
        max_viol_rate=max_v / n_ret_fixed if n_ret_fixed > 0 and max_v >= 0 else 0.0,
        cp_ub_at_max=cp_ub,
        prob_supported_fixed=fixed_probs,
        prob_supported_random=random_probs,
    )


def find_first_qualifying_N(finding: str, yield_rate: float, target_prob: float = 0.80,
                             true_rate: float = 0.08,
                             model: str = 'fixed',
                             max_N: int = MAX_N_SEARCH,
                             delta: float = DELTA, alpha: float = ALPHA) -> Optional[int]:
    """Find the first N where P(SUPPORTED) >= target_prob for a finding."""
    for N in range(MIN_RETURNED_FOR_SUPPORTED, max_N + 1):
        n_ret = int(math.floor(N * yield_rate))
        if n_ret < MIN_RETURNED_FOR_SUPPORTED:
            continue
        prob = (prob_supported_fixed(n_ret, true_rate, delta, alpha) if model == 'fixed'
                else prob_supported_random(N, yield_rate, true_rate, delta, alpha))
        if prob >= target_prob:
            return N
    return None


def find_sustained_qualifying_N(finding: str, yield_rate: float, target_prob: float = 0.80,
                                 true_rate: float = 0.08,
                                 model: str = 'fixed',
                                 sustain_window: int = 500,
                                 max_N: int = MAX_N_SEARCH,
                                 delta: float = DELTA, alpha: float = ALPHA) -> Optional[int]:
    """Find first N where criterion holds for N through N+sustain_window."""
    for N in range(MIN_RETURNED_FOR_SUPPORTED, max_N - sustain_window + 1):
        all_ok = True
        for N_check in range(N, N + sustain_window + 1):
            n_ret = int(math.floor(N_check * yield_rate))
            if n_ret < MIN_RETURNED_FOR_SUPPORTED:
                all_ok = False
                break
            prob = (prob_supported_fixed(n_ret, true_rate, delta, alpha) if model == 'fixed'
                    else prob_supported_random(N_check, yield_rate, true_rate, delta, alpha))
            if prob < target_prob:
                all_ok = False
                break
        if all_ok:
            return N
    return None


def find_common_qualifying_N(findings: List[str], yield_rates: Dict[str, float],
                              target_prob: float = 0.80,
                              true_rate: float = 0.08,
                              model: str = 'fixed',
                              max_N: int = MAX_N_SEARCH,
                              delta: float = DELTA, alpha: float = ALPHA) -> Optional[int]:
    """Find first N where ALL findings meet the target probability."""
    for N in range(MIN_RETURNED_FOR_SUPPORTED, max_N + 1):
        all_meet = True
        for finding in findings:
            n_ret = int(math.floor(N * yield_rates[finding]))
            if n_ret < MIN_RETURNED_FOR_SUPPORTED:
                all_meet = False
                break
            prob = (prob_supported_fixed(n_ret, true_rate, delta, alpha) if model == 'fixed'
                    else prob_supported_random(N, yield_rates[finding], true_rate, delta, alpha))
            if prob < target_prob:
                all_meet = False
                break
        if all_meet:
            return N
    return None


def find_common_sustained_N(findings: List[str], yield_rates: Dict[str, float],
                             target_prob: float = 0.80,
                             true_rate: float = 0.08,
                             model: str = 'fixed',
                             sustain_window: int = 500,
                             max_N: int = MAX_N_SEARCH,
                             delta: float = DELTA, alpha: float = ALPHA) -> Optional[int]:
    """Find first N where ALL findings meet target AND sustain for 500 sizes."""
    for N in range(MIN_RETURNED_FOR_SUPPORTED, max_N - sustain_window + 1):
        all_sustain = True
        for N_check in range(N, N + sustain_window + 1):
            for finding in findings:
                n_ret = int(math.floor(N_check * yield_rates[finding]))
                if n_ret < MIN_RETURNED_FOR_SUPPORTED:
                    all_sustain = False
                    break
                prob = (prob_supported_fixed(n_ret, true_rate, delta, alpha) if model == 'fixed'
                        else prob_supported_random(N_check, yield_rates[finding], true_rate, delta, alpha))
                if prob < target_prob:
                    all_sustain = False
                    break
            if not all_sustain:
                break
        if all_sustain:
            return N
    return None


# =============================================================================
# PATIENT RANKING HASH (DOMAIN-SEPARATED)
# =============================================================================

PATIENT_RANKING_DOMAIN = "MEDNEG-MIMIC-COHORT-v1:"
FNV_OFFSET_BASIS = 0x811c9dc5
FNV_PRIME = 0x01000193


def fnv1a_32(data: bytes) -> int:
    """FNV-1a 32-bit hash."""
    hash_val = FNV_OFFSET_BASIS
    for byte in data:
        hash_val ^= byte
        hash_val = (hash_val * FNV_PRIME) & 0xFFFFFFFF
    return hash_val


def patient_ranking_hash(subject_id: str) -> int:
    """Compute ranking hash for a patient's subject_id."""
    if not subject_id.isdigit():
        raise ValueError(f"Invalid subject_id: '{subject_id}' must be decimal digits only")
    canonical = subject_id.lstrip('0')
    if canonical == '':
        canonical = '0'
    input_bytes = (PATIENT_RANKING_DOMAIN + canonical).encode('utf-8')
    return fnv1a_32(input_bytes)


def rank_patients(subject_ids: List[str]) -> List[Tuple[int, str]]:
    """Rank patients by hash, with deterministic tie-breaking by numeric subject_id."""
    ranked = []
    for sid in subject_ids:
        h = patient_ranking_hash(sid)
        ranked.append((h, int(sid), sid))
    ranked.sort(key=lambda x: (x[0], x[1]))
    return [(i, sid) for i, (h, num, sid) in enumerate(ranked)]


def select_cohort(subject_ids: List[str], N: int) -> List[str]:
    """Select first N patients from ranked list without replacement."""
    ranked = rank_patients(subject_ids)
    if N > len(ranked):
        raise ValueError(f"Requested N={N} but only {len(ranked)} eligible patients")
    return [sid for _, sid in ranked[:N]]


PATIENT_RANKING_REFERENCE_VECTORS = {
    "0": fnv1a_32(b"MEDNEG-MIMIC-COHORT-v1:0"),
    "1": fnv1a_32(b"MEDNEG-MIMIC-COHORT-v1:1"),
    "12345678": fnv1a_32(b"MEDNEG-MIMIC-COHORT-v1:12345678"),
    "99999999": fnv1a_32(b"MEDNEG-MIMIC-COHORT-v1:99999999"),
}


# =============================================================================
# MAIN PLANNING REPORT
# =============================================================================

def generate_full_report():
    """Generate comprehensive planning report for v0.4."""
    findings = ['Pleural Effusion', 'Cardiomegaly', 'Edema']
    yield_rates = PLANNING_YIELDS

    print("=" * 80)
    print("PHASE 4 MIMIC EXTERNAL TRANSFER — COHORT SIZE PLANNING v0.4")
    print("=" * 80)
    print("\nFROZEN PARAMETERS (from CheXpert Phase 3 blank-as-negative calibration):")
    for f, t in FROZEN_THRESHOLDS.items():
        print(f"  {f}: threshold = {t}")
    print(f"\nPlanning yields: {yield_rates}")
    print(f"True violation rates: {[f'{p:.0%}' for p in PLANNING_TRUE_RATES]}")
    print(f"Alpha = {ALPHA}, Delta = {DELTA}, Min returned for SUPPORTED = {MIN_RETURNED_FOR_SUPPORTED}")
    print(f"Bonferroni delta/3 = {DELTA/3:.4f}")
    print("\nModels:")
    print("  A. Fixed-return: n_returned = floor(N * yield)")
    print("  B. Random-return: R ~ Binomial(N, yield), integrate over R")

    candidate_N = [293, 2000, 2500, 3000, 4000]

    # =========================================================================
    # FIXED-RETURN RESULTS AT CANDIDATE SIZES
    # =========================================================================
    print(f"\n{'='*80}")
    print("FIXED-RETURN MODEL: P(SUPPORTED) AT CANDIDATE COHORT SIZES")
    print(f"{'='*80}")

    for N in candidate_N:
        print(f"\n--- N = {N} ---")
        for finding in findings:
            yield_rate = yield_rates[finding]
            result = evaluate_finding_at_N(finding, N, yield_rate)
            print(f"  {finding}: n_ret={result.n_returned_fixed}, "
                  f"max_v={result.max_violations} ({result.max_viol_rate:.1%}), "
                  f"CP_UB={result.cp_ub_at_max:.6f}")
            for p in PLANNING_TRUE_RATES:
                fixed_p = result.prob_supported_fixed[p]
                random_p = result.prob_supported_random[p]
                print(f"    p_true={p:.0%}: fixed={fixed_p:.3f}, random={random_p:.3f}")

    # =========================================================================
    # FIRST QUALIFYING N (80% at 8%)
    # =========================================================================
    print(f"\n{'='*80}")
    print("FIRST QUALIFYING N (80% probability at 8% true violation rate)")
    print(f"{'='*80}")

    for model in ['fixed', 'random']:
        print(f"\n--- {model.upper()}-RETURN MODEL ---")
        for finding in findings:
            N_first = find_first_qualifying_N(finding, yield_rates[finding], 0.80, 0.08, model)
            print(f"  {finding}: first N >= 80% = {N_first}")

        N_common = find_common_qualifying_N(findings, yield_rates, 0.80, 0.08, model)
        print(f"  COMMON (all three): {N_common}")

    # =========================================================================
    # SUSTAINED QUALIFICATION (500 consecutive N)
    # =========================================================================
    print(f"\n{'='*80}")
    print("SUSTAINED QUALIFICATION (holds for N through N+500)")
    print(f"{'='*80}")

    for model in ['fixed', 'random']:
        print(f"\n--- {model.upper()}-RETURN MODEL ---")
        for finding in findings:
            N_sustained = find_sustained_qualifying_N(finding, yield_rates[finding], 0.80, 0.08, model)
            print(f"  {finding}: sustained N = {N_sustained}")

        N_common_sustained = find_common_sustained_N(findings, yield_rates, 0.80, 0.08, model)
        print(f"  COMMON (all three): {N_common_sustained}")

    # =========================================================================
    # SENSITIVITY AT 9% TRUE VIOLATION RATE
    # =========================================================================
    print(f"\n{'='*80}")
    print("SENSITIVITY AT 9% TRUE VIOLATION RATE (CheXpert-observed ~9%)")
    print(f"{'='*80}")

    for model in ['fixed', 'random']:
        print(f"\n--- {model.upper()}-RETURN MODEL ---")
        for N in candidate_N:
            print(f"  N={N}:")
            for finding in findings:
                result = evaluate_finding_at_N(finding, N, yield_rates[finding])
                prob = result.prob_supported_fixed[0.09] if model == 'fixed' else result.prob_supported_random[0.09]
                print(f"    {finding}: P(SUPPORTED)={prob:.3f}")

    # =========================================================================
    # YIELD SENSITIVITY
    # =========================================================================
    print(f"\n{'='*80}")
    print("YIELD SENSITIVITY (Fixed-return model, 8% true violation)")
    print(f"{'='*80}")

    for finding in findings:
        print(f"\n  {finding}:")
        for yield_rate in YIELD_SENSITIVITY[finding]:
            N_first = find_first_qualifying_N(finding, yield_rate, 0.80, 0.08, 'fixed')
            print(f"    yield={yield_rate:.0%}: first N >= 80% = {N_first}")

    # =========================================================================
    # BONFERRONI SENSITIVITY
    # =========================================================================
    print(f"\n{'='*80}")
    print("BONFERRONI SENSITIVITY (delta/3 = 0.03333, 8% true violation, fixed-return)")
    print(f"{'='*80}")

    bonf_delta = DELTA / 3
    for N in candidate_N:
        print(f"\n  N={N}:")
        for finding in findings:
            result = evaluate_finding_at_N(finding, N, yield_rates[finding], delta=bonf_delta)
            prob = result.prob_supported_fixed[0.08]
            print(f"    {finding}: n_ret={result.n_returned_fixed}, "
                  f"max_v={result.max_violations}, P(SUPPORTED)={prob:.3f}")

    # =========================================================================
    # PATIENT RANKING HASH REFERENCE
    # =========================================================================
    print(f"\n{'='*80}")
    print("PATIENT RANKING HASH REFERENCE VECTORS")
    print(f"{'='*80}")
    print(f"Domain prefix: '{PATIENT_RANKING_DOMAIN}'")
    print(f"Algorithm: FNV-1a 32-bit (offset=0x811c9dc5, prime=0x01000193)")
    print()
    for sid, hash_val in PATIENT_RANKING_REFERENCE_VECTORS.items():
        print(f"  subject_id='{sid}': hash=0x{hash_val:08x} ({hash_val})")

    print(f"\nTie-breaking demo (collision on hash, break by numeric subject_id):")
    test_ids = ["100", "200", "300", "400", "500"]
    ranked = rank_patients(test_ids)
    for rank, sid in ranked:
        h = patient_ranking_hash(sid)
        print(f"  rank={rank}: subject_id={sid}, hash=0x{h:08x}")

    print(f"\nRow-order invariance test:")
    shuffled = ["500", "100", "400", "200", "300"]
    ranked_shuffled = rank_patients(shuffled)
    ranked_original = rank_patients(test_ids)
    same = [sid for _, sid in ranked_original] == [sid for _, sid in ranked_shuffled]
    print(f"  Original order: {[sid for _, sid in ranked_original]}")
    print(f"  Shuffled order: {[sid for _, sid in ranked_shuffled]}")
    print(f"  Invariant: {same}")


if __name__ == "__main__":
    generate_full_report()