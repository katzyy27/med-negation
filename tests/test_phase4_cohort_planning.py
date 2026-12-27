#!/usr/bin/env python3
"""
Tests for Phase 4 cohort size planning calculations.
These verify the exact binomial arithmetic used in the decision memo.

IMPORTANT: Expected values are HARDCODED from independent mathematical verification,
NOT generated from the production functions being tested.
"""

import pytest
from scipy.stats import beta, binom
import math
import numpy as np


# =============================================================================
# INDEPENDENT REFERENCE IMPLEMENTATIONS (not using production code)
# =============================================================================

def cp_upper_bound_ref(k: int, n: int, delta: float) -> float:
    """Reference implementation: one-sided Clopper-Pearson upper bound via beta quantile."""
    if n == 0:
        return 1.0
    if k == n:
        return 1.0
    if k == 0:
        return beta.ppf(1.0 - delta, 1, n)
    return beta.ppf(1.0 - delta, k + 1, n - k)


def cp_upper_bound_binom_ref(k: int, n: int, alpha: float) -> float:
    """
    Reference implementation: CP upper bound <= alpha is equivalent to
    binom.cdf(k, n, alpha) <= delta (for delta=0.10).
    This is the dual formulation.
    """
    if n == 0:
        return 1.0
    # Find the p such that binom.cdf(k, n, p) = 0.10
    # For verification, we check: does binom.cdf(k, n, alpha) <= delta hold?
    return binom.cdf(k, n, alpha)


def max_viol_ref(n_ret: int, delta: float, alpha: float = 0.10) -> int:
    """Reference: find max k where CP_upper(k, n, delta) <= alpha."""
    if n_ret < 30:
        return -1
    max_v = -1
    for v in range(n_ret + 1):
        ub = cp_upper_bound_ref(v, n_ret, delta)
        if ub <= alpha:
            max_v = v
        else:
            break
    return max_v


def prob_supported_fixed_ref(n_ret: int, p_true: float, delta: float, alpha: float = 0.10) -> float:
    """Reference: P(SUPPORTED | fixed n_ret)."""
    max_v = max_viol_ref(n_ret, delta, alpha)
    if max_v < 0:
        return 0.0
    return float(binom.cdf(max_v, n_ret, p_true))


# =============================================================================
# HARDCODED REFERENCE TABLE (independently verified)
# =============================================================================

REFERENCE_TABLE = [
    # (n_returned, delta, alpha, expected_max_v)
    (117, 0.10, 0.10, 7),
    (146, 0.10, 0.10, 9),
    (234, 0.10, 0.10, 17),
    (800, 0.10, 0.10, 68),
    (1000, 0.10, 0.10, 87),
    (1017, 0.10, 0.10, 89),
    (1271, 0.10, 0.10, 112),
    (1600, 0.10, 0.10, 144),
    (2034, 0.10, 0.10, 185),
    # Bonferroni delta/3
    (117, 0.10/3, 0.10, 5),
    (146, 0.10/3, 0.10, 7),
    (234, 0.10/3, 0.10, 14),
    (800, 0.10/3, 0.10, 64),
    (1000, 0.10/3, 0.10, 82),
    (1017, 0.10/3, 0.10, 83),
    (1271, 0.10/3, 0.10, 107),
    (1600, 0.10/3, 0.10, 137),
    (2034, 0.10/3, 0.10, 178),
]


# =============================================================================
# TESTS
# =============================================================================

class TestMaxViolReferenceTable:
    """Test against independently verified reference table."""

    @pytest.mark.parametrize("n_ret,delta,alpha,expected_max_v", REFERENCE_TABLE)
    def test_max_viol_matches_reference(self, n_ret, delta, alpha, expected_max_v):
        from scripts.phase4_cohort_planning import max_viol_for_supported
        result = max_viol_for_supported(n_ret, delta, alpha)
        assert result == expected_max_v, f"n={n_ret}, delta={delta}: expected {expected_max_v}, got {result}"


class TestBetaBinomialAgreement:
    """Verify beta-quantile and binomial-CDF formulations agree."""

    def test_beta_binom_equivalence_primary(self):
        """For primary delta=0.10, alpha=0.10: CP_UB(k,n,delta) <= alpha iff binom.cdf(k,n,alpha) <= delta."""
        delta = 0.10
        alpha = 0.10
        for n in [30, 31, 50, 100, 117, 146, 234, 800, 1000, 1017, 1271, 1600, 2034]:
            max_v = max_viol_ref(n, delta, alpha)
            if max_v < 0:
                continue
            # Check acceptance: max_v should satisfy both
            ub_beta = cp_upper_bound_ref(max_v, n, delta)
            cdf_binom = binom.cdf(max_v, n, alpha)
            assert ub_beta <= alpha + 1e-12, f"Beta UB failed at n={n}, k={max_v}: {ub_beta} > {alpha}"
            assert cdf_binom <= delta + 1e-12, f"Binom CDF failed at n={n}, k={max_v}: {cdf_binom} > {delta}"

            # Check rejection: max_v+1 should fail both (if applicable)
            if max_v + 1 <= n:
                ub_beta_next = cp_upper_bound_ref(max_v + 1, n, delta)
                cdf_binom_next = binom.cdf(max_v + 1, n, alpha)
                assert ub_beta_next > alpha - 1e-12, f"Beta UB should reject at n={n}, k={max_v+1}: {ub_beta_next} <= {alpha}"
                assert cdf_binom_next > delta - 1e-12, f"Binom CDF should reject at n={n}, k={max_v+1}: {cdf_binom_next} <= {delta}"

    def test_beta_binom_equivalence_bonferroni(self):
        """Same check for Bonferroni delta=0.10/3."""
        delta = 0.10 / 3
        alpha = 0.10
        for n in [117, 146, 234, 800, 1000, 1017, 1271, 1600, 2034]:
            max_v = max_viol_ref(n, delta, alpha)
            if max_v < 0:
                continue
            ub_beta = cp_upper_bound_ref(max_v, n, delta)
            cdf_binom = binom.cdf(max_v, n, alpha)
            assert ub_beta <= alpha + 1e-12, f"Beta UB failed at n={n}, k={max_v}: {ub_beta} > {alpha}"
            assert cdf_binom <= delta + 1e-12, f"Binom CDF failed at n={n}, k={max_v}: {cdf_binom} > {delta}"


class TestBoundaryCases:
    """Test edge cases and boundary conditions."""

    def test_n_below_minimum(self):
        from scripts.phase4_cohort_planning import max_viol_for_supported
        for n in [0, 1, 29]:
            assert max_viol_for_supported(n, 0.10, 0.10) == -1

    def test_zero_returns(self):
        from scripts.phase4_cohort_planning import cp_upper_bound
        assert cp_upper_bound(0, 0, 0.10) == 1.0

    def test_all_violations(self):
        """When k=n, UB should be 1.0."""
        from scripts.phase4_cohort_planning import cp_upper_bound
        for n in [30, 50, 100]:
            ub = cp_upper_bound(n, n, 0.10)
            assert ub == 1.0

    def test_zero_violations(self):
        """k=0 case."""
        from scripts.phase4_cohort_planning import cp_upper_bound
        # For n=21, UB(0,21,0.10) should be > 0.10
        # For n=22, UB(0,22,0.10) should be <= 0.10
        ub21 = cp_upper_bound(0, 21, 0.10)
        ub22 = cp_upper_bound(0, 22, 0.10)
        assert ub21 > 0.10, f"n=21, k=0 should have UB > 0.10, got {ub21}"
        assert ub22 <= 0.10, f"n=22, k=0 should have UB <= 0.10, got {ub22}"

    def test_k_n_minus_1(self):
        """Test k=n-1 (one non-violation)."""
        from scripts.phase4_cohort_planning import cp_upper_bound
        for n in [30, 50, 100]:
            ub = cp_upper_bound(n - 1, n, 0.10)
            assert 0 < ub < 1.0


class TestExactAcceptanceRejection:
    """Test exact acceptance and rejection of adjacent k values."""

    @pytest.mark.parametrize("n,delta,alpha,expected_max_v", REFERENCE_TABLE)
    def test_acceptance_and_rejection(self, n, delta, alpha, expected_max_v):
        from scripts.phase4_cohort_planning import max_viol_for_supported, cp_upper_bound
        # max_v should be accepted
        if expected_max_v >= 0:
            ub = cp_upper_bound(expected_max_v, n, delta)
            assert ub <= alpha + 1e-12, f"max_v={expected_max_v} not accepted at n={n}: UB={ub}"
        # max_v+1 should be rejected (if applicable)
        if expected_max_v + 1 <= n:
            ub_next = cp_upper_bound(expected_max_v + 1, n, delta)
            assert ub_next > alpha - 1e-12, f"max_v+1={expected_max_v+1} should be rejected at n={n}: UB={ub_next}"


class TestBorderlineNumerical:
    """Test borderline numerical cases with high precision."""

    def test_n1017_k89_accepted(self):
        """n=1017, k=89 should be accepted (UB <= 0.10)."""
        from scripts.phase4_cohort_planning import cp_upper_bound
        ub = cp_upper_bound(89, 1017, 0.10)
        assert ub <= 0.10, f"k=89 should be accepted: UB={ub}"

    def test_n1271_k112_accepted(self):
        """n=1271, k=112 should be accepted."""
        from scripts.phase4_cohort_planning import cp_upper_bound
        ub = cp_upper_bound(112, 1271, 0.10)
        assert ub <= 0.10, f"k=112 should be accepted: UB={ub}"

    def test_n1271_k113_rejected(self):
        """n=1271, k=113 should be rejected (UB ~ 0.1000136)."""
        from scripts.phase4_cohort_planning import cp_upper_bound
        ub = cp_upper_bound(113, 1271, 0.10)
        assert ub > 0.10, f"k=113 should be rejected: UB={ub}"
        # Verify it's close to 0.1000136
        assert abs(ub - 0.1000136) < 0.001, f"UB should be ~0.1000136, got {ub}"


class TestBonferroniMonotonicity:
    """Test that Bonferroni threshold is never more permissive than primary."""

    def test_bonferroni_never_more_permissive(self):
        """For same n, max_v(δ/3) <= max_v(δ)."""
        from scripts.phase4_cohort_planning import max_viol_for_supported
        for n in [30, 50, 100, 117, 146, 234, 800, 1000, 1017, 1271, 1600, 2034, 3000, 4000]:
            v_primary = max_viol_for_supported(n, 0.10, 0.10)
            v_bonf = max_viol_for_supported(n, 0.10/3, 0.10)
            if v_primary >= 0 and v_bonf >= 0:
                assert v_bonf <= v_primary, f"Bonferroni more permissive at n={n}: {v_bonf} > {v_primary}"


class TestDeltaMonotonicity:
    """Test that increasing delta (less strict tail prob) increases or maintains max_v."""

    def test_increasing_delta_increases_max_v(self):
        """max_v(n, delta) should be non-decreasing as delta increases."""
        from scripts.phase4_cohort_planning import max_viol_for_supported
        for n in [50, 100, 117, 234, 800, 1000, 1600]:
            v_delta1 = max_viol_for_supported(n, 0.05, 0.10)  # 95% UB
            v_delta2 = max_viol_for_supported(n, 0.10, 0.10)  # 90% UB
            v_delta3 = max_viol_for_supported(n, 0.20, 0.10)  # 80% UB
            assert v_delta1 <= v_delta2 <= v_delta3, f"Monotonicity violated at n={n}: {v_delta1} <= {v_delta2} <= {v_delta3}"


class TestBonferroniPower:
    """Test Bonferroni-adjusted power at specific points."""

    def test_bonferroni_power_at_800_p08(self):
        """At n=800, true p=0.08, Bonferroni power should be ~0.533."""
        from scripts.phase4_cohort_planning import prob_supported_fixed
        prob = prob_supported_fixed(800, 0.08, 0.10/3, 0.10)
        assert 0.50 < prob < 0.57, f"Bonferroni power at n=800: {prob}"

    def test_bonferroni_power_at_2543(self):
        """At N=2543 PE (n_ret=1017), Bonferroni power should be ~0.604."""
        from scripts.phase4_cohort_planning import prob_supported_fixed
        prob = prob_supported_fixed(1017, 0.08, 0.10/3, 0.10)
        assert 0.57 < prob < 0.64, f"Bonferroni power at n=1017: {prob}"


class TestProbSupportedValues:
    """Test specific probability values against independent reference."""

    def test_official_test_pe_at_9_percent(self):
        """P(SUPPORTED) for PE at official test size, p_true=0.09."""
        from scripts.phase4_cohort_planning import prob_supported_fixed
        prob = prob_supported_fixed(117, 0.09, 0.10, 0.10)
        assert 0.15 < prob < 0.18

    def test_2000_pe_at_9_percent(self):
        """P(SUPPORTED) for PE at 2000 patients, p_true=0.09."""
        from scripts.phase4_cohort_planning import prob_supported_fixed
        prob = prob_supported_fixed(800, 0.09, 0.10, 0.10)
        assert 0.32 < prob < 0.36

    def test_2000_cardio_at_9_percent(self):
        """P(SUPPORTED) for Cardio at 2000 patients, p_true=0.09."""
        from scripts.phase4_cohort_planning import prob_supported_fixed
        prob = prob_supported_fixed(1600, 0.09, 0.10, 0.10)
        assert 0.50 < prob < 0.55

    def test_at_10_percent_near_alpha(self):
        """At true rate 10%, P(SUPPORTED) should be near alpha (0.10) for all sizes."""
        from scripts.phase4_cohort_planning import prob_supported_fixed
        for n in [117, 234, 146, 800, 1600, 1000, 3200]:
            prob = prob_supported_fixed(n, 0.10, 0.10, 0.10)
            assert 0.07 < prob < 0.12

    def test_at_7_percent_high_power_2000(self):
        """At true rate 7%, P(SUPPORTED) should be high for 2000 cohort."""
        from scripts.phase4_cohort_planning import prob_supported_fixed
        for n in [800, 1600, 1000]:
            prob = prob_supported_fixed(n, 0.07, 0.10, 0.10)
            assert prob > 0.70


class TestReproducibility:
    """Verify calculations are deterministic and reproducible."""

    def test_deterministic_max_viol(self):
        from scripts.phase4_cohort_planning import max_viol_for_supported
        for n in [117, 146, 234, 293, 800, 1000, 1200, 1600, 2400, 3200]:
            v1 = max_viol_for_supported(n, 0.10, 0.10)
            v2 = max_viol_for_supported(n, 0.10, 0.10)
            assert v1 == v2

    def test_deterministic_prob(self):
        from scripts.phase4_cohort_planning import prob_supported_fixed
        for n in [117, 800, 1600]:
            p1 = prob_supported_fixed(n, 0.09, 0.10, 0.10)
            p2 = prob_supported_fixed(n, 0.09, 0.10, 0.10)
            assert abs(p1 - p2) < 1e-10


class TestFirstQualifyingN:
    """Test first qualifying N calculations (fixed-return)."""

    def test_first_qualifying_pe_fixed(self):
        """Pleural Effusion first qualifying N at 8% should be 2330."""
        from scripts.phase4_cohort_planning import find_first_qualifying_N, PLANNING_YIELDS
        N = find_first_qualifying_N('Pleural Effusion', PLANNING_YIELDS['Pleural Effusion'], 0.80, 0.08, 'fixed')
        assert N == 2330

    def test_first_qualifying_cardio_fixed(self):
        """Cardiomegaly first qualifying N at 8% should be 1165."""
        from scripts.phase4_cohort_planning import find_first_qualifying_N, PLANNING_YIELDS
        N = find_first_qualifying_N('Cardiomegaly', PLANNING_YIELDS['Cardiomegaly'], 0.80, 0.08, 'fixed')
        assert N == 1165

    def test_first_qualifying_edema_fixed(self):
        """Edema first qualifying N at 8% should be 1864."""
        from scripts.phase4_cohort_planning import find_first_qualifying_N, PLANNING_YIELDS
        N = find_first_qualifying_N('Edema', PLANNING_YIELDS['Edema'], 0.80, 0.08, 'fixed')
        assert N == 1864

    def test_common_first_qualifying_fixed(self):
        """Common first qualifying N (fixed) should be 2330."""
        from scripts.phase4_cohort_planning import find_common_qualifying_N, PLANNING_YIELDS
        N = find_common_qualifying_N(
            ['Pleural Effusion', 'Cardiomegaly', 'Edema'],
            PLANNING_YIELDS, 0.80, 0.08, 'fixed'
        )
        assert N == 2330

    def test_sustained_common_fixed(self):
        """Common sustained N (fixed, 500 window) should be 2543."""
        from scripts.phase4_cohort_planning import find_common_sustained_N, PLANNING_YIELDS
        N = find_common_sustained_N(
            ['Pleural Effusion', 'Cardiomegaly', 'Edema'],
            PLANNING_YIELDS, 0.80, 0.08, 'fixed', sustain_window=500
        )
        assert N == 2543

    def test_first_qualifying_pe_random(self):
        """Pleural Effusion first qualifying N (random) should be 2442."""
        from scripts.phase4_cohort_planning import find_first_qualifying_N, PLANNING_YIELDS
        N = find_first_qualifying_N('Pleural Effusion', PLANNING_YIELDS['Pleural Effusion'], 0.80, 0.08, 'random')
        assert N == 2442

    def test_common_first_qualifying_random(self):
        """Common first qualifying N (random) should be 2442."""
        from scripts.phase4_cohort_planning import find_common_qualifying_N, PLANNING_YIELDS
        N = find_common_qualifying_N(
            ['Pleural Effusion', 'Cardiomegaly', 'Edema'],
            PLANNING_YIELDS, 0.80, 0.08, 'random'
        )
        assert N == 2442

    def test_sustained_common_random(self):
        """Common sustained N (random) should be 2442 (monotonic)."""
        from scripts.phase4_cohort_planning import find_common_sustained_N, PLANNING_YIELDS
        N = find_common_sustained_N(
            ['Pleural Effusion', 'Cardiomegaly', 'Edema'],
            PLANNING_YIELDS, 0.80, 0.08, 'random', sustain_window=500
        )
        assert N == 2442


if __name__ == "__main__":
    pytest.main([__file__, "-v"])