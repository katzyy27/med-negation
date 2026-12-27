"""Tests for oracle yield bound and BiomedCLIP development feasibility."""

import numpy as np
import pytest
from scipy import stats

from src.feasibility import (
    compute_oracle_yield_bound,
    oracle_yield_check,
    biomedclip_dev_feasibility_check,
    make_eligibility_decision,
    OracleYieldResult,
    BiomedCLIPDevFeasibilityResult,
)


class TestOracleYieldBound:
    """Test oracle yield bound calculations."""

    def test_oracle_yield_asymptotic_formula(self):
        """Test asymptotic oracle yield formula."""
        # With neg_prev=0.7, alpha=0.1, asymptotic yield = 0.7 / 0.9 = 0.777...
        yield_bound, meets = compute_oracle_yield_bound(0.7, 0.1, 0.10, 0.05)
        assert abs(yield_bound - 0.7 / 0.9) < 1e-6
        assert meets is True  # 0.777 > 0.05

    def test_oracle_yield_at_alpha_zero(self):
        """Test oracle yield when alpha -> 0."""
        # As alpha -> 0, yield -> neg_prev
        yield_bound, meets = compute_oracle_yield_bound(0.7, 0.001, 0.10, 0.05)
        assert abs(yield_bound - 0.7 / 0.999) < 1e-3

    def test_oracle_yield_at_alpha_one(self):
        """Test oracle yield when alpha = 1 (should be 1.0)."""
        yield_bound, meets = compute_oracle_yield_bound(0.7, 0.999, 0.10, 0.05)
        assert abs(yield_bound - 1.0) < 1e-6
        assert meets is True


class TestOracleYieldCheck:
    """Test exact oracle yield check with finite samples."""

    def test_oracle_with_perfect_separation(self):
        """Test oracle check with development labels."""
        # 5000 images, 30% positive
        n = 5000
        labels = np.zeros(n, dtype=int)
        labels[:1500] = 1  # 30% positive, 70% negative

        result = oracle_yield_check("Test", labels, alpha=0.10, delta=0.10, min_yield=0.05)

        assert result.finding == "Test"
        assert result.alpha == 0.10
        assert abs(result.negative_prevalence - 0.7) < 1e-3
        assert result.meets_min_yield is True
        # Oracle should be able to return all negatives (70%) with 0 violations
        assert result.oracle_upper_bound_yield >= 0.7

    def test_oracle_high_prevalence(self):
        """Test oracle with high positive prevalence (low negative prevalence)."""
        n = 5000
        labels = np.zeros(n, dtype=int)
        labels[:4000] = 1  # 80% positive, 20% negative

        result = oracle_yield_check("Test", labels, alpha=0.10, delta=0.10, min_yield=0.05)

        assert abs(result.negative_prevalence - 0.2) < 1e-3
        # With 20% negatives and alpha=0.1, max yield = 0.2 / 0.9 = 0.222
        assert result.oracle_upper_bound_yield >= 0.2
        assert result.meets_min_yield is True

    def test_oracle_very_low_negative_prevalence(self):
        """Test oracle with very few negatives."""
        n = 5000
        labels = np.zeros(n, dtype=int)
        labels[:4900] = 1  # 98% positive, 2% negative

        result = oracle_yield_check("Test", labels, alpha=0.10, delta=0.10, min_yield=0.05)

        assert abs(result.negative_prevalence - 0.02) < 1e-3
        # Oracle yield bound = 0.02 / 0.9 = 0.022, below 0.05
        assert result.meets_min_yield is False

    def test_oracle_edge_case_all_negative(self):
        """Test oracle with all negatives (0% positive)."""
        labels = np.zeros(1000, dtype=int)

        result = oracle_yield_check("Test", labels, alpha=0.10, delta=0.10, min_yield=0.05)

        assert result.negative_prevalence == 1.0
        # Can return all with 0 violations
        assert result.oracle_upper_bound_yield == 1.0
        assert result.meets_min_yield is True


class TestBiomedCLIPDevFeasibility:
    """Test BiomedCLIP development feasibility check."""

    def test_biomedclip_perfect_scores(self):
        """Test with perfect score separation."""
        n = 1000
        # Perfect scores: negatives get 0.0, positives get 1.0
        scores = np.zeros(n)
        labels = np.zeros(n, dtype=int)
        labels[:300] = 1  # 30% positive
        scores[300:] = 0.0  # negatives
        scores[:300] = 1.0  # positives

        threshold_grid = np.linspace(0.0, 1.0, 11)  # 0.0, 0.1, ..., 1.0

        result = biomedclip_dev_feasibility_check(
            "Test", scores, labels, threshold_grid,
            alpha=0.10, delta=0.10, min_yield=0.05, policy="strict"
        )

        # At threshold 0.0, returns all negatives (700) with 0 violations
        # yield = 0.7, viol_rate = 0.0 <= 0.10
        assert result.development_yield == 0.7
        assert result.development_violation_rate == 0.0
        assert result.threshold_used == 0.0
        assert result.meets_min_yield is True

    def test_biomedclip_no_separation(self):
        """Test with random scores (no separation)."""
        rng = np.random.default_rng(42)
        n = 1000
        scores = rng.uniform(0, 1, n)
        labels = rng.binomial(1, 0.3, n)  # 30% positive

        threshold_grid = np.linspace(0.0, 1.0, 21)

        result = biomedclip_dev_feasibility_check(
            "Test", scores, labels, threshold_grid,
            alpha=0.10, delta=0.10, min_yield=0.05, policy="strict"
        )

        # With random scores, violation rate at any threshold ≈ prevalence = 0.3
        # which is > 0.10, so no threshold should be certified
        assert result.meets_min_yield is False
        assert result.threshold_used is None

    def test_biomedclip_partial_separation(self):
        """Test with some separation."""
        n = 1000
        # Negatives clustered at low scores, positives at high scores
        scores = np.zeros(n)
        labels = np.zeros(n, dtype=int)
        labels[:300] = 1  # 300 positives
        # Positives: uniform in [0.5, 1.0]
        scores[:300] = np.random.default_rng(42).uniform(0.5, 1.0, 300)
        # Negatives: uniform in [0.0, 0.5]
        scores[300:] = np.random.default_rng(42).uniform(0.0, 0.5, 700)

        threshold_grid = np.linspace(0.0, 1.0, 21)

        result = biomedclip_dev_feasibility_check(
            "Test", scores, labels, threshold_grid,
            alpha=0.10, delta=0.10, min_yield=0.05, policy="strict"
        )

        # Should find some threshold with low violation rate and good yield
        assert result.threshold_used is not None
        assert result.development_violation_rate <= 0.10
        assert result.meets_min_yield is True


class TestEligibilityDecision:
    """Test eligibility decision logic."""

    def test_both_pass(self):
        """Both checks pass -> eligible."""
        oracle = OracleYieldResult(
            finding="Test", alpha=0.10, delta=0.10,
            negative_prevalence=0.7, oracle_upper_bound_yield=0.7,
            meets_min_yield=True
        )
        biomed = BiomedCLIPDevFeasibilityResult(
            finding="Test", alpha=0.10, policy="strict",
            development_yield=0.6, development_violation_rate=0.05,
            threshold_used=0.1, meets_min_yield=True,
            threshold_grid=[0.0, 0.1]
        )
        status, reason = make_eligibility_decision(oracle, biomed)
        assert status == "eligible"

    def test_oracle_fails(self):
        """Oracle fails -> exploratory."""
        oracle = OracleYieldResult(
            finding="Test", alpha=0.10, delta=0.10,
            negative_prevalence=0.02, oracle_upper_bound_yield=0.02,
            meets_min_yield=False
        )
        biomed = BiomedCLIPDevFeasibilityResult(
            finding="Test", alpha=0.10, policy="strict",
            development_yield=0.6, development_violation_rate=0.05,
            threshold_used=0.1, meets_min_yield=True,
            threshold_grid=[0.0, 0.1]
        )
        status, reason = make_eligibility_decision(oracle, biomed)
        assert status == "exploratory"
        assert "Oracle yield bound" in reason

    def test_biomed_fails(self):
        """BiomedCLIP fails -> exploratory."""
        oracle = OracleYieldResult(
            finding="Test", alpha=0.10, delta=0.10,
            negative_prevalence=0.7, oracle_upper_bound_yield=0.7,
            meets_min_yield=True
        )
        biomed = BiomedCLIPDevFeasibilityResult(
            finding="Test", alpha=0.10, policy="strict",
            development_yield=0.02, development_violation_rate=0.05,
            threshold_used=0.1, meets_min_yield=False,
            threshold_grid=[0.0, 0.1]
        )
        status, reason = make_eligibility_decision(oracle, biomed)
        assert status == "exploratory"
        assert "BiomedCLIP development yield" in reason

    def test_both_fail(self):
        """Both fail -> exploratory."""
        oracle = OracleYieldResult(
            finding="Test", alpha=0.10, delta=0.10,
            negative_prevalence=0.02, oracle_upper_bound_yield=0.02,
            meets_min_yield=False
        )
        biomed = BiomedCLIPDevFeasibilityResult(
            finding="Test", alpha=0.10, policy="strict",
            development_yield=0.02, development_violation_rate=0.05,
            threshold_used=0.1, meets_min_yield=False,
            threshold_grid=[0.0, 0.1]
        )
        status, reason = make_eligibility_decision(oracle, biomed)
        assert status == "exploratory"
        assert "Oracle yield bound" in reason
        assert "BiomedCLIP development yield" in reason


class TestSyntheticDataVerification:
    """Test feasibility calculations on synthetic data matching preregistration."""

    def test_four_findings_synthetic(self):
        """Test all four findings on synthetic data."""
        rng = np.random.default_rng(20261106)
        n_dev = 5000

        # Simulate development set with realistic prevalences
        findings = ["Pleural Effusion", "Cardiomegaly", "Atelectasis", "Edema"]
        # Based on CheXpert train statistics, approximate prevalences
        prevalences = [0.30, 0.20, 0.25, 0.20]  # Approximate positive rates

        dev_scores = rng.uniform(0, 1, (n_dev, 4)).astype(np.float32)
        dev_labels = np.zeros((n_dev, 4), dtype=np.int32)
        for j, prev in enumerate(prevalences):
            dev_labels[:, j] = rng.binomial(1, prev, n_dev)

        threshold_grid = np.linspace(0.0, 1.0, 21)

        for j, finding in enumerate(findings):
            # Oracle check
            oracle = oracle_yield_check(finding, dev_labels[:, j], 0.10, 0.10, 0.05)
            assert oracle.meets_min_yield is True  # All should have enough negatives

            # BiomedCLIP check (with random scores, may not pass)
            biomed = biomedclip_dev_feasibility_check(
                finding, dev_scores[:, j], dev_labels[:, j], threshold_grid,
                0.10, 0.10, 0.05, "strict"
            )

            # Just verify structure, not actual values (random scores)
            assert isinstance(biomed.development_yield, float)
            assert 0.0 <= biomed.development_yield <= 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])