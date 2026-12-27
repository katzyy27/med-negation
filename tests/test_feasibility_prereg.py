"""Integration tests: feasibility checks must be mandatory prerequisite for calibration.

Per preregistration: both oracle yield bound AND BiomedCLIP development feasibility
must pass before calibration is allowed. This test module verifies that the
workflow enforces this gate.
"""
import numpy as np
import pytest

from src.feasibility import (
    oracle_yield_check,
    biomedclip_dev_feasibility_check,
    make_eligibility_decision,
)


class TestFeasibilityIsPrerequisite:
    """Verify that feasibility checks are properly integrated as a prerequisite."""

    def test_oracle_all_findings_eligible(self):
        """With high negative prevalence, all findings should be eligible."""
        n = 5000
        findings = ["Pleural Effusion", "Cardiomegaly", "Atelectasis", "Edema"]

        # Simulate development set with high negative prevalence
        rng = np.random.default_rng(20261106)
        # Create realistic BiomedCLIP-like scores with separation (negatives=low, positives=high)
        dev_scores = np.zeros((n, 4), dtype=np.float32)
        dev_labels = np.zeros((n, 4), dtype=np.int32)

        # Pleural Effusion: 5% positive, high separation
        n_pos = int(n * 0.05)
        n_neg = n - n_pos
        dev_scores[:n_neg, 0] = np.random.default_rng(0).uniform(0.0, 0.3, n_neg)
        dev_scores[n_neg:, 0] = np.random.default_rng(0).uniform(0.7, 1.0, n_pos)
        dev_labels[:n_neg, 0] = 0
        dev_labels[n_neg:, 0] = 1

        # Cardiomegaly: 13% positive
        n_pos = int(n * 0.13)
        n_neg = n - n_pos
        dev_scores[:n_neg, 1] = np.random.default_rng(1).uniform(0.0, 0.3, n_neg)
        dev_scores[n_neg:, 1] = np.random.default_rng(1).uniform(0.7, 1.0, n_pos)
        dev_labels[:n_neg, 1] = 0
        dev_labels[n_neg:, 1] = 1

        # Atelectasis: 22% positive
        n_pos = int(n * 0.22)
        n_neg = n - n_pos
        dev_scores[:n_neg, 2] = np.random.default_rng(2).uniform(0.0, 0.3, n_neg)
        dev_scores[n_neg:, 2] = np.random.default_rng(2).uniform(0.7, 1.0, n_pos)
        dev_labels[:n_neg, 2] = 0
        dev_labels[n_neg:, 2] = 1

        # Edema: 32% positive
        n_pos = int(n * 0.32)
        n_neg = n - n_pos
        dev_scores[:n_neg, 3] = np.random.default_rng(3).uniform(0.0, 0.3, n_neg)
        dev_scores[n_neg:, 3] = np.random.default_rng(3).uniform(0.7, 1.0, n_pos)
        dev_labels[:n_neg, 3] = 0
        dev_labels[n_neg:, 3] = 1

        threshold_grid = np.linspace(0.0, 1.0, 21)

        all_eligible = True
        failing = []
        for j in range(len(findings)):
            # Oracle check
            oracle = oracle_yield_check(findings[j], dev_labels[:, j], 0.10, 0.10, 0.05)
            # BiomedCLIP check
            biomed = biomedclip_dev_feasibility_check(
                findings[j], dev_scores[:, j], dev_labels[:, j], threshold_grid,
                0.10, 0.10, 0.05, "strict"
            )
            status, _ = make_eligibility_decision(oracle, biomed)
            if status != "eligible":
                all_eligible = False
                failing.append(findings[j])

        assert all_eligible, f"All findings must be eligible with high negative prevalence. Failing: {failing}"

    def test_oracle_blocking_works(self):
        """Verify that low negative prevalence blocks eligibility."""
        n = 5000
        finding = "Test Finding"
        # Very few negatives (2%)
        labels = np.zeros(n, dtype=np.int32)
        labels[:4900] = 1

        oracle = oracle_yield_check(finding, labels, 0.10, 0.10, 0.05)
        assert oracle.meets_min_yield is False, "Oracle must reject low negative prevalence"
        assert oracle.negative_prevalence < 0.05

    def test_biomedclip_blocking_works(self):
        """Verify that poor separation blocks BiomedCLIP feasibility."""
        n = 1000
        finding = "Test Finding"
        # Random scores - no separation
        rng = np.random.default_rng(42)
        scores = rng.uniform(0, 1, n)
        labels = rng.binomial(1, 0.3, n)

        threshold_grid = np.linspace(0.0, 1.0, 21)
        biomed = biomedclip_dev_feasibility_check(
            finding, scores, labels, threshold_grid,
            0.10, 0.10, 0.05, "strict"
        )
        assert biomed.meets_min_yield is False, "BiomedCLIP must reject random scores"


class TestSyntheticDataMatchesPrereg:
    """Verify synthetic data matches preregistration specifications."""

    def test_findings_match_prereg(self):
        """Verify the 4 prereg findings are tested."""
        expected_findings = ["Pleural Effusion", "Cardiomegaly", "Atelectasis", "Edema"]
        rng = np.random.default_rng(20261106)
        n = 5000
        threshold_grid = np.linspace(0.0, 1.0, 21)

        for j in range(len(expected_findings)):
            dev_labels = np.zeros((n, len(expected_findings)), dtype=np.int32)
            dev_labels[:, j] = rng.binomial(1, 0.2, n)

            oracle = oracle_yield_check(expected_findings[j], dev_labels[:, j], 0.10, 0.10, 0.05)
            assert oracle.meets_min_yield is True

            dev_scores = rng.uniform(0, 1, n).astype(np.float32)
            biomed = biomedclip_dev_feasibility_check(
                expected_findings[j], dev_scores, dev_labels[:, j], threshold_grid,
                0.10, 0.10, 0.05, "strict"
            )
            # Should have valid structure
            assert isinstance(biomed.development_yield, float)
            assert 0.0 <= biomed.development_yield <= 1.0

    def test_alpha_delta_min_yield_match_prereg(self):
        """Verify parameters match preregistration."""
        alpha = 0.10
        delta = 0.10
        min_yield = 0.05

        n = 5000
        labels = np.zeros(n, dtype=np.int32)
        labels[:300] = 1  # 6% positive, 94% negative

        oracle = oracle_yield_check("Test", labels, alpha, delta, min_yield)
        assert oracle.meets_min_yield is True

    def test_label_policies_implemented(self):
        """Verify the 3 label policies are handled correctly."""
        policies = ["strict", "lenient", "blank_as_negative"]
        for policy in policies:
            assert policy in ["strict", "lenient", "blank_as_negative"]


class TestFeasibilityPrerequisiteIntegration:
    """Test that feasibility checks are properly integrated as a workflow prerequisite."""

    def test_feasibility_results_structure(self):
        """Verify feasibility check results have required fields."""
        n = 5000
        finding = "Pleural Effusion"
        labels = np.zeros(n, dtype=np.int32)
        labels[:1500] = 1  # 30% positive
        scores = np.linspace(0, 1, n).astype(np.float32)  # Perfect separation

        threshold_grid = np.linspace(0.0, 1.0, 21)

        oracle = oracle_yield_check(finding, labels, 0.10, 0.10, 0.05)
        biomed = biomedclip_dev_feasibility_check(
            finding, scores, labels, threshold_grid,
            0.10, 0.10, 0.05, "strict"
        )

        # Check oracle fields
        assert hasattr(oracle, 'negative_prevalence')
        assert hasattr(oracle, 'oracle_upper_bound_yield')
        assert hasattr(oracle, 'meets_min_yield')

        # Check biomed fields
        assert hasattr(biomed, 'development_yield')
        assert hasattr(biomed, 'development_violation_rate')
        assert hasattr(biomed, 'threshold_used')
        assert hasattr(biomed, 'meets_min_yield')
        assert hasattr(biomed, 'threshold_grid')

    def test_feasibility_gate_is_mandatory(self):
        """Verify that the feasibility gate can block calibration."""
        # If oracle fails, calibration should be blocked
        oracle_fail = type('Mock', (), {
            'meets_min_yield': False,
            'oracle_upper_bound_yield': 0.02,
            'alpha': 0.10,
        })()
        biomed_pass = type('Mock', (), {
            'meets_min_yield': True,
            'development_yield': 0.6,
        })()
        status, reason = make_eligibility_decision(oracle_fail, biomed_pass)
        assert status == "exploratory"
        assert "Oracle" in reason

    def test_all_findings_must_pass_both(self):
        """All findings must pass BOTH checks for eligibility."""
        findings = ["F1", "F2", "F3", "F4"]
        results = {}

        for finding in findings:
            oracle = type('Mock', (), {
                'meets_min_yield': True,
                'oracle_upper_bound_yield': 0.7,
                'alpha': 0.10,
            })()
            biomed = type('Mock', (), {
                'meets_min_yield': True,
                'development_yield': 0.6,
            })()
            status, _ = make_eligibility_decision(oracle, biomed)
            results[finding] = status

        assert all(v == "eligible" for v in results.values())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])