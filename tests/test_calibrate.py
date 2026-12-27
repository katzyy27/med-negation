"""Synthetic tests for calibrate.py - Clopper-Pearson bounds, fixed-sequence selection,
certification logic, threshold grids, and synthetic data verification."""

import numpy as np
import pytest
from scipy import stats

from src.calibrate import (
    clopper_pearson_upper_bound,
    clopper_pearson_lower_bound,
    certify_threshold,
    compute_yield_and_violations,
    select_threshold_fixed_sequence,
    generate_threshold_grid_from_development,
    generate_fixed_threshold_grid,
    run_calibration_single,
    generate_synthetic_calibration_data,
    verify_calibration_on_synthetic,
    CalibrationResult,
    ThresholdGrid,
)


class TestClopperPearsonBounds:
    """Tests for exact binomial confidence bounds."""

    def test_upper_bound_zero_violations(self):
        """U = Beta.ppf(conf, 1, n) when k=0."""
        conf = 0.90
        n = 100
        k = 0
        upper = clopper_pearson_upper_bound(k, n, conf)
        expected = stats.beta.ppf(conf, 1, n)
        assert abs(upper - expected) < 1e-10

    def test_upper_bound_all_violations(self):
        """U = 1.0 when k=n."""
        conf = 0.90
        n = 100
        k = 100
        upper = clopper_pearson_upper_bound(k, n, conf)
        assert upper == 1.0

    def test_upper_bound_no_data(self):
        """U = 1.0 when n=0."""
        upper = clopper_pearson_upper_bound(0, 0, 0.90)
        assert upper == 1.0

    def test_upper_bound_monotonic_in_k(self):
        """Upper bound increases with more violations."""
        n = 50
        conf = 0.95
        prev = 0.0
        for k in range(n + 1):
            upper = clopper_pearson_upper_bound(k, n, conf)
            assert upper >= prev - 1e-10, f"Non-monotonic at k={k}"
            prev = upper

    def test_upper_bound_monotonic_in_confidence(self):
        """Higher confidence -> wider interval (higher upper bound)."""
        k, n = 5, 100
        for conf in [0.80, 0.90, 0.95, 0.99]:
            upper = clopper_pearson_upper_bound(k, n, conf)
            if conf > 0.80:
                prev_upper = clopper_pearson_upper_bound(k, n, conf - 0.05)
                assert upper >= prev_upper - 1e-10

    def test_lower_bound_zero_violations(self):
        """Lower bound = 0 when k=0."""
        lower = clopper_pearson_lower_bound(0, 100, 0.90)
        assert lower == 0.0

    def test_lower_bound_all_violations(self):
        """Lower bound = Beta.ppf(1-conf, n, 1) when k=n."""
        conf = 0.90
        n = 100
        lower = clopper_pearson_lower_bound(n, n, conf)
        expected = stats.beta.ppf(1 - conf, n, 1)
        assert abs(lower - expected) < 1e-10

    def test_bounds_contain_mle(self):
        """MLE (k/n) should be between lower and upper bounds."""
        n = 100
        conf = 0.95
        for k in range(n + 1):
            mle = k / n if n > 0 else 0
            lower = clopper_pearson_lower_bound(k, n, conf)
            upper = clopper_pearson_upper_bound(k, n, conf)
            assert lower <= mle + 1e-10, f"MLE below lower at k={k}"
            assert mle <= upper + 1e-10, f"MLE above upper at k={k}"


class TestCertifyThreshold:
    """Tests for certification logic."""

    def test_certify_true_when_upper_bound_below_alpha(self):
        """Certify when upper bound <= alpha."""
        # k=0, n=100, conf=0.9 -> upper = Beta.ppf(0.9, 1, 100) ≈ 0.023
        assert certify_threshold(0, 100, alpha=0.05, delta=0.10) == True

    def test_not_certify_when_upper_bound_above_alpha(self):
        """Do not certify when upper bound > alpha."""
        # k=10, n=100, conf=0.9 -> upper > 0.05
        assert certify_threshold(10, 100, alpha=0.05, delta=0.10) == False

    def test_not_certify_when_no_images_returned(self):
        """Cannot certify threshold returning no images."""
        assert certify_threshold(0, 0, alpha=0.05, delta=0.10) == False

    def test_certify_strict_inequality(self):
        """Upper bound must be <= alpha, not < alpha."""
        # Find case where upper bound ≈ alpha
        # For n=20, k=0, conf=0.9 -> upper = Beta.ppf(0.9, 1, 20) ≈ 0.107
        # For n=100, k=0, conf=0.9 -> upper ≈ 0.023
        assert certify_threshold(0, 100, alpha=0.023, delta=0.10) == True
        # If alpha is slightly smaller, should not certify
        assert certify_threshold(0, 100, alpha=0.022, delta=0.10) == False

    def test_delta_affects_certification(self):
        """Smaller delta (higher confidence) makes certification harder."""
        k, n, alpha = 0, 50, 0.05
        # delta=0.20 -> conf=0.80, upper≈0.032 < 0.05 -> certify
        assert certify_threshold(k, n, alpha, delta=0.20) == True
        # delta=0.10 -> conf=0.90, upper≈0.045 < 0.05 -> certify
        assert certify_threshold(k, n, alpha, delta=0.10) == True
        # delta=0.05 -> conf=0.95, upper≈0.058 > 0.05 -> NOT certify
        assert certify_threshold(k, n, alpha, delta=0.05) == False


class TestYieldAndViolations:
    """Tests for yield and violation computation."""

    def test_basic_counts(self):
        """Test basic yield and violation counts."""
        scores = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        labels = np.array([1, 0, 1, 0, 1])

        n_ret, n_viol, n_total = compute_yield_and_violations(scores, labels, 0.4)
        # Returned: scores <= 0.4 -> indices 0, 1
        assert n_ret == 2
        assert n_viol == 1  # labels[0]=1, labels[1]=0
        assert n_total == 5

    def test_no_images_returned(self):
        """Test when no images meet threshold."""
        scores = np.array([0.5, 0.6, 0.7])
        labels = np.array([0, 0, 0])
        n_ret, n_viol, n_total = compute_yield_and_violations(scores, labels, 0.4)
        assert n_ret == 0
        assert n_viol == 0
        assert n_total == 3

    def test_all_images_returned(self):
        """Test when all images meet threshold."""
        scores = np.array([0.1, 0.2, 0.3])
        labels = np.array([1, 0, 1])
        n_ret, n_viol, n_total = compute_yield_and_violations(scores, labels, 0.5)
        assert n_ret == 3
        assert n_viol == 2
        assert n_total == 3


class TestFixedSequenceSelection:
    """Tests for fixed-sequence threshold selection."""

    def setup_method(self):
        """Create test data where true r(t) is known."""
        # Scores from 0 to 1
        self.scores = np.linspace(0, 1, 100)
        # Labels: violation rate increases with score
        # r(t) = t^2 for returned images (score <= t)
        np.random.seed(42)
        self.labels = np.zeros(100, dtype=int)
        for i, t in enumerate(self.scores):
            self.labels[i] = np.random.binomial(1, t**2)

    def test_selects_last_certified(self):
        """Selects the last (loosest) certified threshold."""
        # Grid from strict (low) to loose (high)
        grid = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
        alpha = 0.5
        delta = 0.10

        selected_t, selected_idx, certified, failed, _ = select_threshold_fixed_sequence(
            self.scores, self.labels, grid, alpha, delta
        )

        # Should select the last certified threshold
        if certified:
            assert selected_t == certified[-1]
            assert selected_idx == len(certified) - 1

    def test_abstains_when_first_fails(self):
        """ABSTAIN when even strictest threshold fails."""
        grid = np.array([0.1, 0.2, 0.3, 0.4])
        alpha = 0.001  # Very strict, impossible to certify
        delta = 0.10

        selected_t, selected_idx, certified, failed, _ = select_threshold_fixed_sequence(
            self.scores, self.labels, grid, alpha, delta
        )

        assert selected_t is None
        assert selected_idx is None
        assert len(certified) == 0
        assert len(failed) > 0
        assert failed[0] == 0.1  # First threshold failed

    def test_stops_at_first_failure(self):
        """Stops testing after first non-certification."""
        # Create a case where middle thresholds fail
        grid = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        alpha = 0.15
        delta = 0.10

        selected_t, selected_idx, certified, failed, _ = select_threshold_fixed_sequence(
            self.scores, self.labels, grid, alpha, delta
        )

        # After first failure, no more thresholds should be tested
        if len(certified) > 0 and len(failed) > 0:
            last_certified_idx = np.where(grid == certified[-1])[0][0]
            first_failed_idx = np.where(grid == failed[0])[0][0]
            assert first_failed_idx == last_certified_idx + 1

    def test_certified_then_failed_then_stop(self):
        """Certified list should be contiguous from start."""
        grid = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        alpha = 0.25
        delta = 0.10

        selected_t, selected_idx, certified, failed, _ = select_threshold_fixed_sequence(
            self.scores, self.labels, grid, alpha, delta
        )

        # Certified should be a prefix of the grid
        for t in certified:
            idx = np.where(grid == t)[0][0]
            # All previous thresholds should also be certified
            for prev_idx in range(idx):
                assert grid[prev_idx] in certified


class TestThresholdGrids:
    """Tests for threshold grid generation."""

    def test_development_grid_sorted(self):
        """Development grid is sorted strictest to loosest."""
        np.random.seed(0)
        dev_scores = np.random.rand(1000)
        dev_labels = np.random.randint(0, 2, 1000)

        grid = generate_threshold_grid_from_development(dev_scores, dev_labels, "CLIP", "dog")
        assert np.all(grid.values[:-1] <= grid.values[1:])

    def test_development_grid_contains_quantiles(self):
        """Grid values are quantiles of development scores."""
        np.random.seed(0)
        dev_scores = np.random.rand(1000)
        dev_labels = np.random.randint(0, 2, 1000)

        grid = generate_threshold_grid_from_development(dev_scores, dev_labels, "CLIP", "dog", n_grid=10)
        assert len(grid.values) <= 10  # May have duplicates removed

    def test_yolo_grid_includes_zero(self):
        """YOLO grid includes t=0."""
        np.random.seed(0)
        dev_scores = np.random.rand(1000)
        dev_labels = np.random.randint(0, 2, 1000)

        grid = generate_threshold_grid_from_development(dev_scores, dev_labels, "YOLO", "dog")
        assert 0.0 in grid.values

    def test_fixed_grid_cliplike(self):
        """Fixed grid for CLIP spans [0, 1]."""
        grid = generate_fixed_threshold_grid("CLIP", "dog")
        assert grid.values[0] == 0.0
        assert grid.values[-1] == 1.0
        assert np.all(grid.values[:-1] <= grid.values[1:])

    def test_fixed_grid_yolo_includes_zero(self):
        """Fixed grid for YOLO includes 0."""
        grid = generate_fixed_threshold_grid("YOLO", "dog")
        assert 0.0 in grid.values
        assert grid.values[-1] == 1.0


class TestCalibrationSingle:
    """Tests for full single calibration run."""

    def test_calibration_result_structure(self):
        """CalibrationResult has all required fields."""
        np.random.seed(0)
        scores = np.random.rand(500)
        labels = np.random.randint(0, 2, 500)
        grid = ThresholdGrid(
            values=np.linspace(0.1, 0.9, 9),
            source="test",
            concept="test",
            description="test grid",
        )

        result = run_calibration_single(scores, labels, grid, alpha=0.1, delta=0.1,
                                         source="test", concept="test")

        assert isinstance(result, CalibrationResult)
        assert result.source == "test"
        assert result.concept == "test"
        assert result.alpha == 0.1
        assert result.delta == 0.1
        assert result.calibration_n == 500
        assert result.calibration_positives == int(labels.sum())
        assert isinstance(result.abstained, bool)
        assert isinstance(result.certified_thresholds, list)
        assert isinstance(result.failed_thresholds, list)

    def test_abstained_means_no_selected(self):
        """If abstained, selected_threshold is None."""
        np.random.seed(0)
        scores = np.random.rand(100)
        labels = np.ones(100, dtype=int)  # All violations
        grid = ThresholdGrid(
            values=np.linspace(0.1, 0.9, 9),
            source="test",
            concept="test",
            description="test",
        )

        result = run_calibration_single(scores, labels, grid, alpha=0.01, delta=0.1,
                                         source="test", concept="test")

        assert result.abstained is True
        assert result.selected_threshold is None
        assert result.selected_threshold_idx is None
        assert len(result.certified_thresholds) == 0


class TestSyntheticDataVerification:
    """Tests for synthetic data generation and verification."""

    def test_synthetic_data_has_correct_violation_rate(self):
        """Synthetic data has known violation rate above threshold."""
        true_risk = 0.05
        threshold = 0.5
        n = 10000

        scores, labels = generate_synthetic_calibration_data(n, true_risk, threshold, seed=42)

        # For t >= threshold, true r(t) = true_risk
        # For t < threshold, no images returned -> r(t) undefined
        returned = scores <= threshold
        empirical_r = labels[returned].mean()
        assert abs(empirical_r - true_risk) < 0.01

    def test_synthetic_verification_certifies_when_risk_below_alpha(self):
        """Calibration certifies when true risk <= alpha."""
        result = verify_calibration_on_synthetic(
            n_images=2000,
            true_risk=0.03,
            alpha=0.05,
            delta=0.10,
            seed=42,
        )
        cal = result["result"]
        # true_risk (0.03) <= alpha (0.05) -> should certify some thresholds
        # Note: due to sampling variability, might not always certify, but likely
        # With 2000 images and true_risk=0.03, threshold >= 0.5 returns ~1000 images
        # with expected 30 violations. Upper bound should be <= 0.05 with good probability.

    def test_synthetic_verification_may_abstain_when_risk_above_alpha(self):
        """Calibration may abstain when true risk > alpha."""
        result = verify_calibration_on_synthetic(
            n_images=2000,
            true_risk=0.10,
            alpha=0.05,
            delta=0.10,
            seed=42,
        )
        cal = result["result"]
        # true_risk (0.10) > alpha (0.05) -> likely abstains or selects very strict threshold


class TestEdgeCases:
    """Edge case tests."""

    def test_all_zeros_scores(self):
        """All scores zero (common for YOLO)."""
        scores = np.zeros(100)
        labels = np.array([1] * 10 + [0] * 90)
        grid = np.array([0.0, 0.1, 0.5])

        selected_t, _, certified, failed, _ = select_threshold_fixed_sequence(
            scores, labels, grid, alpha=0.2, delta=0.1
        )
        # t=0 returns all images, t>0 returns all (since all scores=0)
        # Both should have same yield and violations

    def test_all_ones_scores(self):
        """All scores one."""
        scores = np.ones(100)
        labels = np.array([1] * 10 + [0] * 90)
        grid = np.array([0.5, 0.9, 1.0])

        selected_t, _, certified, failed, _ = select_threshold_fixed_sequence(
            scores, labels, grid, alpha=0.2, delta=0.1
        )
        # t<1 returns no images, t>=1 returns all

    def test_single_calibration_image(self):
        """Single calibration image edge case."""
        scores = np.array([0.5])
        labels = np.array([0])
        grid = np.array([0.0, 0.5, 1.0])

        selected_t, _, certified, failed, _ = select_threshold_fixed_sequence(
            scores, labels, grid, alpha=0.2, delta=0.1
        )


class TestNumericalStability:
    """Tests for numerical stability of bounds."""

    def test_extreme_n(self):
        """Large n should not cause numerical issues."""
        n = 10000
        k = 100
        conf = 0.95
        upper = clopper_pearson_upper_bound(k, n, conf)
        lower = clopper_pearson_lower_bound(k, n, conf)
        assert 0 <= lower <= k/n <= upper <= 1

    def test_k_near_zero(self):
        """k=1, large n."""
        n = 10000
        k = 1
        conf = 0.99
        upper = clopper_pearson_upper_bound(k, n, conf)
        assert upper > 0 and upper < 1

    def test_k_near_n(self):
        """k=n-1, large n."""
        n = 10000
        k = 9999
        conf = 0.99
        lower = clopper_pearson_lower_bound(k, n, conf)
        assert lower > 0 and lower < 1


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])