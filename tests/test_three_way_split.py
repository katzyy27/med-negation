"""Integration tests for three-way patient-level split."""
import pytest
import numpy as np
import pandas as pd

from scripts.chexpert_split import (
    load_chexpert_labels,
    get_frontal_patients,
    patient_level_split,
    verify_zero_overlap,
    compute_split_stats,
)


class TestThreeWaySplit:
    """Test three-way split implementation matches preregistration amendment."""

    def test_three_way_split_sizes(self):
        """Verify three-way split produces correct partition sizes."""
        n = 10000
        patient_ids = [f"p{i}" for i in range(n)]
        rng = np.random.default_rng(42)
        rng.shuffle(patient_ids)

        # Simulate train_frontal DataFrame
        df = pd.DataFrame({"patient_id": patient_ids})

        dev_ids, cal_ids, test_ids = patient_level_split(df, dev_frac=0.7, cal_frac=0.15, seed=20261106)

        assert len(dev_ids) == 7000  # 70%
        assert len(cal_ids) == 1500  # 15%
        assert len(test_ids) == 1500  # 15%

    def test_three_way_split_zero_overlap(self):
        """Verify zero overlap across all three partitions."""
        n = 10000
        patient_ids = [f"p{i}" for i in range(n)]
        df = pd.DataFrame({"patient_id": patient_ids})

        dev_ids, cal_ids, test_ids = patient_level_split(df, dev_frac=0.7, cal_frac=0.15, seed=20261106)

        # Verify zero overlap
        assert len(set(dev_ids) & set(cal_ids)) == 0
        assert len(set(dev_ids) & set(test_ids)) == 0
        assert len(set(cal_ids) & set(test_ids)) == 0

    def test_four_way_split_with_rung2(self):
        """Verify zero overlap including rung-2 valid set."""
        n_train = 64534
        train_patient_ids = [f"p{i}" for i in range(n_train)]
        valid_patient_ids = [f"v{i}" for i in range(200)]  # Disjoint from train

        df_train = pd.DataFrame({"patient_id": train_patient_ids})

        dev_ids, cal_ids, rung1_test_ids = patient_level_split(
            df_train, dev_frac=0.7, cal_frac=0.15, seed=20261106
        )
        rung2_test_ids = valid_patient_ids

        # Verify all four partitions disjoint
        verify_zero_overlap(dev_ids, cal_ids, rung1_test_ids, rung2_test_ids)

    def test_split_reproducibility(self):
        """Verify same seed produces identical splits."""
        n = 10000
        patient_ids = [f"p{i}" for i in range(n)]
        df = pd.DataFrame({"patient_id": patient_ids})

        dev1, cal1, test1 = patient_level_split(df, dev_frac=0.7, cal_frac=0.15, seed=20261106)
        dev2, cal2, test2 = patient_level_split(df, dev_frac=0.7, cal_frac=0.15, seed=20261106)

        assert dev1 == dev2
        assert cal1 == cal2
        assert test1 == test2

    def test_fraction_validation(self):
        """Verify fractions must sum to <= 1.0."""
        n = 10000
        df = pd.DataFrame({"patient_id": [f"p{i}" for i in range(n)]})

        # Valid fractions
        patient_level_split(df, dev_frac=0.7, cal_frac=0.15, seed=20261106)
        patient_level_split(df, dev_frac=0.6, cal_frac=0.2, seed=20261106)

        # Invalid fractions (sum > 1.0)
        with pytest.raises(AssertionError):
            patient_level_split(df, dev_frac=0.8, cal_frac=0.3, seed=20261106)

    def test_split_counts_on_generated_ids(self):
        """Verify split counts and zero overlap on generated synthetic IDs."""
        n = 10000
        patient_ids = [f"p{i}" for i in range(n)]
        rng = np.random.default_rng(42)
        rng.shuffle(patient_ids)

        # Simulate train_frontal DataFrame
        df = pd.DataFrame({"patient_id": patient_ids})

        dev_ids, cal_ids, test_ids = patient_level_split(df, dev_frac=0.7, cal_frac=0.15, seed=20261106)

        # Verify exact counts
        assert len(dev_ids) == 7000  # 70%
        assert len(cal_ids) == 1500  # 15%
        assert len(test_ids) == 1500  # 15%

        # Verify zero overlap
        assert len(set(dev_ids) & set(cal_ids)) == 0
        assert len(set(dev_ids) & set(test_ids)) == 0
        assert len(set(cal_ids) & set(test_ids)) == 0

        # Verify union equals all patients
        assert set(dev_ids) | set(cal_ids) | set(test_ids) == set(patient_ids)

        # Verify reproducibility with same seed
        dev_ids2, cal_ids2, test_ids2 = patient_level_split(df, dev_frac=0.7, cal_frac=0.15, seed=20261106)
        assert dev_ids == dev_ids2
        assert cal_ids == cal_ids2
        assert test_ids == test_ids2

        # Verify different seed produces different splits
        dev_ids3, cal_ids3, test_ids3 = patient_level_split(df, dev_frac=0.7, cal_frac=0.15, seed=999999)
        assert dev_ids != dev_ids3 or cal_ids != cal_ids3 or test_ids != test_ids3


class TestSplitFeasibilityGateSequencing:
    """Test that feasibility gate runs on development partition only."""

    def test_feasibility_uses_development_only(self):
        """Feasibility checks must use development partition, not calibration or test."""
        n = 5000
        # Create realistic separated scores
        dev_scores = np.zeros((n, 1), dtype=np.float32)
        dev_labels = np.zeros((n, 1), dtype=np.int32)
        n_pos = int(n * 0.05)
        n_neg = n - n_pos
        dev_scores[:n_neg, 0] = np.random.default_rng(0).uniform(0.0, 0.3, n_neg)
        dev_scores[n_neg:, 0] = np.random.default_rng(0).uniform(0.7, 1.0, n_pos)
        dev_labels[:n_neg, 0] = 0
        dev_labels[n_neg:, 0] = 1

        from src.feasibility import (
            oracle_yield_check,
            biomedclip_dev_feasibility_check,
            make_eligibility_decision,
        )

        threshold_grid = np.linspace(0.0, 1.0, 21)

        # These checks run on DEVELOPMENT data only
        oracle = oracle_yield_check("Test", dev_labels[:, 0], 0.10, 0.10, 0.05)
        biomed = biomedclip_dev_feasibility_check(
            "Test", dev_scores[:, 0], dev_labels[:, 0], threshold_grid,
            0.10, 0.10, 0.05, "strict"
        )

        # Both should pass with good separation
        assert oracle.meets_min_yield is True
        assert biomed.meets_min_yield is True

        status, _ = make_eligibility_decision(oracle, biomed)
        assert status == "eligible"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])