"""Independent exact-binomial reference value tests for MIMIC transfer evaluation.

These tests verify Clopper-Pearson calculations against independently derived
numerical expectations. No synthetic test data from the engine is used;
all expected values are hard-coded from independent computation.
"""

import numpy as np
from src.mimic_transfer_eval import clopper_pearson_upper_bound, clopper_pearson_lower_bound


class TestReferenceTableA:
    """Reference Table A: Minimum returned count for target alpha = 0.10.

    For each assumed violation rate, find the smallest positive integer n
    such that the exact one-sided Clopper-Pearson upper bound is <= 0.10.
    """

    def test_rate_0_percent(self):
        """Rate 0% (k=0): min n = 22 at delta=0.10"""
        for n in range(1, 50):
            ub = clopper_pearson_upper_bound(0, n, 0.90)
            if ub <= 0.10:
                assert n == 22, f"Expected n=22, got n={n} (UB={ub:.6f})"
                return
        assert False, "No n found with UB <= 0.10"

    def test_rate_2_percent(self):
        """Rate 2%: min n = 38 at delta=0.10"""
        for n in range(1, 100):
            k = int(np.ceil(0.02 * n))
            ub = clopper_pearson_upper_bound(k, n, 0.90)
            if ub <= 0.10:
                assert n == 38, f"Expected n=38, got n={n} (k={k}, UB={ub:.6f})"
                return
        assert False, "No n found with UB <= 0.10"

    def test_rate_4_percent(self):
        """Rate 4%: min n = 65 at delta=0.10"""
        for n in range(1, 150):
            k = int(np.ceil(0.04 * n))
            ub = clopper_pearson_upper_bound(k, n, 0.90)
            if ub <= 0.10:
                assert n == 65, f"Expected n=65, got n={n} (k={k}, UB={ub:.6f})"
                return
        assert False, "No n found with UB <= 0.10"

    def test_rate_6_percent(self):
        """Rate 6%: min n = 116 at delta=0.10"""
        for n in range(1, 200):
            k = int(np.ceil(0.06 * n))
            ub = clopper_pearson_upper_bound(k, n, 0.90)
            if ub <= 0.10:
                assert n == 116, f"Expected n=116, got n={n} (k={k}, UB={ub:.6f})"
                return
        assert False, "No n found with UB <= 0.10"

    def test_rate_8_percent(self):
        """Rate 8%: min n = 424 at delta=0.10"""
        for n in range(1, 500):
            k = int(np.ceil(0.08 * n))
            ub = clopper_pearson_upper_bound(k, n, 0.90)
            if ub <= 0.10:
                assert n == 424, f"Expected n=424, got n={n} (k={k}, UB={ub:.6f})"
                return
        assert False, "No n found with UB <= 0.10"

    def test_rate_0_percent_bonferroni(self):
        """Rate 0% at delta/3: min n = 33"""
        for n in range(1, 60):
            ub = clopper_pearson_upper_bound(0, n, 1.0 - 0.10/3)
            if ub <= 0.10:
                assert n == 33, f"Expected n=33, got n={n} (UB={ub:.6f})"
                return
        assert False, "No n found with UB <= 0.10"


class TestReferenceTableB:
    """Reference Table B: Maximum allowable violations for given n_returned.

    Find the largest integer k such that the exact upper bound is <= 0.10.
    """

    def test_n_117_delta_010(self):
        """n=117, delta=0.10: max k = 7"""
        max_k = -1
        for k in range(0, 30):
            ub = clopper_pearson_upper_bound(k, 117, 0.90)
            if ub <= 0.10:
                max_k = k
            else:
                break
        assert max_k == 7, f"Expected max k=7, got {max_k}"

    def test_n_146_delta_010(self):
        """n=146, delta=0.10: max k = 9"""
        max_k = -1
        for k in range(0, 30):
            ub = clopper_pearson_upper_bound(k, 146, 0.90)
            if ub <= 0.10:
                max_k = k
            else:
                break
        assert max_k == 9, f"Expected max k=9, got {max_k}"

    def test_n_234_delta_010(self):
        """n=234, delta=0.10: max k = 17"""
        max_k = -1
        for k in range(0, 50):
            ub = clopper_pearson_upper_bound(k, 234, 0.90)
            if ub <= 0.10:
                max_k = k
            else:
                break
        assert max_k == 17, f"Expected max k=17, got {max_k}"

    def test_n_293_delta_010(self):
        """n=293, delta=0.10: max k = 22"""
        max_k = -1
        for k in range(0, 60):
            ub = clopper_pearson_upper_bound(k, 293, 0.90)
            if ub <= 0.10:
                max_k = k
            else:
                break
        assert max_k == 22, f"Expected max k=22, got {max_k}"

    def test_n_117_delta_div3(self):
        """n=117, delta/3: max k = 5"""
        max_k = -1
        for k in range(0, 30):
            ub = clopper_pearson_upper_bound(k, 117, 1.0 - 0.10/3)
            if ub <= 0.10:
                max_k = k
            else:
                break
        assert max_k == 5, f"Expected max k=5, got {max_k}"

    def test_n_146_delta_div3(self):
        """n=146, delta/3: max k = 7"""
        max_k = -1
        for k in range(0, 30):
            ub = clopper_pearson_upper_bound(k, 146, 1.0 - 0.10/3)
            if ub <= 0.10:
                max_k = k
            else:
                break
        assert max_k == 7, f"Expected max k=7, got {max_k}"

    def test_n_234_delta_div3(self):
        """n=234, delta/3: max k = 14"""
        max_k = -1
        for k in range(0, 50):
            ub = clopper_pearson_upper_bound(k, 234, 1.0 - 0.10/3)
            if ub <= 0.10:
                max_k = k
            else:
                break
        assert max_k == 14, f"Expected max k=14, got {max_k}"

    def test_n_293_delta_div3(self):
        """n=293, delta/3: max k = 19"""
        max_k = -1
        for k in range(0, 60):
            ub = clopper_pearson_upper_bound(k, 293, 1.0 - 0.10/3)
            if ub <= 0.10:
                max_k = k
            else:
                break
        assert max_k == 19, f"Expected max k=19, got {max_k}"


class TestBoundaryChecks:
    """Critical boundary checks from the protocol specification."""

    def test_zero_violations_21_returned_not_supported(self):
        """0 violations out of 21 returned: UB ~ 0.1038495, NOT SUPPORTED"""
        ub = clopper_pearson_upper_bound(0, 21, 0.90)
        assert ub > 0.10, f"Expected UB > 0.10, got {ub:.6f}"
        # Verify approximate value
        assert abs(ub - 0.1038495) < 0.0001, f"UB={ub:.6f}"

    def test_zero_violations_22_returned_supported(self):
        """0 violations out of 22 returned: UB ~ 0.0993720, SUPPORTED"""
        ub = clopper_pearson_upper_bound(0, 22, 0.90)
        assert ub <= 0.10, f"Expected UB <= 0.10, got {ub:.6f}"
        # Verify approximate value
        assert abs(ub - 0.0993720) < 0.0001, f"UB={ub:.6f}"

    def test_zero_violations_21_returned_bonferroni(self):
        """0 violations out of 21 returned at delta/3: UB > 0.10"""
        ub = clopper_pearson_upper_bound(0, 21, 1.0 - 0.10/3)
        assert ub > 0.10, f"Expected UB > 0.10, got {ub:.6f}"

    def test_zero_violations_33_returned_bonferroni(self):
        """0 violations out of 33 returned at delta/3: UB <= 0.10"""
        ub = clopper_pearson_upper_bound(0, 33, 1.0 - 0.10/3)
        assert ub <= 0.10, f"Expected UB <= 0.10, got {ub:.6f}"


class TestTwoSidedIntervals:
    """Verify two-sided 95% Clopper-Pearson intervals."""

    def test_zero_violations(self):
        """k=0, n=50: two-sided 95% interval should be [0, UB]"""
        lower, upper = clopper_pearson_lower_bound(0, 50, 0.95), clopper_pearson_upper_bound(0, 50, 0.975)
        # Actually use the two-sided function
        from src.mimic_transfer_eval import clopper_pearson_two_sided
        lower, upper = clopper_pearson_two_sided(0, 50, 0.95)
        assert lower == 0.0
        assert 0 < upper < 1.0

    def test_all_violations(self):
        """k=n, n=50: two-sided 95% interval should be [LB, 1]"""
        from src.mimic_transfer_eval import clopper_pearson_two_sided
        lower, upper = clopper_pearson_two_sided(50, 50, 0.95)
        assert upper == 1.0
        assert 0.0 < lower < 1.0

    def test_symmetric_case(self):
        """k=25, n=50: two-sided 95% interval should be symmetric-ish"""
        from src.mimic_transfer_eval import clopper_pearson_two_sided
        lower, upper = clopper_pearson_two_sided(25, 50, 0.95)
        assert 0.0 < lower < 0.5 < upper < 1.0


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])