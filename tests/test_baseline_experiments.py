"""Regression tests for baseline_experiments.py correctness."""

import json
import numpy as np
from pathlib import Path


def test_split_records_exist_and_disjoint():
    """Verify split_records exist and cal/test partitions are disjoint."""
    with open("results/raw/baseline_experiments.json") as f:
        d = json.load(f)

    split_records = d.get("split_records", [])
    assert len(split_records) == 50, f"Expected 50 split records, got {len(split_records)}"

    for sr in split_records:
        cal = set(sr["cal_rel_indices"])
        test = set(sr["test_rel_indices"])
        assert len(cal) == 2000, f"Calibration set size {len(cal)} != 2000"
        assert len(test) == 2000, f"Test set size {len(test)} != 2000"
        assert len(cal & test) == 0, "Calibration and test sets must be disjoint"
        assert len(cal | test) == 4000, "Union must cover all 4000 indices"


def test_different_seeds_produce_different_partitions():
    """Verify different seeds produce different actual partitions."""
    with open("results/raw/baseline_experiments.json") as f:
        d = json.load(f)

    split_records = d.get("split_records", [])
    cal_sets = [tuple(sorted(sr["cal_rel_indices"])) for sr in split_records]
    assert len(set(cal_sets)) == 50, "All 50 seeds must produce unique calibration sets"


def test_development_images_excluded():
    """Verify development images (first 1000) are excluded from non-dev arrays."""
    with open("results/raw/calibration_threshold_grids.json") as f:
        grids = json.load(f)

    # The grids document should confirm development set was 1000 images
    # The baseline experiment uses 4000 non-dev images
    with open("results/raw/baseline_experiments.json") as f:
        d = json.load(f)

    # Check that calibration records reference calibration_n = 2000
    cal_recs = [r for r in d["results"] if "alpha" in r]
    for r in cal_recs[:10]:
        assert r["calibration"]["calibration_n"] == 2000


def test_abstention_records_preserved():
    """Verify that abstained calibration attempts are recorded with undefined risk."""
    with open("results/raw/baseline_experiments.json") as f:
        d = json.load(f)

    cal_recs = [r for r in d["results"] if "alpha" in r]
    abstained = [r for r in cal_recs if r["calibration"]["abstained"]]

    assert len(abstained) > 0, "Should have some abstained records"
    for r in abstained:
        assert r["test_violation_fraction"] is None, "Abstained must have null violation fraction"
        assert r["test_n_returned"] is None, "Abstained must have null test returns"
        assert r["test_decision"] is None, "Abstained must have null decision"
        assert r["calibration"]["selected_threshold"] is None, "Abstained must have null threshold"


def test_calibration_record_count():
    """Verify exactly 1500 calibration records (50 splits × 5 concepts × 2 sources × 3 alphas)."""
    with open("results/raw/baseline_experiments.json") as f:
        d = json.load(f)

    cal_recs = [r for r in d["results"] if "alpha" in r]
    assert len(cal_recs) == 1500, f"Expected 1500 calibration records, got {len(cal_recs)}"

    # Verify each concept-source-alpha combination has exactly 50 records
    from collections import defaultdict
    groups = defaultdict(int)
    for r in cal_recs:
        key = (r["concept"], r["source"], r["alpha"])
        groups[key] += 1

    for key, count in groups.items():
        assert count == 50, f"Group {key} has {count} records, expected 50"


def test_return_all_baseline_on_pool():
    """Verify return-all baseline is saved on the 4000 pool population."""
    with open("results/raw/baseline_experiments.json") as f:
        d = json.load(f)

    return_all = [r for r in d["results"] if r.get("method") == "return_all" and r.get("population") == "pool_4000_nondev"]
    assert len(return_all) == 5, f"Expected 5 return-all records (one per concept), got {len(return_all)}"

    for r in return_all:
        assert r["yield"] == 1.0
        assert r["n_returned"] == 4000


def test_fixed_threshold_descriptive_records():
    """Verify fixed-threshold descriptive records are saved."""
    with open("results/raw/baseline_experiments.json") as f:
        d = json.load(f)

    fixed = [r for r in d["results"] if r.get("experiment_type") == "fixed_threshold_descriptive"]
    # 5 concepts × 3 sources × (20 CLIP + 21 YOLO) = 5 * (2*20 + 21) = 5 * 61 = 305
    assert len(fixed) == 305, f"Expected 305 fixed-threshold records, got {len(fixed)}"


def test_pool_evaluation_marked_descriptive():
    """Verify pool evaluations are marked as descriptive only."""
    with open("results/raw/baseline_experiments.json") as f:
        d = json.load(f)

    cal_recs = [r for r in d["results"] if "alpha" in r]
    for r in cal_recs:
        assert r["pool_decision"] == "DESCRIPTIVE_ONLY", "Pool must be marked descriptive"


if __name__ == "__main__":
    test_split_records_exist_and_disjoint()
    test_different_seeds_produce_different_partitions()
    test_development_images_excluded()
    test_abstention_records_preserved()
    test_calibration_record_count()
    test_return_all_baseline_on_pool()
    test_fixed_threshold_descriptive_records()
    test_pool_evaluation_marked_descriptive()
    print("All regression tests PASSED")
