#!/usr/bin/env python3
"""Rung 1 calibration script for CheXpert-small.

Calibrates thresholds on report labels (train split), evaluates on held-out report labels (calibration split).
This is generic infrastructure - does not depend on frozen scientific choices.
Uses synthetic data for testing; real data runs require frozen findings/alphas/label-policy.
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.calibrate import (
    ThresholdGrid,
    run_calibration_single,
    CalibrationResult,
    generate_fixed_threshold_grid,
    generate_threshold_grid_from_development,
)
from scripts.chexpert_split import (
    load_chexpert_labels,
    get_all_frontal_images,
    compute_split_stats,
)
from src.constants import (
    chexpert_findings as FINDINGS,
    chexpert_alpha_primary,
    chexpert_alpha_secondary,
    chexpert_delta,
    chexpert_label_policies,
    chexpert_primary_label_policy,
    chexpert_min_yield,
    chexpert_split_seed,
    chexpert_dev_frac,
    chexpert_cal_frac,
)

from src.feasibility import (
    oracle_yield_check,
    biomedclip_dev_feasibility_check,
    make_eligibility_decision,
    OracleYieldResult,
    BiomedCLIPDevFeasibilityResult,
)


def apply_label_policy(
    labels: pd.DataFrame,
    findings: List[str],
    policy: str = "strict",
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply label policy to convert CheXpert labels to binary with explicit denominators.

    Args:
        labels: DataFrame with finding columns (1.0=pos, 0.0=neg, -1.0=unc, NaN=blank)
        findings: List of finding column names
        policy: "strict" (uncertain->1, blank->excluded), "lenient" (uncertain->0, blank->excluded),
                "blank_as_negative" (uncertain->1, blank->negative)

    Returns:
        Tuple of (binary label matrix, denominator mask matrix)
        - binary: (n_samples, n_findings) with 1=positive, 0=negative
        - denominator: (n_samples, n_findings) with 1=included in evaluation, 0=excluded
    """
    n = len(labels)
    binary = np.zeros((n, len(findings)), dtype=np.int32)
    denominator = np.ones((n, len(findings)), dtype=np.int32)

    for i, f in enumerate(findings):
        vals = labels[f].values
        if policy == "strict":
            # uncertain (-1) -> positive (1), blank (NaN) -> excluded (denominator=0)
            binary[:, i] = np.where(vals == 1.0, 1, np.where(vals == -1.0, 1, 0))
            denominator[:, i] = np.where(np.isnan(vals), 0, 1)
        elif policy == "lenient":
            # uncertain (-1) -> negative (0), blank (NaN) -> excluded (denominator=0)
            binary[:, i] = np.where(vals == 1.0, 1, 0)
            denominator[:, i] = np.where(np.isnan(vals), 0, 1)
        elif policy == "blank_as_negative":
            # uncertain (-1) -> positive (1), blank (NaN) -> negative (0), both included
            binary[:, i] = np.where(vals == 1.0, 1, np.where(vals == -1.0, 1, 0))
            denominator[:, i] = 1  # All included
        else:
            raise ValueError(f"Unknown policy: {policy}")

    return binary, denominator


def load_split_file(split_path: Path) -> Dict:
    """Load split file and return patient ID lists."""
    with open(split_path) as f:
        return json.load(f)


def filter_by_patients(df: pd.DataFrame, patient_ids: List[str]) -> pd.DataFrame:
    """Filter DataFrame to only include specified patient IDs (frontal only)."""
    return df[df["patient_id"].isin(patient_ids)].copy()


def generate_synthetic_chexpert_data(
    n_samples: int = 10000,
    n_findings: int = 4,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate synthetic CheXpert-like data for testing.

    Creates scores and labels with realistic violation rates.
    """
    rng = np.random.default_rng(seed)

    # Simulate CLIP-like cosine similarity scores [-1, 1] but mostly [0, 1] for presence
    scores = rng.uniform(0, 1, (n_samples, n_findings)).astype(np.float32)

    # Labels with varying prevalence
    labels = np.zeros((n_samples, n_findings), dtype=np.int32)
    for j in range(n_findings):
        # Prevalence between 0.05 and 0.30
        prev = 0.05 + 0.25 * (j / max(1, n_findings - 1))
        labels[:, j] = rng.binomial(1, prev, n_samples)

    return scores, labels


def run_rung1_on_synthetic(
    n_train: int = 10000,
    n_calibration: int = 5000,
    n_test: int = 5000,
    alpha_values: List[float] = None,
    delta: float = 0.10,
    seed: int = 42,
) -> Dict:
    """Run full rung 1 calibration on synthetic data for testing.

    Returns structured results for verification.
    """
    if alpha_values is None:
        alpha_values = [chexpert_alpha_primary, chexpert_alpha_secondary]

    scores, labels = generate_synthetic_chexpert_data(
        n_samples=n_train + n_calibration + n_test,
        n_findings=len(FINDINGS),
        seed=seed,
    )

    # Split
    train_scores = scores[:n_train]
    train_labels = labels[:n_train]
    cal_scores = scores[n_train:n_train+n_calibration]
    cal_labels = labels[n_train:n_train+n_calibration]
    test_scores = scores[n_train+n_calibration:]
    test_labels = labels[n_train+n_calibration:]

    # Generate threshold grids (fixed absolute grids for testing)
    grids = {}
    for j, f in enumerate(FINDINGS):
        grids[f] = generate_fixed_threshold_grid("BiomedCLIP", f)

    results = {
        "config": {
            "alpha_values": alpha_values,
            "delta": delta,
            "n_train": n_train,
            "n_calibration": n_calibration,
            "n_test": n_test,
            "findings": FINDINGS,
            "seed": seed,
            "label_policies": chexpert_label_policies,
        },
        "findings": {},
    }

    for j, finding in enumerate(FINDINGS):
        finding_results = {}
        grid = grids[finding]

        for alpha in alpha_values:
            for policy in chexpert_label_policies:
                # Calibration
                cal_result = run_calibration_single(
                    cal_scores[:, j], cal_labels[:, j], grid, alpha, delta,
                    "BiomedCLIP", finding
                )

                # Test evaluation
                if cal_result.selected_threshold is not None:
                    test_mask = test_scores[:, j] <= cal_result.selected_threshold
                    n_ret = int(test_mask.sum())
                    n_viol = int(test_labels[test_mask, j].sum()) if n_ret > 0 else 0
                    yield_rate = n_ret / len(test_scores)
                    viol_frac = n_viol / n_ret if n_ret > 0 else None
                else:
                    n_ret = n_viol = 0
                    yield_rate = 0.0
                    viol_frac = None

                finding_results[f"alpha_{alpha}_policy_{policy}"] = {
                    "calibration": {
                        "selected_threshold": cal_result.selected_threshold,
                        "selected_threshold_idx": cal_result.selected_threshold_idx,
                        "certified_thresholds": cal_result.certified_thresholds,
                        "failed_thresholds": cal_result.failed_thresholds,
                        "n_returned": cal_result.n_returned_at_selected,
                        "n_violations": cal_result.n_violations_at_selected,
                        "yield_at_selected": cal_result.yield_at_selected,
                        "abstained": cal_result.abstained,
                    },
                    "test": {
                        "n_returned": n_ret,
                        "n_violations": n_viol,
                        "yield": yield_rate,
                        "violation_fraction": viol_frac,
                    },
                }

        results["findings"][finding] = finding_results

    return results


def run_development_feasibility_check(
    dev_scores: np.ndarray,
    dev_labels: np.ndarray,
    findings: List[str],
    alpha: float,
    delta: float,
    min_yield: float,
    policy: str,
) -> Dict[str, Dict]:
    """
    Run development feasibility checks for all findings.

    Returns a dict with eligibility status per finding.
    """
    results = {}
    threshold_grid = np.linspace(0.0, 1.0, 21)  # Fixed absolute grid

    for j, finding in enumerate(findings):
        # Oracle check
        oracle_result = oracle_yield_check(
            finding, dev_labels[:, j], alpha, delta, min_yield
        )

        # BiomedCLIP development feasibility
        biomed_result = biomedclip_dev_feasibility_check(
            finding, dev_scores[:, j], dev_labels[:, j], threshold_grid,
            alpha, delta, min_yield, policy
        )

        # Eligibility decision
        status, reason = make_eligibility_decision(oracle_result, biomed_result)

        results[finding] = {
            "oracle": {
                "negative_prevalence": oracle_result.negative_prevalence,
                "oracle_upper_bound_yield": oracle_result.oracle_upper_bound_yield,
                "meets_min_yield": oracle_result.meets_min_yield,
            },
            "biomedclip_dev": {
                "development_yield": biomed_result.development_yield,
                "development_violation_rate": biomed_result.development_violation_rate,
                "threshold_used": biomed_result.threshold_used,
                "meets_min_yield": biomed_result.meets_min_yield,
            },
            "eligibility": {
                "status": status,
                "reason": reason,
            }
        }

    return results


def main():
    parser = argparse.ArgumentParser(description="Run CheXpert rung 1 calibration")
    parser.add_argument("--split-file", type=str, help="Path to split JSON file")
    parser.add_argument("--train-csv", type=str, help="Path to train.csv")
    parser.add_argument("--output", type=str, required=True, help="Output path")
    parser.add_argument("--alpha-values", type=float, nargs="+",
                        default=[chexpert_alpha_primary, chexpert_alpha_secondary], help="Alpha values")
    parser.add_argument("--delta", type=float, default=chexpert_delta, help="Delta for confidence")
    parser.add_argument("--label-policy", type=str, choices=chexpert_label_policies,
                        default=chexpert_primary_label_policy, help="Label policy")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    parser.add_argument("--synthetic-test", action="store_true", help="Run on synthetic data for testing")
    parser.add_argument("--seed", type=int, default=chexpert_split_seed, help="Random seed")
    args = parser.parse_args()

    print("Running CheXpert rung 1 calibration...")
    print(f"Alpha values: {args.alpha_values}")
    print(f"Delta: {args.delta}")
    print(f"Label policy: {args.label_policy}")
    print(f"Seed: {args.seed}")
    print(f"Findings: {FINDINGS}")

    if args.synthetic_test:
        # Run on synthetic data
        print("\n=== RUNNING ON SYNTHETIC DATA ===")
        results = run_rung1_on_synthetic(
            alpha_values=args.alpha_values,
            delta=args.delta,
            seed=args.seed,
        )

        # Save results
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nSynthetic test results saved to {output_path}")

        # Print summary
        print("\n=== SYNTHETIC TEST SUMMARY ===")
        for finding, finding_data in results["findings"].items():
            print(f"\n{finding}:")
            for alpha_key, alpha_data in finding_data.items():
                cal = alpha_data["calibration"]
                test = alpha_data["test"]
                print(f"  {alpha_key}: cal_thresh={cal['selected_threshold']}, "
                      f"abstained={cal['abstained']}, test_yield={test['yield']:.3f}, "
                      f"test_viol={test['violation_fraction']}")

        print("\nSynthetic test complete.")
        return

    # Real data path (requires split file, train CSV, frozen decisions)
    if not args.split_file or not args.train_csv:
        print("ERROR: Real data run requires --split-file and --train-csv")
        print("Use --synthetic-test for testing without frozen decisions.")
        sys.exit(1)

    print("\n=== REAL DATA PATH NOT YET IMPLEMENTED ===")
    print("Requires: frozen findings/alphas/label-policy in src/constants.py")
    sys.exit(1)


if __name__ == "__main__":
    main()