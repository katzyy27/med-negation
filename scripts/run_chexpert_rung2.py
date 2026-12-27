#!/usr/bin/env python3
"""Rung 2 evaluation script for CheXpert-small.

Evaluates calibrated thresholds from rung 1 on radiologist labels (valid split).
This is generic infrastructure - does not depend on frozen scientific choices.
Uses synthetic data for testing; real data runs require rung 1 results.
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


def load_rung1_results(rung1_path: Path) -> Dict:
    """Load rung 1 calibration results."""
    with open(rung1_path) as f:
        return json.load(f)


def run_rung2_on_synthetic(
    rung1_results: Dict,
    n_test: int = 5000,
    delta: float = 0.10,
    seed: int = 42,
) -> Dict:
    """Run rung 2 evaluation on synthetic data.

    Uses the same scores as rung 1 but with different labels to simulate
    label-source shift (report labels vs radiologist labels).
    """
    # Extract rung 1 config
    alpha_values = rung1_results["config"]["alpha_values"]
    n_findings = len(rung1_results["config"]["findings"])

    # Generate new synthetic labels (simulating radiologist labels)
    # Different prevalence to simulate label shift
    rng = np.random.default_rng(seed + 100)
    scores = rng.uniform(0, 1, (n_test, n_findings)).astype(np.float32)
    labels = np.zeros((n_test, n_findings), dtype=np.int32)
    for j in range(n_findings):
        # Slightly different prevalence for radiologist labels
        prev = 0.07 + 0.20 * (j / max(1, n_findings - 1))
        labels[:, j] = rng.binomial(1, prev, n_test)

    results = {
        "config": {
            "alpha_values": alpha_values,
            "delta": rung1_results["config"]["delta"],
            "n_test": n_test,
            "findings": FINDINGS,
            "seed": seed,
        },
        "findings": {},
    }

    for j, finding in enumerate(FINDINGS):
        finding_results = {}
        grid = generate_fixed_threshold_grid("BiomedCLIP", finding)

        for alpha in alpha_values:
            for policy in chexpert_label_policies:
                rung1_alpha = rung1_results["findings"][finding][f"alpha_{alpha}_policy_{policy}"]
                cal_thresh = rung1_alpha["calibration"]["selected_threshold"]

                if cal_thresh is not None:
                    test_mask = scores[:, j] <= cal_thresh
                    n_ret = int(test_mask.sum())
                    n_viol = int(labels[test_mask, j].sum()) if n_ret > 0 else 0
                    yield_rate = n_ret / n_test
                    viol_frac = n_viol / n_ret if n_ret > 0 else None
                else:
                    n_ret = n_viol = 0
                    yield_rate = 0.0
                    viol_frac = None

                finding_results[f"alpha_{alpha}_policy_{policy}"] = {
                    "threshold_from_rung1": cal_thresh,
                    "test": {
                        "n_returned": n_ret,
                        "n_violations": n_viol,
                        "yield": yield_rate,
                        "violation_fraction": viol_frac,
                    },
                }

        results["findings"][finding] = finding_results

    return results


def main():
    parser = argparse.ArgumentParser(description="Run CheXpert rung 2 evaluation")
    parser.add_argument("--rung1-results", type=str, help="Path to rung 1 results JSON")
    parser.add_argument("--valid-csv", type=str, help="Path to valid.csv")
    parser.add_argument("--split-file", type=str, help="Path to split JSON file")
    parser.add_argument("--output", type=str, required=True, help="Output path")
    parser.add_argument("--delta", type=float, default=chexpert_delta, help="Delta for confidence")
    parser.add_argument("--label-policy", type=str, choices=chexpert_label_policies, default=chexpert_primary_label_policy, help="Label policy for valid set (though valid has no uncertain/blank)")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    parser.add_argument("--synthetic-test", action="store_true", help="Run on synthetic data for testing")
    parser.add_argument("--seed", type=int, default=20261106, help="Random seed")
    args = parser.parse_args()

    print("Running CheXpert rung 2 evaluation...")
    print(f"Delta: {args.delta}")
    print(f"Seed: {args.seed}")

    if args.synthetic_test:
        # Load or create dummy rung 1 results
        print("\n=== RUNNING ON SYNTHETIC DATA ===")
        if args.rung1_results:
            with open(args.rung1_results) as f:
                rung1_results = json.load(f)
        else:
            # Create minimal rung 1 results for testing
            rung1_results = {
                "config": {
                    "alpha_values": [chexpert_alpha_primary, chexpert_alpha_secondary],
                    "delta": args.delta,
                    "findings": FINDINGS,
                },
                "findings": {
                    f: {
                        f"alpha_{alpha}_policy_{policy}": {
                            "calibration": {"selected_threshold": 0.5}
                        }
                        for alpha in [chexpert_alpha_primary, chexpert_alpha_secondary]
                        for policy in chexpert_label_policies
                    }
                    for f in FINDINGS
                }
            }

        results = run_rung2_on_synthetic(
            rung1_results,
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
                test = alpha_data["test"]
                print(f"  {alpha_key}: thresh={alpha_data['threshold_from_rung1']}, "
                      f"test_yield={test['yield']:.3f}, test_viol={test['violation_fraction']}")

        print("\nSynthetic test complete.")
        return

    # Real data path
    if not args.rung1_results or not args.valid_csv or not args.split_file:
        print("ERROR: Real data run requires --rung1-results, --valid-csv, and --split-file")
        print("Use --synthetic-test for testing without frozen decisions.")
        sys.exit(1)

    print("\n=== REAL DATA PATH NOT YET IMPLEMENTED ===")
    sys.exit(1)


if __name__ == "__main__":
    main()