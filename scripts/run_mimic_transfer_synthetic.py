#!/usr/bin/env python3
"""Synthetic-only MIMIC-CXR transfer evaluation CLI.

This script runs a complete synthetic evaluation of the frozen CheXpert
presence heads and thresholds on synthetic MIMIC-CXR data.

NO REAL DATA IS ACCESSED. No file paths, no model inference, no dataset loaders,
no credentials, no network requests. All inputs are generated in memory.

Output is clearly labeled as synthetic test data and written to a git-ignored
location to prevent confusion with real experimental results.

Usage:
    python scripts/run_mimic_transfer_synthetic.py [--seed SEED] [--n-patients N]

Options:
    --seed SEED          Random seed for synthetic data (default: 20261120)
    --n-patients N       Number of synthetic patients (default: 2000)
    --output-dir DIR     Output directory (default: results/raw/synthetic)
    --help               Show this help and exit

This script explicitly refuses any user-supplied file path or unrecognized
CLI argument.
"""

import argparse
import json
import sys
from pathlib import Path
import numpy as np

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.mimic_transfer_eval import (
    LabelPolicy,
    Decision,
    get_frozen_thresholds,
    evaluate_all_findings,
    serialize_all_results,
    generate_synthetic_mimic_cohort,
    generate_synthetic_mimic_images,
    apply_option2_sampling,
)


SYNTHETIC_DISCLAIMER = (
    "SYNTHETIC TEST DATA — NOT MIMIC RESULTS — NOT SCIENTIFIC EVIDENCE"
)


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser with strict argument handling."""
    parser = argparse.ArgumentParser(
        description="Synthetic-only MIMIC-CXR transfer evaluation",
        add_help=True,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261120,
        help="Random seed for synthetic data generation (default: 20261120)",
    )
    parser.add_argument(
        "--n-patients",
        type=int,
        default=2000,
        help="Number of synthetic patients to generate (default: 2000)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/raw/synthetic",
        help="Output directory for synthetic results (default: results/raw/synthetic)",
    )
    return parser


def validate_args(args: argparse.Namespace, unknown_args: list) -> None:
    """Validate arguments and reject any unrecognized ones."""
    if unknown_args:
        raise ValueError(
            f"Unrecognized arguments: {unknown_args}. "
            "This synthetic CLI does not accept file paths or data arguments."
        )

    if args.n_patients <= 0:
        raise ValueError("--n-patients must be positive")

    if args.seed < 0:
        raise ValueError("--seed must be non-negative")


def run_synthetic_evaluation(
    seed: int,
    n_patients: int,
    output_dir: Path,
) -> dict:
    """Run complete synthetic evaluation pipeline."""

    print(f"{SYNTHETIC_DISCLAIMER}")
    print(f"Seed: {seed}")
    print(f"Patients: {n_patients}")
    print(f"Output: {output_dir}")
    print()

    # 1. Generate synthetic MIMIC cohort
    print("Generating synthetic MIMIC cohort...")
    scores_dict, labels_dict, subject_ids = generate_synthetic_mimic_cohort(
        n_patients=n_patients,
        n_findings=3,
        seed=seed,
    )
    print(f"  Generated {len(subject_ids)} subjects with 3 findings")

    # 2. Generate synthetic image metadata and apply Option 2 sampling
    print("Generating synthetic image metadata and applying Option 2 sampling...")
    images_by_subject = generate_synthetic_mimic_images(
        subject_ids=subject_ids,
        max_images_per_patient=3,
        seed=seed + 1,  # Different seed for image generation
    )
    selected_subjects, selected_images = apply_option2_sampling(
        subject_ids=subject_ids,
        images_by_subject=images_by_subject,
        base_seed=20261120,  # Protocol-specified seed for MIMIC study
    )
    print(f"  Selected {len(selected_subjects)} subjects (one frontal image each)")

    # 3. Filter scores and labels to selected subjects
    subject_to_idx = {sid: i for i, sid in enumerate(subject_ids)}

    filtered_scores = {}
    filtered_labels = {}
    for finding in scores_dict:
        indices = [subject_to_idx[sid] for sid in selected_subjects]
        filtered_scores[finding] = scores_dict[finding][indices]
        filtered_labels[finding] = [labels_dict[finding][i] for i in indices]

    # 4. Load frozen thresholds
    print("Loading frozen CheXpert thresholds...")
    frozen_thresholds = get_frozen_thresholds()
    for finding, t in frozen_thresholds.items():
        print(f"  {finding}: threshold = {t.threshold:.6f}")

    # 5. Run evaluation
    print("Running evaluation under all three label policies...")
    results = evaluate_all_findings(
        findings=["Pleural Effusion", "Cardiomegaly", "Edema"],
        scores_dict=filtered_scores,
        labels_dict=filtered_labels,
        frozen_thresholds=frozen_thresholds,
        policies=[
            LabelPolicy.STRICT,
            LabelPolicy.LENIENT,
            LabelPolicy.BLANK_AS_NEGATIVE,
        ],
        delta=0.10,
        alpha=0.10,
    )

    # 6. Serialize results
    serialized = serialize_all_results(results)

    # Add metadata
    output = {
        "disclaimer": SYNTHETIC_DISCLAIMER,
        "protocol_version": "v0.3 (DRAFT)",
        "seed": seed,
        "n_subjects_generated": n_patients,
        "n_subjects_selected": len(selected_subjects),
        "selection_seed": 20261120,
        "frozen_thresholds": {
            finding: {
                "threshold": t.threshold,
                "threshold_index": t.threshold_index,
                "n_returned_cal": t.n_returned_cal,
                "n_violations_cal": t.n_violations_cal,
                "yield_cal": t.yield_cal,
                "empirical_violation_rate_cal": t.empirical_violation_rate_cal,
                "cp_upper_bound_cal": t.cp_upper_bound_cal,
            }
            for finding, t in frozen_thresholds.items()
        },
        "results": serialized,
    }

    # 7. Write output
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"mimic_transfer_synthetic_seed{seed}_n{n_patients}.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"\nResults written to: {output_path}")
    print(f"{SYNTHETIC_DISCLAIMER}")

    return output


def print_summary(results: dict) -> None:
    """Print human-readable summary."""
    print("\n" + "=" * 60)
    print("SYNTHETIC EVALUATION SUMMARY")
    print("=" * 60)
    print(f"{SYNTHETIC_DISCLAIMER}")
    print()

    for finding, policy_results in results["results"].items():
        print(f"\n{finding}:")
        for policy, result in policy_results.items():
            decision = result["decision"]
            n_ret = result["n_returned"]
            n_viol = result["n_violations"]
            emp_rate = result["empirical_violation_rate"]
            yield_rate = result["yield_rate"]
            cp_ub = result["cp_upper_bound_90"]
            cp_ub_bonf = result["cp_upper_bound_90_bonferroni"]

            if emp_rate is None:
                emp_str = "UNDEFINED (n_returned=0)"
            else:
                emp_str = f"{emp_rate:.4f}"

            print(f"  {policy:20s}: n_ret={n_ret:4d}, n_viol={n_viol:4d}, "
                  f"emp_rate={emp_str}, yield={yield_rate:.4f}, "
                  f"CP_UB_90={cp_ub:.6f}, CP_UB_90_bonf={cp_ub_bonf:.6f}, "
                  f"decision={decision}")


def main() -> int:
    parser = build_parser()

    # Parse known args, capture unknown
    args, unknown = parser.parse_known_args()

    try:
        validate_args(args, unknown)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    output_dir = Path(args.output_dir)
    results = run_synthetic_evaluation(args.seed, args.n_patients, output_dir)
    print_summary(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())