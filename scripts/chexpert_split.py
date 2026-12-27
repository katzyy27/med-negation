#!/usr/bin/env python3
"""Patient-level split script for CheXpert-small.

Generates deterministic patient-level splits for train/calibration/test with zero overlap.
This is generic infrastructure - does not depend on frozen scientific choices.
"""

import argparse
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict
import sys

import numpy as np
import pandas as pd

# Add src to path for constants
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.constants import (
    chexpert_findings as FINDINGS,
    chexpert_split_seed,
    chexpert_dev_frac,
    chexpert_cal_frac,
    chexpert_valid_patients,
)


def extract_patient_id(path: str) -> str:
    """Extract patient ID from CheXpert image path."""
    import re
    match = re.search(r"patient(\d+)", path)
    if not match:
        raise ValueError(f"Could not extract patient ID from {path}")
    return match.group(1)


def extract_study_id(path: str) -> str:
    """Extract study ID from CheXpert image path."""
    import re
    match = re.search(r"study(\d+)", path)
    if not match:
        raise ValueError(f"Could not extract study ID from {path}")
    return match.group(1)


def load_split_manifest(split_path: Path) -> Dict:
    """Load and verify split manifest."""
    with open(split_path) as f:
        manifest = json.load(f)

    # Verify split hash
    all_ids = sorted(
        manifest["dev_patient_ids"]
        + manifest["calibration_patient_ids"]
        + manifest["rung1_test_patient_ids"]
        + manifest["rung2_test_patient_ids"]
    )
    hash_obj = hashlib.sha256()
    hash_obj.update(str(all_ids).encode())
    computed_hash = hash_obj.hexdigest()[:16]

    if computed_hash != manifest.get("split_hash"):
        print(f"WARNING: Split hash mismatch! Expected {manifest['split_hash']}, got {computed_hash}")
    else:
        print(f"Split hash verified: {computed_hash}")

    return manifest


def load_chexpert_labels(csv_path: Path) -> pd.DataFrame:
    """Load CheXpert labels CSV and add patient/study IDs."""
    df = pd.read_csv(csv_path)
    df["patient_id"] = df["Path"].apply(extract_patient_id)
    df["study_id"] = df["Path"].apply(extract_study_id)
    return df


def get_frontal_patients(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter to frontal images and return unique patients with their labels.

    DEPRECATED: This function pre-selects the first frontal image per patient,
    which violates Option 2 protocol (random selection from ALL frontal images).
    Use get_unique_frontal_patient_ids() for split construction and
    get_all_frontal_images() + select_option2_images() for Option 2 sampling.

    Kept for backward compatibility with existing code paths.
    """
    frontal = df[df["Frontal/Lateral"] == "Frontal"].copy()
    # For patients with multiple frontal images, take first by study ID sort
    frontal = frontal.sort_values("study_id")
    frontal = frontal.drop_duplicates(subset="patient_id", keep="first")
    return frontal


def get_unique_frontal_patient_ids(df: pd.DataFrame) -> list[str]:
    """
    Get unique patient IDs that have at least one frontal image.

    Used for split construction (patient-level splits) without committing
    to a specific image selection. Does NOT deduplicate images - just
    enumerates the patient population.

    Returns:
        Sorted list of patient IDs with at least one frontal image.
    """
    frontal = df[df["Frontal/Lateral"] == "Frontal"]
    patient_ids = sorted(frontal["patient_id"].unique().tolist())
    return patient_ids


def get_all_frontal_images(df: pd.DataFrame) -> pd.DataFrame:
    """
    Get ALL frontal images without deduplication.

    Preserves all frontal images for each patient. Used as the input pool
    for Option 2 selection (select_option2_images) which randomly samples
    one image per patient from this full pool.

    Returns:
        DataFrame with all frontal images, sorted by patient_id then study_id
        for deterministic ordering before random selection.
    """
    frontal = df[df["Frontal/Lateral"] == "Frontal"].copy()
    frontal = frontal.sort_values(["patient_id", "study_id"])
    return frontal


def patient_level_split(
    train_frontal: pd.DataFrame,
    dev_frac: float = 0.7,
    cal_frac: float = 0.15,
    seed: int = 20261106,
) -> tuple[list[str], list[str], list[str]]:
    """Split train patients into development/calibration/rung1_test with zero overlap.

    Fractions must sum to <= 1.0.
    """
    assert dev_frac + cal_frac <= 1.0, "dev_frac + cal_frac must be <= 1.0"

    rng = np.random.default_rng(seed)
    patient_ids = train_frontal["patient_id"].values
    patient_ids = np.array(patient_ids, dtype=object)
    rng.shuffle(patient_ids)

    n_total = len(patient_ids)
    n_dev = int(n_total * dev_frac)
    n_cal = int(n_total * cal_frac)
    n_test = n_total - n_dev - n_cal

    dev_ids = patient_ids[:n_dev]
    cal_ids = patient_ids[n_dev:n_dev + n_cal]
    test_ids = patient_ids[n_dev + n_cal:]

    # Verify no overlap
    assert len(set(dev_ids) & set(cal_ids)) == 0
    assert len(set(dev_ids) & set(test_ids)) == 0
    assert len(set(cal_ids) & set(test_ids)) == 0
    assert len(dev_ids) + len(cal_ids) + len(test_ids) == n_total

    return list(dev_ids), list(cal_ids), list(test_ids)


def compute_split_stats(
    df: pd.DataFrame,
    patient_ids: list[str],
    label_col: str = "patient_id",
) -> dict:
    """Compute per-finding positive/negative counts for a set of patients."""
    subset = df[df[label_col].isin(patient_ids)]
    stats = {}
    for f in FINDINGS:
        pos = int((subset[f] == 1.0).sum())
        neg = int((subset[f] == 0.0).sum())
        unc = int((subset[f] == -1.0).sum())
        blank = int(subset[f].isna().sum())
        stats[f] = {
            "positive": pos,
            "negative": neg,
            "uncertain": unc,
            "blank": blank,
            "total": pos + neg + unc + blank,
        }
    return stats


def save_split_file(
    output_path: Path,
    dev_ids: list[str],
    calibration_ids: list[str],
    rung1_test_ids: list[str],
    rung2_test_ids: list[str],
    seed: int,
    dev_stats: dict,
    calibration_stats: dict,
    rung1_test_stats: dict,
    rung2_test_stats: dict,
) -> None:
    """Save split file with metadata."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Create deterministic hash of split for verification
    all_ids = sorted(dev_ids + calibration_ids + rung1_test_ids + rung2_test_ids)
    hash_obj = hashlib.sha256()
    hash_obj.update(str(all_ids).encode())
    split_hash = hash_obj.hexdigest()[:16]

    data = {
        "created_at": datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
        "seed": seed,
        "split_hash": split_hash,
        "n_dev_patients": len(dev_ids),
        "n_calibration_patients": len(calibration_ids),
        "n_rung1_test_patients": len(rung1_test_ids),
        "n_rung2_test_patients": len(rung2_test_ids),
        "dev_patient_ids": sorted(dev_ids),
        "calibration_patient_ids": sorted(calibration_ids),
        "rung1_test_patient_ids": sorted(rung1_test_ids),
        "rung2_test_patient_ids": sorted(rung2_test_ids),
        "per_finding_stats": {
            "development": dev_stats,
            "calibration": calibration_stats,
            "rung1_test": rung1_test_stats,
            "rung2_test": rung2_test_stats,
        },
    }

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"Saved split to {output_path}")
    print(f"  Split hash: {split_hash}")
    print(f"  Development: {len(dev_ids)}, Calibration: {len(calibration_ids)}, Rung-1 Test: {len(rung1_test_ids)}, Rung-2 Test: {len(rung2_test_ids)}")


def verify_zero_overlap(
    dev_ids: list[str],
    calibration_ids: list[str],
    rung1_test_ids: list[str],
    rung2_test_ids: list[str],
) -> None:
    """Assert zero patient overlap between all splits."""
    dev_set = set(dev_ids)
    cal_set = set(calibration_ids)
    rung1_test_set = set(rung1_test_ids)
    rung2_test_set = set(rung2_test_ids)

    assert not (dev_set & cal_set), f"Development-calibration overlap: {dev_set & cal_set}"
    assert not (dev_set & rung1_test_set), f"Development-rung1_test overlap: {dev_set & rung1_test_set}"
    assert not (dev_set & rung2_test_set), f"Development-rung2_test overlap: {dev_set & rung2_test_set}"
    assert not (cal_set & rung1_test_set), f"Calibration-rung1_test overlap: {cal_set & rung1_test_set}"
    assert not (cal_set & rung2_test_set), f"Calibration-rung2_test overlap: {cal_set & rung2_test_set}"
    assert not (rung1_test_set & rung2_test_set), f"Rung1-rung2 test overlap: {rung1_test_set & rung2_test_set}"

    print("Zero-overlap verification: PASSED (all 4 partitions)")


def main():
    parser = argparse.ArgumentParser(description="Generate patient-level CheXpert splits")
    parser.add_argument("--train-csv", type=str, required=True, help="Path to train.csv")
    parser.add_argument("--valid-csv", type=str, required=True, help="Path to valid.csv")
    parser.add_argument("--output", type=str, required=True, help="Output split JSON path")
    parser.add_argument("--seed", type=int, default=20261106, help="Random seed for split")
    parser.add_argument("--dev-frac", type=float, default=0.7, help="Fraction of train patients for development")
    parser.add_argument("--cal-frac", type=float, default=0.15, help="Fraction of train patients for calibration")
    args = parser.parse_args()

    print("Loading CheXpert data...")
    train_df = load_chexpert_labels(Path(args.train_csv))
    valid_df = load_chexpert_labels(Path(args.valid_csv))

    print(f"Train: {len(train_df)} images, {train_df['patient_id'].nunique()} patients")
    print(f"Valid: {len(valid_df)} images, {valid_df['patient_id'].nunique()} patients")

    # Check train/valid patient overlap
    train_patients = set(train_df["patient_id"].unique())
    valid_patients = set(valid_df["patient_id"].unique())
    overlap = train_patients & valid_patients
    print(f"Train/valid patient overlap: {len(overlap)}")
    if overlap:
        raise ValueError("Train and valid have overlapping patients!")

    # Get unique frontal patient IDs for split construction (no image selection yet)
    train_frontal_patients = get_unique_frontal_patient_ids(train_df)
    valid_frontal_patients = get_unique_frontal_patient_ids(valid_df)

    print(f"Train frontal patients: {len(train_frontal_patients)}")
    print(f"Valid frontal patients: {len(valid_frontal_patients)}")

    # For patient_level_split, we need a DataFrame with one row per patient
    # Create a minimal DataFrame with patient_id column
    train_frontal_for_split = pd.DataFrame({"patient_id": train_frontal_patients})

    # Split train patients into development/calibration/rung1_test
    dev_ids, cal_ids, rung1_test_ids = patient_level_split(
        train_frontal_for_split,
        dev_frac=args.dev_frac,
        cal_frac=args.cal_frac,
        seed=args.seed,
    )

    rung2_test_ids = valid_frontal_patients

    # Verify zero overlap across all four partitions
    verify_zero_overlap(dev_ids, cal_ids, rung1_test_ids, rung2_test_ids)

    # Compute per-finding stats (use full label dataframes, not deduplicated ones)
    dev_stats = compute_split_stats(train_df, dev_ids)
    cal_stats = compute_split_stats(train_df, cal_ids)
    rung1_test_stats = compute_split_stats(train_df, rung1_test_ids)
    rung2_test_stats = compute_split_stats(valid_df, rung2_test_ids)

    # Print stats summary
    print("\n=== PER-FINDING STATS ===")
    for f in FINDINGS:
        print(f"{f}:")
        print(f"  Development:  pos={dev_stats[f]['positive']:5d}, neg={dev_stats[f]['negative']:5d}, unc={dev_stats[f]['uncertain']:5d}, blank={dev_stats[f]['blank']:5d}")
        print(f"  Calibration:  pos={cal_stats[f]['positive']:5d}, neg={cal_stats[f]['negative']:5d}, unc={cal_stats[f]['uncertain']:5d}, blank={cal_stats[f]['blank']:5d}")
        print(f"  Rung-1 Test:  pos={rung1_test_stats[f]['positive']:5d}, neg={rung1_test_stats[f]['negative']:5d}, unc={rung1_test_stats[f]['uncertain']:5d}, blank={rung1_test_stats[f]['blank']:5d}")
        print(f"  Rung-2 Test:  pos={rung2_test_stats[f]['positive']:5d}, neg={rung2_test_stats[f]['negative']:5d}, unc={rung2_test_stats[f]['uncertain']:5d}, blank={rung2_test_stats[f]['blank']:5d}")

    # Save
    save_split_file(
        Path(args.output),
        dev_ids,
        cal_ids,
        rung1_test_ids,
        rung2_test_ids,
        args.seed,
        dev_stats,
        cal_stats,
        rung1_test_stats,
        rung2_test_stats,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()