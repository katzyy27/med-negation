#!/usr/bin/env python3
"""Priority 5A Sensitivity: Calibration on CheXpert-small CALIBRATION partition using frozen Priority 4B artifacts.

Runs BOTH preregistered label-policy sensitivity analyses:
1. LENIENT: uncertain (-1) -> negative (0), blank (NaN) -> excluded from denominator
2. BLANK-AS-NEGATIVE: uncertain (-1) -> positive (1), blank (NaN) -> negative (0)

Does NOT access rung-1 test, rung-2 valid, MIMIC-CXR, or VinDr-CXR.
"""

import argparse
import json
import hashlib
import pickle
import sys
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.constants import (
    chexpert_train_csv,
    chexpert_findings,
    chexpert_alpha_primary,
    chexpert_delta,
    chexpert_min_yield,
    biomedclip_quantile_levels,
    biomedclip_min_n_returned,
)

from scripts.chexpert_split import (
    load_chexpert_labels,
    get_all_frontal_images,
    load_split_manifest,
)

from scripts.run_dev_feasibility import (
    select_option2_images,
)

from src.calibrate import (
    certify_threshold,
    compute_yield_and_violations,
    clopper_pearson_upper_bound,
)

from scripts.cache_biomedclip import (
    load_biomedclip_cache,
    validate_biomedclip_cache,
)


# Frozen seeds (must match earlier stages)
SELECTION_SEED = 20261106  # For Option 2 selection


def compute_sha256(filepath: Path) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()


def load_frozen_artifacts(artifacts_dir: Path, manifest_path: Path) -> Dict:
    """
    Load and verify frozen Priority 4B artifacts.
    Returns dict with keys: heads, scalers, grids, manifest
    """
    print("=" * 60)
    print("LOADING FROZEN PRIORITY 4B ARTIFACTS")
    print("=" * 60)

    # Load manifest
    with open(manifest_path) as f:
        manifest = json.load(f)

    # Verify manifest hash
    manifest_hash = compute_sha256(manifest_path)
    expected_manifest_hash = "97b980bad69053ff8307e6e1f46dd0522225b825e0036e4140b0884f00d17836"
    if manifest_hash != expected_manifest_hash:
        raise RuntimeError(f"Manifest hash mismatch! Expected {expected_manifest_hash}, got {manifest_hash}")
    print(f"Manifest hash verified: {manifest_hash}")

    # Verify revision pins
    expected_biomedclip_rev = "9f341de24bfb00180f1b847274256e9b65a3a32e"
    expected_biomedbert_rev = "d673b8835373c6fa116d6d8006b33d48734e305d"
    if manifest.get("biomedclip_revision") != expected_biomedclip_rev:
        raise RuntimeError(f"BiomedCLIP revision mismatch: {manifest.get('biomedclip_revision')}")
    if manifest.get("biomedbert_tokenizer_revision") != expected_biomedbert_rev:
        raise RuntimeError(f"BiomedBERT tokenizer revision mismatch: {manifest.get('biomedbert_tokenizer_revision')}")
    print(f"BiomedCLIP revision: {manifest['biomedclip_revision']} (verified)")
    print(f"BiomedBERT tokenizer revision: {manifest['biomedbert_tokenizer_revision']} (verified)")

    # Eligible findings
    eligible_findings = ["Pleural Effusion", "Cardiomegaly", "Edema"]

    artifacts = {
        "heads": {},
        "scalers": {},
        "grids": {},
        "manifest": manifest,
    }

    for finding in eligible_findings:
        f_key = finding.lower().replace(" ", "_")

        # Load head
        head_path = artifacts_dir / f"head_{f_key}.pkl"
        head_hash = compute_sha256(head_path)
        expected_head_hash = manifest["findings"][finding]["head_sha256"]
        if head_hash != expected_head_hash:
            raise RuntimeError(f"Head hash mismatch for {finding}: expected {expected_head_hash}, got {head_hash}")
        with open(head_path, 'rb') as f:
            head = pickle.load(f)
        artifacts["heads"][finding] = head

        # Load scaler
        scaler_path = artifacts_dir / f"scaler_{f_key}.pkl"
        scaler_hash = compute_sha256(scaler_path)
        expected_scaler_hash = manifest["findings"][finding]["scaler_sha256"]
        if scaler_hash != expected_scaler_hash:
            raise RuntimeError(f"Scaler hash mismatch for {finding}: expected {expected_scaler_hash}, got {scaler_hash}")
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        artifacts["scalers"][finding] = scaler

        # Load grid
        grid_path = artifacts_dir / f"grid_{f_key}.json"
        grid_hash = compute_sha256(grid_path)
        expected_grid_hash = manifest["findings"][finding]["grid_sha256"]
        if grid_hash != expected_grid_hash:
            raise RuntimeError(f"Grid hash mismatch for {finding}: expected {expected_grid_hash}, got {grid_hash}")
        with open(grid_path) as f:
            grid_data = json.load(f)
        artifacts["grids"][finding] = grid_data["thresholds"]

        print(f"  {finding}: head✓ scaler✓ grid✓ ({len(artifacts['grids'][finding])} thresholds)")

    print(f"\nAll {len(eligible_findings)} eligible findings verified.")
    return artifacts


def apply_lenient_policy_on_selected(
    df: pd.DataFrame,
    selected_studies: Dict[str, str],
    findings: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply LENIENT label policy on selected images.
    Returns (binary_labels, denominator_mask) both shape (n_patients, n_findings).
    - Lenient: label ∈ {1} -> positive (1); label ∈ {0, -1} -> negative (0); NaN -> excluded
    """
    n = len(df)
    binary = np.zeros((n, len(findings)), dtype=np.int32)
    denominator = np.zeros((n, len(findings)), dtype=np.int32)

    # Create fast lookup: (patient_id, study_id) -> row index
    df_indexed = df.set_index(["patient_id", "study_id"])

    for i, pid in enumerate(df["patient_id"]):
        study_id = selected_studies.get(pid)
        if study_id is None:
            continue
        try:
            label_row = df_indexed.loc[(pid, study_id)]
        except KeyError:
            continue

        # Handle case where loc returns a DataFrame (multiple matches) vs Series (single match)
        if isinstance(label_row, pd.DataFrame):
            if len(label_row) == 0:
                continue
            label_row = label_row.iloc[0]

        for j, f in enumerate(findings):
            val = label_row[f]
            if pd.isna(val):
                continue  # excluded (denominator=0)
            denominator[i, j] = 1
            if val == 1.0:
                binary[i, j] = 1
            elif val in [0.0, -1.0]:
                binary[i, j] = 0

    return binary, denominator


def apply_blank_as_negative_policy_on_selected(
    df: pd.DataFrame,
    selected_studies: Dict[str, str],
    findings: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply BLANK-AS-NEGATIVE label policy on selected images.
    Returns (binary_labels, denominator_mask) both shape (n_patients, n_findings).
    - Blank-as-negative: label ∈ {1, -1} -> positive (1); label = 0 -> negative (0); NaN -> negative (0)
    - All frontal images from calibration/test patients are eligible (no blank exclusion)
    """
    n = len(df)
    binary = np.zeros((n, len(findings)), dtype=np.int32)
    denominator = np.ones((n, len(findings)), dtype=np.int32)  # ALL images included

    # Create fast lookup: (patient_id, study_id) -> row index
    df_indexed = df.set_index(["patient_id", "study_id"])

    for i, pid in enumerate(df["patient_id"]):
        study_id = selected_studies.get(pid)
        if study_id is None:
            continue
        try:
            label_row = df_indexed.loc[(pid, study_id)]
        except KeyError:
            continue

        # Handle case where loc returns a DataFrame (multiple matches) vs Series (single match)
        if isinstance(label_row, pd.DataFrame):
            if len(label_row) == 0:
                continue
            label_row = label_row.iloc[0]

        for j, f in enumerate(findings):
            val = label_row[f]
            if pd.isna(val):
                # Blank -> negative (0), denominator = 1
                binary[i, j] = 0
                denominator[i, j] = 1
            elif val in [1.0, -1.0]:
                binary[i, j] = 1
            elif val == 0.0:
                binary[i, j] = 0

    return binary, denominator


def prepare_sensitivity_calibration_data(
    split_path: Path,
    train_csv_path: Path,
    cache_path: Path,
    calibration_patient_ids: List[str],
    eligible_findings: List[str],
    policy: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """
    Prepare calibration data with specified label policy.

    Returns:
        X_cal: embeddings for calibration patients (n_cal, 512)
        y_cal: binary labels (n_cal, n_findings) with NaN for excluded (if applicable)
        cal_patient_ids: array of patient IDs
        metadata: dict with selected_studies, etc.
    """
    print(f"\n=== PREPARING CALIBRATION DATA ({policy.upper()} POLICY) ===")

    # Load train labels and filter to calibration partition
    train_df = load_chexpert_labels(train_csv_path)
    train_frontal_all = get_all_frontal_images(train_df)
    cal_df = train_frontal_all[train_frontal_all["patient_id"].isin(calibration_patient_ids)].copy()
    print(f"Calibration frontal images: {len(cal_df)}")
    print(f"Calibration frontal patients: {cal_df['patient_id'].nunique()}")

    # Option 2 selection (finding-independent, same seed as development)
    selected_paths, selected_studies = select_option2_images(cal_df, calibration_patient_ids, SELECTION_SEED)
    print(f"Selected images: {len(selected_paths)}")

    # Load BiomedCLIP embeddings cache
    expected_paths = [selected_paths[pid] for pid in sorted(calibration_patient_ids) if pid in selected_paths]

    embeddings, image_ids, image_paths, cache_metadata = load_biomedclip_cache(cache_path)
    is_valid, msg = validate_biomedclip_cache(
        cache_path,
        expected_n_images=len(expected_paths),
        expected_embed_dim=512,
        expected_image_paths=expected_paths,
    )
    if not is_valid:
        raise RuntimeError(f"Calibration cache validation failed: {msg}")
    print(f"Calibration cache validation: PASSED")
    print(f"Embeddings shape: {embeddings.shape}")

    # Verify embeddings match selected patients
    assert image_ids == sorted(calibration_patient_ids), "Calibration image IDs mismatch"

    # Create patient_id to embedding index mapping
    pid_to_idx = {pid: i for i, pid in enumerate(image_ids)}
    cal_df["embed_idx"] = cal_df["patient_id"].map(pid_to_idx)
    cal_df = cal_df.dropna(subset=["embed_idx"])
    cal_df["embed_idx"] = cal_df["embed_idx"].astype(int)

    # Apply label policy on selected studies
    if policy == "lenient":
        binary_labels, denominator = apply_lenient_policy_on_selected(
            cal_df, selected_studies, eligible_findings
        )
    elif policy == "blank_as_negative":
        binary_labels, denominator = apply_blank_as_negative_policy_on_selected(
            cal_df, selected_studies, eligible_findings
        )
    else:
        raise ValueError(f"Unknown policy: {policy}")

    # Prepare X and y
    n_cal = len(cal_df)
    X_cal = embeddings[cal_df["embed_idx"].values]

    y_cal = np.full((n_cal, len(eligible_findings)), np.nan, dtype=float)
    for j, finding in enumerate(eligible_findings):
        denom_mask = denominator[:, j].astype(bool)
        y_cal[denom_mask, j] = binary_labels[denom_mask, j]

    cal_patient_ids = cal_df["patient_id"].values

    print(f"Calibration data prepared: {X_cal.shape[0]} patients, {X_cal.shape[1]} dims")

    # Report eligibility counts
    for j, finding in enumerate(eligible_findings):
        denom_mask = denominator[:, j].astype(bool)
        n_eligible = int(denom_mask.sum())
        n_pos = int(binary_labels[denom_mask, j].sum())
        n_neg = n_eligible - n_pos
        print(f"  {finding}: eligible={n_eligible}, pos={n_pos}, neg={n_neg}")

    metadata = {
        "selected_studies": selected_studies,
        "n_cal_patients": n_cal,
        "policy": policy,
    }

    return X_cal, y_cal, cal_patient_ids, metadata


def run_calibration_for_finding(
    finding: str,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    finding_idx: int,
    head,
    scaler,
    threshold_grid: List[float],
    alpha: float,
    delta: float,
) -> Dict:
    """
    Run frozen fixed-sequence calibration for one finding.

    Returns calibration result dict.
    """
    print(f"\n--- Calibrating {finding} ---")

    # Get eligible calibration labels
    y = y_cal[:, finding_idx]
    valid = ~np.isnan(y)
    eligible_labels = y[valid].astype(int)
    X_eligible = X_cal[valid]

    n_eligible = len(eligible_labels)
    n_pos = int(eligible_labels.sum())
    n_neg = n_eligible - n_pos
    print(f"  Eligible: {n_eligible} (pos={n_pos}, neg={n_neg})")
    print(f"  Threshold grid: {len(threshold_grid)} thresholds")
    print(f"  Alpha: {alpha}, Delta: {delta}")

    if n_eligible == 0:
        print(f"  No eligible calibration patients")
        return {
            "finding": finding,
            "n_eligible": 0,
            "n_pos": 0,
            "n_neg": 0,
            "selected_threshold": None,
            "selected_threshold_idx": None,
            "certified_thresholds": [],
            "failed_thresholds": [],
            "n_returned_at_selected": 0,
            "n_violations_at_selected": 0,
            "yield_at_selected": 0.0,
            "abstained": True,
            "diagnostics": [],
        }

    # Score with frozen head
    X_scaled = scaler.transform(X_eligible)
    scores = head.predict_proba(X_scaled)[:, 1]  # P(positive)

    print(f"  Score range: [{scores.min():.4f}, {scores.max():.4f}], mean={scores.mean():.4f}")

    # Run fixed-sequence calibration
    certified = []
    failed = []
    diagnostics = []
    selected_threshold = None
    selected_idx = None

    for idx, t in enumerate(threshold_grid):
        n_ret, n_viol, n_total = compute_yield_and_violations(scores, eligible_labels, t)

        # Skip thresholds that return no images
        if n_ret == 0:
            # In fixed-sequence, if a threshold returns 0, we cannot certify it
            # and we STOP (per procedure: stop at first non-certification)
            diag = {
                "threshold": float(t),
                "index": idx,
                "n_returned": 0,
                "n_violations": 0,
                "n_total": n_total,
                "yield": 0.0,
                "empirical_violation_rate": None,
                "upper_bound": 1.0,
                "certified": False,
                "reason": "n_returned=0",
            }
            diagnostics.append(diag)
            failed.append(float(t))
            break

        # Test certification
        certified_flag = certify_threshold(n_viol, n_ret, alpha, delta)
        upper_bound = clopper_pearson_upper_bound(n_viol, n_ret, 1.0 - delta)

        diag = {
            "threshold": float(t),
            "index": idx,
            "n_returned": n_ret,
            "n_violations": n_viol,
            "n_total": n_total,
            "yield": n_ret / n_total,
            "empirical_violation_rate": float(n_viol / n_ret),
            "upper_bound": float(upper_bound),
            "certified": certified_flag,
        }
        diagnostics.append(diag)

        if certified_flag:
            certified.append(float(t))
            selected_threshold = float(t)
            selected_idx = idx
            print(f"    t={t:.4f}: n_ret={n_ret}, n_viol={n_viol}, viol={n_viol/n_ret:.4f}, UB={upper_bound:.4f} -> CERTIFIED")
        else:
            failed.append(float(t))
            print(f"    t={t:.4f}: n_ret={n_ret}, n_viol={n_viol}, viol={n_viol/n_ret:.4f}, UB={upper_bound:.4f} -> FAILED (stop)")
            break

    # Determine if abstained
    abstained = len(certified) == 0

    # Compute yield and violations at selected threshold
    if selected_threshold is not None:
        n_ret, n_viol, n_total = compute_yield_and_violations(scores, eligible_labels, selected_threshold)
        yield_at_selected = n_ret / n_total
    else:
        n_ret = n_viol = n_total = 0
        yield_at_selected = 0.0

    print(f"  Result: {'ABSTAINED' if abstained else f'CERTIFIED at t={selected_threshold:.4f}'}")
    print(f"  Certified thresholds: {len(certified)}, Failed: {len(failed)}")
    print(f"  At selected: n_returned={n_ret}, n_violations={n_viol}, yield={yield_at_selected:.4f}")

    return {
        "finding": finding,
        "n_eligible": n_eligible,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "selected_threshold": selected_threshold,
        "selected_threshold_idx": selected_idx,
        "certified_thresholds": certified,
        "failed_thresholds": failed,
        "n_returned_at_selected": int(n_ret),
        "n_violations_at_selected": int(n_viol),
        "yield_at_selected": float(yield_at_selected),
        "abstained": abstained,
        "diagnostics": diagnostics,
    }


def run_sensitivity_calibration(
    split_path: Path,
    train_csv_path: Path,
    cache_path: Path,
    artifacts_dir: Path,
    manifest_path: Path,
    output_path: Path,
    policy: str,
    alpha: float,
    delta: float,
) -> Dict:
    """
    Run calibration for one sensitivity policy.
    """
    print("=" * 60)
    print(f"PRIORITY 5A SENSITIVITY: CALIBRATION WITH {policy.upper()} POLICY")
    print("=" * 60)

    # 1. Load and verify frozen artifacts
    artifacts = load_frozen_artifacts(artifacts_dir, manifest_path)
    manifest = artifacts["manifest"]
    eligible_findings = ["Pleural Effusion", "Cardiomegaly", "Edema"]

    # 2. Load split manifest
    split_manifest = load_split_manifest(split_path)
    calibration_patient_ids = split_manifest["calibration_patient_ids"]
    print(f"\nCalibration partition: {len(calibration_patient_ids)} patients")

    # 3. Prepare calibration data
    X_cal, y_cal, cal_patient_ids, cal_metadata = prepare_sensitivity_calibration_data(
        split_path,
        train_csv_path,
        cache_path,
        calibration_patient_ids,
        eligible_findings,
        policy,
    )

    # 4. Run calibration for each eligible finding
    calibration_results = {}

    for finding in eligible_findings:
        j = eligible_findings.index(finding)
        result = run_calibration_for_finding(
            finding=finding,
            X_cal=X_cal,
            y_cal=y_cal,
            finding_idx=j,
            head=artifacts["heads"][finding],
            scaler=artifacts["scalers"][finding],
            threshold_grid=artifacts["grids"][finding],
            alpha=alpha,
            delta=delta,
        )
        calibration_results[finding] = result

    # 5. Save calibration results
    output_data = {
        "timestamp": datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
        "split_hash": split_manifest["split_hash"],
        "calibration_patients": len(calibration_patient_ids),
        "alpha": alpha,
        "delta": delta,
        "label_policy": policy,
        "artifact_manifest_sha256": "97b980bad69053ff8307e6e1f46dd0522225b825e0036e4140b0884f00d17836",
        "biomedclip_revision": manifest["biomedclip_revision"],
        "biomedbert_tokenizer_revision": manifest["biomedbert_tokenizer_revision"],
        "strict_calibration_sha256": "74337d0fb90650cdd8e47c56545c0e17f484486294cf062a5f28afd549f30bed",
        "findings": calibration_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2, default=str)

    print(f"\n{'='*60}")
    print(f"CALIBRATION SUMMARY ({policy.upper()})")
    print(f"{'='*60}")
    for finding, result in calibration_results.items():
        if result["abstained"]:
            print(f"  {finding}: ABSTAINED (no threshold certified)")
        else:
            print(f"  {finding}: CERTIFIED at t={result['selected_threshold']:.4f} "
                  f"(n_ret={result['n_returned_at_selected']}, "
                  f"n_viol={result['n_violations_at_selected']}, "
                  f"yield={result['yield_at_selected']:.4f})")

    print(f"\nResults saved to {output_path}")
    print(f"Priority 5A sensitivity calibration ({policy}) complete.")

    return output_data


def main():
    parser = argparse.ArgumentParser(description="Priority 5A Sensitivity: Calibration with frozen Priority 4B artifacts")
    parser.add_argument("--split-file", type=str, required=True, help="Path to split JSON file")
    parser.add_argument("--train-csv", type=str, required=True, help="Path to train.csv")
    parser.add_argument("--cache-file", type=str, required=True, help="Path to biomedclip_calibration.npz cache")
    parser.add_argument("--artifacts-dir", type=str, required=True, help="Path to priority4b_artifacts directory")
    parser.add_argument("--manifest-path", type=str, required=True, help="Path to artifact_manifest.json")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for calibration results")
    parser.add_argument("--alpha", type=float, default=chexpert_alpha_primary, help="Primary alpha")
    parser.add_argument("--delta", type=float, default=chexpert_delta, help="Delta")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    policies = ["lenient", "blank_as_negative"]

    all_results = {}

    for policy in policies:
        output_path = output_dir / f"priority5a_calibration_{policy}.json"
        result = run_sensitivity_calibration(
            split_path=Path(args.split_file),
            train_csv_path=Path(args.train_csv),
            cache_path=Path(args.cache_file),
            artifacts_dir=Path(args.artifacts_dir),
            manifest_path=Path(args.manifest_path),
            output_path=output_path,
            policy=policy,
            alpha=args.alpha,
            delta=args.delta,
        )
        all_results[policy] = result

    # Print consolidated summary
    print("\n" + "=" * 60)
    print("CONSOLIDATED SENSITIVITY CALIBRATION SUMMARY")
    print("=" * 60)

    for policy in policies:
        print(f"\n--- {policy.upper()} ---")
        result = all_results[policy]
        for finding in ["Pleural Effusion", "Cardiomegaly", "Edema"]:
            fr = result["findings"][finding]
            if fr["abstained"]:
                print(f"  {finding}: ABSTAINED")
            else:
                print(f"  {finding}: CERTIFIED at t={fr['selected_threshold']:.4f}")

    print("\nBoth sensitivity calibrations complete.")


if __name__ == "__main__":
    main()