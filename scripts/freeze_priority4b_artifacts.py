#!/usr/bin/env python3
"""Priority 4B: Artifact Freeze - Save trained heads, scalers, and threshold grids.

Loads development partition, re-runs the exact same deterministic training,
and saves frozen artifacts with SHA-256 checksums.

Does NOT access calibration, rung-1 test, rung-2 valid, or any credentialed data.
"""

import hashlib
import json
import pickle
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, List, Tuple
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.constants import (
    chexpert_train_csv,
    chexpert_findings,
    chexpert_alpha_primary,
    chexpert_delta,
    chexpert_min_yield,
    chexpert_split_seed,
    biomedclip_embed_dim,
    biomedclip_quantile_levels,
    biomedclip_min_n_returned,
    chexpert_cache_dir,
)

from scripts.chexpert_split import (
    load_chexpert_labels,
    get_all_frontal_images,
    load_split_manifest,
)

from scripts.run_dev_feasibility import (
    select_option2_images,
    apply_strict_policy_on_selected,
    build_quantile_grid,
    load_split_manifest,
    load_biomedclip_cache,
    validate_biomedclip_cache,
)

from src.feasibility import oracle_yield_check


# Frozen seeds (must match run_priority4b_trained_head.py)
DEV_SPLIT_SEED = 20261108
SELECTION_SEED = 20261106
CV_SEED = 20261108


def split_dev_80_20(dev_patient_ids: List[str], seed: int = DEV_SPLIT_SEED) -> Tuple[List[str], List[str]]:
    rng = np.random.default_rng(seed)
    patient_array = np.array(sorted(dev_patient_ids))
    rng.shuffle(patient_array)
    n_train = int(0.8 * len(patient_array))
    train_ids = sorted(patient_array[:n_train].tolist())
    reserved_ids = sorted(patient_array[n_train:].tolist())
    return train_ids, reserved_ids


def fit_final_head(
    X_train: np.ndarray,
    y_train: np.ndarray,
    train_patient_ids: np.ndarray,
    finding_idx: int,
    C: float,
    seed: int = CV_SEED,
) -> Tuple[LogisticRegression, StandardScaler]:
    """Fit final head and scaler on full training portion for one finding."""
    y = y_train[:, finding_idx]
    valid = ~np.isnan(y)

    X_f = X_train[valid]
    y_f = y[valid].astype(int)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_f)

    head = LogisticRegression(
        C=C, max_iter=2000, tol=1e-4,
        solver='liblinear', random_state=seed,
        class_weight=None
    )
    head.fit(X_scaled, y_f)

    return head, scaler


def compute_sha256(filepath: Path) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Priority 4B: Freeze trained presence head artifacts")
    parser.add_argument("--split-file", type=str, required=True, help="Path to split JSON file")
    parser.add_argument("--train-csv", type=str, required=True, help="Path to train.csv")
    parser.add_argument("--cache-file", type=str, required=True, help="Path to biomedclip_dev.npz cache")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for artifacts")
    parser.add_argument("--results-file", type=str, required=True, help="Path to priority4b_results.json")
    args = parser.parse_args()

    print("=" * 60)
    print("PRIORITY 4B: ARTIFACT FREEZE")
    print("=" * 60)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load previous results to get selected C values
    with open(args.results_file) as f:
        prev_results = json.load(f)

    # 1. Load split manifest
    split_path = Path(args.split_file)
    manifest = load_split_manifest(split_path)
    dev_ids = manifest["dev_patient_ids"]
    print(f"Development patients: {len(dev_ids)}")

    # 2. Load train labels and filter to development partition
    train_df = load_chexpert_labels(Path(args.train_csv))
    train_frontal_all = get_all_frontal_images(train_df)
    dev_df = train_frontal_all[train_frontal_all["patient_id"].isin(dev_ids)].copy()
    print(f"Development frontal images: {len(dev_df)}")
    print(f"Development frontal patients: {dev_df['patient_id'].nunique()}")

    # 3. Option 2 selection
    selected_paths, selected_studies = select_option2_images(dev_df, dev_ids)

    # 4. Load BiomedCLIP embeddings cache
    cache_path = Path(args.cache_file)
    expected_paths = [selected_paths[pid] for pid in sorted(dev_ids) if pid in selected_paths]

    embeddings, image_ids, image_paths, metadata = load_biomedclip_cache(cache_path)
    is_valid, msg = validate_biomedclip_cache(
        cache_path,
        expected_n_images=len(expected_paths),
        expected_embed_dim=biomedclip_embed_dim,
        expected_image_paths=expected_paths,
    )
    if not is_valid:
        raise RuntimeError(f"Cache validation failed: {msg}")
    print(f"Cache validation: PASSED")
    print(f"Embeddings shape: {embeddings.shape}")

    assert image_ids == sorted(dev_ids), "Image IDs mismatch"

    pid_to_idx = {pid: i for i, pid in enumerate(image_ids)}
    dev_df["embed_idx"] = dev_df["patient_id"].map(pid_to_idx)
    dev_df = dev_df.dropna(subset=["embed_idx"])
    dev_df["embed_idx"] = dev_df["embed_idx"].astype(int)

    # 5. 80/20 split
    train_ids, reserved_ids = split_dev_80_20(dev_ids, DEV_SPLIT_SEED)
    train_mask = dev_df["patient_id"].isin(train_ids).values
    reserved_mask = dev_df["patient_id"].isin(reserved_ids).values

    # 6. Apply strict policy
    binary_labels, denominator = apply_strict_policy_on_selected(
        dev_df, selected_studies, chexpert_findings
    )

    # 7. Prepare X and y
    n_dev = len(dev_df)
    X = embeddings[dev_df["embed_idx"].values]
    y = np.full((n_dev, len(chexpert_findings)), np.nan, dtype=float)
    for j in range(len(chexpert_findings)):
        denom_mask = denominator[:, j].astype(bool)
        y[denom_mask, j] = binary_labels[denom_mask, j]

    X_train = X[train_mask]
    X_holdout = X[reserved_mask]
    y_train = y[train_mask]
    y_holdout = y[reserved_mask]
    train_patients = dev_df[train_mask]["patient_id"].values
    holdout_patients = dev_df[reserved_mask]["patient_id"].values

    # 8. For each eligible finding, fit final head, build grid, save artifacts
    artifact_manifest = {
        "timestamp": datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
        "split_hash": manifest["split_hash"],
        "dev_split_seed": DEV_SPLIT_SEED,
        "selection_seed": SELECTION_SEED,
        "cv_seed": CV_SEED,
        "biomedclip_revision": "9f341de24bfb00180f1b847274256e9b65a3a32e",
        "biomedbert_tokenizer_revision": "d673b8835373c6fa116d6d8006b33d48734e305d",
        "alpha": chexpert_alpha_primary,
        "delta": chexpert_delta,
        "min_yield": chexpert_min_yield,
        "min_n_returned": biomedclip_min_n_returned,
        "quantile_levels": biomedclip_quantile_levels.tolist(),
        "findings": {}
    }

    eligible_findings = [
        "Pleural Effusion",
        "Cardiomegaly",
        "Edema"
    ]

    for finding in eligible_findings:
        print(f"\n=== Freezing artifacts for: {finding} ===")
        j = chexpert_findings.index(finding)

        # Get selected C from previous results
        selected_C = prev_results["findings"][finding]["training"]["selected_C"]
        print(f"  Selected C: {selected_C}")

        # Fit final head on full 80% training portion
        head, scaler = fit_final_head(X_train, y_train, train_patients, j, selected_C, CV_SEED)

        # Save head and scaler
        head_path = output_dir / f"head_{finding.lower().replace(' ', '_')}.pkl"
        scaler_path = output_dir / f"scaler_{finding.lower().replace(' ', '_')}.pkl"

        with open(head_path, 'wb') as f:
            pickle.dump(head, f)
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)

        head_hash = compute_sha256(head_path)
        scaler_hash = compute_sha256(scaler_path)
        print(f"  Head hash: {head_hash[:16]}...")
        print(f"  Scaler hash: {scaler_hash[:16]}...")

        # Score holdout to build operational grid
        y_h = y_holdout[:, j]
        valid = ~np.isnan(y_h)
        X_h = X_holdout[valid]
        X_h_scaled = scaler.transform(X_h)
        scores_all = head.predict_proba(X_h_scaled)[:, 1]

        # Build 29-quantile grid from ALL holdout scores (including blanks in scoring)
        # Note: scores_all only has eligible patients. For proper grid we should score ALL holdout patients.
        # Let's score ALL holdout patients for the grid.
        X_holdout_all = X_holdout  # All holdout patients
        X_holdout_all_scaled = scaler.transform(X_holdout_all)
        scores_all_holdout = head.predict_proba(X_holdout_all_scaled)[:, 1]

        threshold_grid = build_quantile_grid(scores_all_holdout, biomedclip_quantile_levels, biomedclip_min_n_returned)

        # Save threshold grid
        grid_path = output_dir / f"grid_{finding.lower().replace(' ', '_')}.json"
        grid_data = {
            "finding": finding,
            "thresholds": threshold_grid.tolist(),
            "quantile_levels": biomedclip_quantile_levels.tolist(),
            "min_n_returned": biomedclip_min_n_returned,
            "n_holdout_scored": len(scores_all_holdout),
            "score_range": [float(scores_all_holdout.min()), float(scores_all_holdout.max())],
            "score_mean": float(scores_all_holdout.mean()),
        }
        with open(grid_path, 'w') as f:
            json.dump(grid_data, f, indent=2)
        grid_hash = compute_sha256(grid_path)
        print(f"  Grid hash: {grid_hash[:16]}...")
        print(f"  Grid thresholds: {len(threshold_grid)}")

        # Verify grid constructed from ALL holdout images (including blanks)
        n_holdout_total = len(holdout_patients)
        n_holdout_eligible = len(scores_all)
        n_blank = n_holdout_total - n_holdout_eligible
        print(f"  Holdout total: {n_holdout_total}, eligible: {n_holdout_eligible}, blank: {n_blank}")

        # Evaluate feasibility on eligible holdout (for record)
        eligible_labels = y_h[valid].astype(int)
        best_yield = 0.0
        best_threshold = None
        best_viol = 1.0

        for t in threshold_grid:
            returned = scores_all <= t
            n_ret = returned.sum()
            if n_ret == 0:
                continue
            viol = eligible_labels[returned].mean()
            yield_rate = n_ret / len(scores_all)
            if viol <= chexpert_alpha_primary and yield_rate > best_yield:
                best_yield = yield_rate
                best_threshold = float(t)
                best_viol = float(viol)

        # Oracle check
        oracle = oracle_yield_check(finding, eligible_labels, chexpert_alpha_primary, chexpert_delta, chexpert_min_yield)

        artifact_manifest["findings"][finding] = {
            "selected_C": float(selected_C),
            "head_path": head_path.name,
            "head_sha256": head_hash,
            "scaler_path": scaler_path.name,
            "scaler_sha256": scaler_hash,
            "grid_path": grid_path.name,
            "grid_sha256": grid_hash,
            "n_grid_thresholds": int(len(threshold_grid)),
            "holdout_evaluation": {
                "n_eligible": int(len(eligible_labels)),
                "n_pos": int(eligible_labels.sum()),
                "n_neg": int(len(eligible_labels) - eligible_labels.sum()),
                "best_yield": float(best_yield),
                "best_violation_rate": float(best_viol),
                "best_threshold": float(best_threshold) if best_threshold is not None else None,
                "meets_min_yield": bool(best_yield >= chexpert_min_yield),
            },
            "oracle": {
                "negative_prevalence": float(oracle.negative_prevalence),
                "oracle_upper_bound_yield": float(oracle.oracle_upper_bound_yield),
                "meets_min_yield": bool(oracle.meets_min_yield),
            },
            "training_verification": {
                "n_train_patients": int((~np.isnan(y_train[:, j])).sum()),
                "n_train_pos": int(y_train[~np.isnan(y_train[:, j]), j].sum()),
                "train_auroc": float(roc_auc_score(
                    y_train[~np.isnan(y_train[:, j]), j],
                    head.predict_proba(scaler.transform(X_train[~np.isnan(y_train[:, j])]))[:, 1]
                )),
            },
        }

    # Handle Atelectasis (exploratory) - record actual returned count
    print(f"\n=== Atelectasis (exploratory) ===")
    j = chexpert_findings.index("Atelectasis")

    # Score holdout with its head (C=0.01)
    selected_C_ate = prev_results["findings"]["Atelectasis"]["training"]["selected_C"]
    head_ate, scaler_ate = fit_final_head(X_train, y_train, train_patients, j, selected_C_ate, CV_SEED)

    X_holdout_all = X_holdout
    X_holdout_all_scaled = scaler_ate.transform(X_holdout_all)
    scores_all_ate = head_ate.predict_proba(X_holdout_all_scaled)[:, 1]

    threshold_grid_ate = build_quantile_grid(scores_all_ate, biomedclip_quantile_levels, biomedclip_min_n_returned)

    # On eligible holdout
    y_h = y_holdout[:, j]
    valid = ~np.isnan(y_h)
    eligible_labels = y_h[valid].astype(int)
    scores_eligible = scores_all_ate[valid]

    best_yield = 0.0
    best_threshold = None
    best_viol = 1.0
    n_returned_at_best = 0

    for t in threshold_grid_ate:
        returned = scores_eligible <= t
        n_ret = returned.sum()
        if n_ret == 0:
            continue
        viol = eligible_labels[returned].mean()
        yield_rate = n_ret / len(scores_eligible)
        if viol <= chexpert_alpha_primary and yield_rate > best_yield:
            best_yield = yield_rate
            best_threshold = float(t)
            best_viol = float(viol)
            n_returned_at_best = int(n_ret)

    print(f"  Atelectasis: yield={best_yield:.4f}, viol={best_viol:.4f}, thresh={best_threshold}, n_returned={n_returned_at_best}")
    print(f"  Observed violation rate is UNDEFINED when return set is empty (n_returned=0)")

    artifact_manifest["findings"]["Atelectasis"] = {
        "status": "exploratory",
        "reason": "Oracle yield bound < 5% (0.0235) and no threshold achieves observed violation ≤ 0.10",
        "selected_C": float(selected_C_ate),
        "n_grid_thresholds": int(len(threshold_grid_ate)),
        "holdout_evaluation": {
            "n_eligible": int(len(eligible_labels)),
            "n_pos": int(eligible_labels.sum()),
            "n_neg": int(len(eligible_labels) - eligible_labels.sum()),
            "best_yield": float(best_yield),
            "best_violation_rate": float(best_viol),
            "best_threshold": float(best_threshold) if best_threshold is not None else None,
            "n_returned_at_best_threshold": int(n_returned_at_best),
            "meets_min_yield": bool(best_yield >= chexpert_min_yield),
            "violation_rate_defined": bool(n_returned_at_best > 0),
        },
        "oracle": {
            "negative_prevalence": float(prev_results["findings"]["Atelectasis"]["oracle"]["negative_prevalence"]),
            "oracle_upper_bound_yield": float(prev_results["findings"]["Atelectasis"]["oracle"]["oracle_upper_bound_yield"]),
            "meets_min_yield": False,
        },
    }

    # Save manifest
    manifest_path = output_dir / "artifact_manifest.json"
    with open(manifest_path, 'w') as f:
        json.dump(artifact_manifest, f, indent=2)

    manifest_hash = compute_sha256(manifest_path)
    print(f"\n=== Artifact Manifest ===")
    print(f"Path: {manifest_path}")
    print(f"SHA-256: {manifest_hash}")

    # Verify loadability
    print("\n=== Verifying loadability ===")
    for finding in eligible_findings:
        f_key = finding.lower().replace(' ', '_')
        head_path = output_dir / f"head_{f_key}.pkl"
        scaler_path = output_dir / f"scaler_{f_key}.pkl"
        grid_path = output_dir / f"grid_{f_key}.json"

        with open(head_path, 'rb') as f:
            h = pickle.load(f)
        with open(scaler_path, 'rb') as f:
            s = pickle.load(f)
        with open(grid_path) as f:
            g = json.load(f)

        print(f"  {finding}: head={type(h).__name__}, scaler={type(s).__name__}, grid={len(g['thresholds'])} thresholds")

    print(f"\nAll artifacts saved to: {output_dir}")
    print("Artifact freeze complete.")


if __name__ == "__main__":
    import argparse
    main()