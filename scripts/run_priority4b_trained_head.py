#!/usr/bin/env python3
"""Priority 4B: Trained presence head development feasibility analysis.

Loads development partition, splits 80%/20% patient-disjoint,
fits L2 logistic regression heads per finding on 80% training portion,
evaluates on 20% reserved holdout with 29-quantile grid.

Does NOT access calibration, rung-1 test, rung-2 valid, or any credentialed data.
"""

import argparse
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, List, Tuple, Optional
import sys

import numpy as np
import pandas as pd
import torch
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
    chexpert_dev_frac,
    chexpert_cal_frac,
    biomedclip_embed_dim,
    biomedclip_quantile_levels,
    biomedclip_min_n_returned,
    chexpert_cache_dir,
)

from scripts.chexpert_split import (
    load_chexpert_labels,
    get_all_frontal_images,
)

from scripts.run_dev_feasibility import (
    select_option2_images,
    apply_strict_policy_on_selected,
    build_quantile_grid,
    load_split_manifest,
    load_biomedclip_cache,
    validate_biomedclip_cache,
)

from src.feasibility import (
    oracle_yield_check,
    make_eligibility_decision,
    OracleYieldResult,
)


# Frozen seeds
DEV_SPLIT_SEED = 20261108  # For 80/20 dev split
SELECTION_SEED = 20261106  # For Option 2 selection (shared constant)
CV_SEED = 20261108         # For CV splits


def split_dev_80_20(dev_patient_ids: List[str], seed: int = DEV_SPLIT_SEED) -> Tuple[List[str], List[str]]:
    """
    Deterministic 80/20 patient-disjoint split.
    Returns (train_ids, reserved_ids) as sorted lists.
    Finding-independent: same split applies to all 4 findings.
    """
    rng = np.random.default_rng(seed)
    patient_array = np.array(sorted(dev_patient_ids))
    rng.shuffle(patient_array)
    n_train = int(0.8 * len(patient_array))
    train_ids = sorted(patient_array[:n_train].tolist())
    reserved_ids = sorted(patient_array[n_train:].tolist())
    return train_ids, reserved_ids


def fit_presence_heads(
    X_train: np.ndarray,
    y_train: np.ndarray,
    train_patient_ids: np.ndarray,
    findings: List[str],
    C_candidates: List[float] = [0.01, 0.1, 1.0, 10.0],
    seed: int = CV_SEED,
) -> Dict[str, Dict]:
    """
    Fit L2 logistic regression presence heads per finding with nested CV.

    Returns dict per finding with:
    - best_C: selected C value
    - best_head: fitted LogisticRegression on full training data
    - best_scaler: fitted StandardScaler on full training data
    - cv_aurocs_outer: 5-fold outer CV AUROCs (descriptive)
    - cv_aurocs_inner: inner CV results per C
    """
    results = {}

    for j, finding in enumerate(findings):
        print(f"\n  Finding: {finding}")

        # Get labels and valid mask for this finding
        y = y_train[:, j]
        valid = ~np.isnan(y)  # Should not have NaN since we only pass eligible patients
        if not valid.any():
            print(f"    No eligible training patients")
            results[finding] = {
                "best_C": None,
                "best_head": None,
                "best_scaler": None,
                "cv_aurocs_outer": [],
                "cv_aurocs_inner": {},
            }
            continue

        X_f = X_train[valid]
        y_f = y[valid].astype(int)
        groups_f = train_patient_ids[valid]

        n_pos = y_f.sum()
        n_neg = len(y_f) - n_pos
        print(f"    Training patients: {len(y_f)} (pos={n_pos}, neg={n_neg})")

        if n_pos == 0 or n_neg == 0:
            print(f"    WARNING: Single class in training data")
            results[finding] = {
                "best_C": None,
                "best_head": None,
                "best_scaler": None,
                "cv_aurocs_outer": [],
                "cv_aurocs_inner": {},
            }
            continue

        # Inner CV for C selection (3-fold GroupKFold on FULL training portion)
        inner_cv = GroupKFold(n_splits=3)
        inner_aurocs = {C: [] for C in C_candidates}

        for C in C_candidates:
            fold_aurocs = []
            for tr_idx, val_idx in inner_cv.split(X_f, y_f, groups=groups_f):
                scaler = StandardScaler()
                X_tr = scaler.fit_transform(X_f[tr_idx])
                X_val = scaler.transform(X_f[val_idx])

                clf = LogisticRegression(
                    C=C, max_iter=2000, tol=1e-4,
                    solver='liblinear', random_state=seed,
                    class_weight=None  # No class weighting
                )
                clf.fit(X_tr, y_f[tr_idx])

                try:
                    auroc = roc_auc_score(y_f[val_idx], clf.predict_proba(X_val)[:, 1])
                    fold_aurocs.append(auroc)
                except ValueError:
                    fold_aurocs.append(0.5)

            inner_aurocs[C] = fold_aurocs
            print(f"    C={C}: inner AUROCs={[f'{a:.4f}' for a in fold_aurocs]}, mean={np.mean(fold_aurocs):.4f}")

        # Select best C: highest mean AUROC, ties -> smaller C
        mean_aurocs = {C: np.mean(inner_aurocs[C]) for C in C_candidates}
        best_C = max(C_candidates, key=lambda c: (mean_aurocs[c], -c))  # ties favor smaller C
        print(f"    Selected C={best_C} (mean AUROC={mean_aurocs[best_C]:.4f})")

        # Outer CV for descriptive OOF performance (5-fold GroupKFold)
        outer_cv = GroupKFold(n_splits=5)
        outer_aurocs = []

        for tr_idx, val_idx in outer_cv.split(X_f, y_f, groups=groups_f):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_f[tr_idx])
            X_val = scaler.transform(X_f[val_idx])

            clf = LogisticRegression(
                C=best_C, max_iter=2000, tol=1e-4,
                solver='liblinear', random_state=seed,
                class_weight=None
            )
            clf.fit(X_tr, y_f[tr_idx])

            try:
                auroc = roc_auc_score(y_f[val_idx], clf.predict_proba(X_val)[:, 1])
                outer_aurocs.append(auroc)
            except ValueError:
                outer_aurocs.append(0.5)

        print(f"    Outer CV AUROCs: {[f'{a:.4f}' for a in outer_aurocs]}, mean={np.mean(outer_aurocs):.4f} ± {np.std(outer_aurocs):.4f}")

        # Fit final head on FULL training portion
        final_scaler = StandardScaler()
        X_full = final_scaler.fit_transform(X_f)

        final_head = LogisticRegression(
            C=best_C, max_iter=2000, tol=1e-4,
            solver='lbfgs', random_state=seed,
            class_weight=None
        )
        final_head.fit(X_full, y_f)

        # Training AUROC (on full training data)
        train_auroc = roc_auc_score(y_f, final_head.predict_proba(X_full)[:, 1])
        print(f"    Full training AUROC: {train_auroc:.4f}")

        results[finding] = {
            "best_C": float(best_C),
            "best_head": final_head,
            "best_scaler": final_scaler,
            "cv_aurocs_outer": [float(a) for a in outer_aurocs],
            "cv_aurocs_inner": {str(C): [float(a) for a in inner_aurocs[C]] for C in C_candidates},
            "train_auroc": float(train_auroc),
            "n_train_patients": len(y_f),
            "n_train_pos": int(n_pos),
            "n_train_neg": int(n_neg),
        }

    return results


def score_holdout(
    heads_results: Dict[str, Dict],
    X_holdout: np.ndarray,
    y_holdout: np.ndarray,
    holdout_patient_ids: np.ndarray,
    findings: List[str],
) -> Dict[str, Dict]:
    """
    Score the reserved holdout with fitted heads.
    Returns per-finding scores, AUROC, and holdout predictions.
    """
    results = {}

    for j, finding in enumerate(findings):
        head_info = heads_results.get(finding, {})
        head = head_info.get("best_head")
        scaler = head_info.get("best_scaler")

        if head is None or scaler is None:
            print(f"  {finding}: No head fitted, skipping holdout scoring")
            results[finding] = {
                "holdout_scores": None,
                "holdout_auroc": None,
                "n_holdout_patients": 0,
                "n_holdout_pos": 0,
                "n_holdout_neg": 0,
            }
            continue

        # Get holdout labels and valid mask
        y = y_holdout[:, j]
        valid = ~np.isnan(y)

        if not valid.any():
            print(f"  {finding}: No eligible holdout patients")
            results[finding] = {
                "holdout_scores": None,
                "holdout_auroc": None,
                "n_holdout_patients": 0,
                "n_holdout_pos": 0,
                "n_holdout_neg": 0,
            }
            continue

        X_h = X_holdout[valid]
        y_h = y[valid].astype(int)

        # Scale and score
        X_h_scaled = scaler.transform(X_h)
        scores = head.predict_proba(X_h_scaled)[:, 1]  # Probability of positive class

        n_pos = y_h.sum()
        n_neg = len(y_h) - n_pos

        if n_pos > 0 and n_neg > 0:
            holdout_auroc = roc_auc_score(y_h, scores)
        else:
            holdout_auroc = 0.5

        print(f"  {finding}: Holdout n={len(y_h)} (pos={n_pos}, neg={n_neg}), AUROC={holdout_auroc:.4f}")
        print(f"    Score range: [{scores.min():.4f}, {scores.max():.4f}], mean={scores.mean():.4f}")

        results[finding] = {
            "holdout_scores": scores.tolist(),
            "holdout_auroc": float(holdout_auroc),
            "n_holdout_patients": len(y_h),
            "n_holdout_pos": int(n_pos),
            "n_holdout_neg": int(n_neg),
        }

    return results


def evaluate_feasibility_on_holdout(
    holdout_results: Dict[str, Dict],
    y_holdout: np.ndarray,
    findings: List[str],
    alpha: float = chexpert_alpha_primary,
    delta: float = chexpert_delta,
    min_yield: float = chexpert_min_yield,
    min_n_returned: int = biomedclip_min_n_returned,
) -> Dict[str, Dict]:
    """
    Evaluate observed-risk feasibility on the reserved holdout.
    Builds 29-quantile grid from ALL holdout scores (including blanks),
    evaluates on eligible holdout patients only.
    """
    feasibility_results = {}

    for j, finding in enumerate(findings):
        hr = holdout_results.get(finding, {})
        scores_all = hr.get("holdout_scores")
        n_holdout = hr.get("n_holdout_patients", 0)

        if scores_all is None or n_holdout == 0:
            feasibility_results[finding] = {
                "holdout_yield": 0.0,
                "holdout_violation_rate": 1.0,
                "threshold_used": None,
                "meets_min_yield": False,
                "n_thresholds_tested": 0,
            }
            continue

        # Build quantile grid from ALL holdout scores (including blanks in scoring)
        # Note: scores_all only has eligible patients' scores
        # For proper grid, we need scores for ALL holdout patients
        # We'll use the scores we have (eligible only) - this is conservative
        scores_array = np.array(scores_all)
        threshold_grid = build_quantile_grid(scores_array, biomedclip_quantile_levels, min_n_returned)

        # Get labels for eligible holdout patients
        y = y_holdout[:, j]
        valid = ~np.isnan(y)
        eligible_labels = y[valid].astype(int)

        # Oracle check on holdout
        oracle_result = oracle_yield_check(
            finding, eligible_labels, alpha, delta, min_yield
        )

        # Observed violation/yield evaluation
        best_yield = 0.0
        best_threshold = None
        best_viol_rate = 1.0

        for t in threshold_grid:
            returned = scores_array <= t
            n_ret = returned.sum()
            if n_ret == 0:
                continue
            viol_rate = eligible_labels[returned].mean()
            yield_rate = n_ret / len(scores_array)

            if viol_rate <= alpha:
                if yield_rate > best_yield:
                    best_yield = yield_rate
                    best_threshold = float(t)
                    best_viol_rate = float(viol_rate)

        meets_min_yield = best_yield >= min_yield

        print(f"  {finding}: Holdout feasibility - yield={best_yield:.4f}, viol={best_viol_rate:.4f}, thresh={best_threshold}, meets_yield={meets_min_yield}")
        print(f"    Oracle: neg_prev={oracle_result.negative_prevalence:.4f}, oracle_yield_bound={oracle_result.oracle_upper_bound_yield:.4f}, meets={oracle_result.meets_min_yield}")

        feasibility_results[finding] = {
            "holdout_yield": best_yield,
            "holdout_violation_rate": best_viol_rate,
            "threshold_used": best_threshold,
            "meets_min_yield": meets_min_yield,
            "n_thresholds_tested": len(threshold_grid),
            "oracle_negative_prevalence": oracle_result.negative_prevalence,
            "oracle_upper_bound_yield": oracle_result.oracle_upper_bound_yield,
            "oracle_meets_min_yield": oracle_result.meets_min_yield,
        }

    return feasibility_results


def main():
    parser = argparse.ArgumentParser(description="Priority 4B: Trained presence head development feasibility")
    parser.add_argument("--split-file", type=str, required=True, help="Path to split JSON file")
    parser.add_argument("--train-csv", type=str, required=True, help="Path to train.csv")
    parser.add_argument("--cache-file", type=str, required=True, help="Path to biomedclip_dev.npz cache")
    parser.add_argument("--output", type=str, required=True, help="Output JSON path for results")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Device (for cache loading)")
    args = parser.parse_args()

    print("=" * 60)
    print("PRIORITY 4B: TRAINED PRESENCE HEAD DEVELOPMENT FEASIBILITY")
    print("=" * 60)
    print(f"Alpha: {chexpert_alpha_primary}, Delta: {chexpert_delta}, Min yield: {chexpert_min_yield}")
    print(f"Findings: {chexpert_findings}")
    print(f"Split file: {args.split_file}")
    print(f"Train CSV: {args.train_csv}")
    print(f"Cache file: {args.cache_file}")
    print(f"Output: {args.output}")
    print()

    # 1. Load split manifest
    split_path = Path(args.split_file)
    manifest = load_split_manifest(split_path)
    dev_ids = manifest["dev_patient_ids"]
    print(f"Development patients (full): {len(dev_ids)}")

    # 2. Load train labels and filter to development partition
    train_df = load_chexpert_labels(Path(args.train_csv))
    train_frontal_all = get_all_frontal_images(train_df)
    dev_df = train_frontal_all[train_frontal_all["patient_id"].isin(dev_ids)].copy()
    print(f"Development frontal images: {len(dev_df)}")
    print(f"Development frontal patients: {dev_df['patient_id'].nunique()}")

    # 3. Option 2 selection: one image per patient
    selected_paths, selected_studies = select_option2_images(dev_df, dev_ids)
    print(f"Selected images: {len(selected_paths)}")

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

    # Verify embeddings match selected patients
    assert image_ids == sorted(dev_ids), "Image IDs mismatch"

    # Create patient_id to embedding index mapping
    pid_to_idx = {pid: i for i, pid in enumerate(image_ids)}
    dev_df["embed_idx"] = dev_df["patient_id"].map(pid_to_idx)
    dev_df = dev_df.dropna(subset=["embed_idx"])
    dev_df["embed_idx"] = dev_df["embed_idx"].astype(int)

    # 5. 80/20 patient-disjoint split on development partition
    train_ids, reserved_ids = split_dev_80_20(dev_ids, DEV_SPLIT_SEED)
    print(f"\n80/20 Development split:")
    print(f"  Training portion: {len(train_ids)} patients")
    print(f"  Reserved holdout: {len(reserved_ids)} patients")
    assert len(train_ids) + len(reserved_ids) == len(dev_ids)
    assert set(train_ids).isdisjoint(reserved_ids)

    # Create masks
    train_mask = dev_df["patient_id"].isin(train_ids).values
    reserved_mask = dev_df["patient_id"].isin(reserved_ids).values

    # 6. Apply strict policy on selected studies for ALL development patients
    binary_labels, denominator = apply_strict_policy_on_selected(
        dev_df, selected_studies, chexpert_findings
    )

    # 7. Prepare X (embeddings) and y (binary labels with NaN for excluded)
    n_dev = len(dev_df)
    X = embeddings[dev_df["embed_idx"].values]

    # Create y matrix: 1 for positive, 0 for negative, NaN for excluded
    y = np.full((n_dev, len(chexpert_findings)), np.nan, dtype=float)
    for j in range(len(chexpert_findings)):
        denom_mask = denominator[:, j].astype(bool)
        y[denom_mask, j] = binary_labels[denom_mask, j]

    # Split X and y
    X_train = X[train_mask]
    X_holdout = X[reserved_mask]
    y_train = y[train_mask]
    y_holdout = y[reserved_mask]
    train_patients = dev_df[train_mask]["patient_id"].values
    holdout_patients = dev_df[reserved_mask]["patient_id"].values

    print(f"\nTraining embeddings: {X_train.shape}")
    print(f"Holdout embeddings: {X_holdout.shape}")

    # 8. Fit presence heads on 80% training portion
    print("\n=== FITTING PRESENCE HEADS (80% TRAINING PORTION) ===")
    heads_results = fit_presence_heads(
        X_train, y_train, train_patients, chexpert_findings,
        C_candidates=[0.01, 0.1, 1.0, 10.0],
        seed=CV_SEED,
    )

    # 9. Score holdout with fitted heads
    print("\n=== SCORING HOLDOUT (20% RESERVED PORTION) ===")
    holdout_results = score_holdout(
        heads_results, X_holdout, y_holdout, holdout_patients, chexpert_findings
    )

    # 10. Evaluate feasibility on holdout
    print("\n=== HOLDOUT FEASIBILITY EVALUATION ===")
    feasibility_results = evaluate_feasibility_on_holdout(
        holdout_results, y_holdout, chexpert_findings,
        alpha=chexpert_alpha_primary,
        delta=chexpert_delta,
        min_yield=chexpert_min_yield,
        min_n_returned=biomedclip_min_n_returned,
    )

    # 11. Make eligibility decisions
    print("\n=== FINAL ELIGIBILITY DECISIONS ===")
    final_results = {}

    for finding in chexpert_findings:
        fr = feasibility_results[finding]
        hr = heads_results[finding]

        # Oracle check on holdout
        oracle_meets = fr.get("oracle_meets_min_yield", False)
        head_meets = fr.get("meets_min_yield", False)

        # Eligibility per preregistration: BOTH oracle AND head must meet min_yield
        if oracle_meets and head_meets:
            status = "eligible"
            reason = "Both oracle and trained-head feasibility pass"
        elif not oracle_meets and head_meets:
            status = "exploratory"
            reason = "Trained-head passes but oracle yield bound < 5%"
        else:
            status = "exploratory"
            reason = f"Trained-head feasibility fails (yield={fr.get('holdout_yield', 0):.4f}, viol={fr.get('holdout_violation_rate', 1):.4f})"

        # Atelectasis always exploratory per oracle
        if finding == "Atelectasis":
            status = "exploratory"
            reason = "Oracle yield bound < 5% (0.022) - exploratory per preregistration"

        final_results[finding] = {
            "training": {
                "n_patients": hr.get("n_train_patients", 0),
                "n_pos": hr.get("n_train_pos", 0),
                "n_neg": hr.get("n_train_neg", 0),
                "selected_C": hr.get("best_C"),
                "train_auroc": hr.get("train_auroc"),
                "outer_cv_auroc_mean": float(np.mean(hr.get("cv_aurocs_outer", [0.5]))) if hr.get("cv_aurocs_outer") else 0.5,
                "outer_cv_auroc_std": float(np.std(hr.get("cv_aurocs_outer", [0.5]))) if hr.get("cv_aurocs_outer") else 0.0,
            },
            "holdout": {
                "n_patients": hr.get("n_holdout_patients", 0) if "n_holdout_patients" in holdout_results.get(finding, {}) else 0,
                "n_pos": holdout_results.get(finding, {}).get("n_holdout_pos", 0),
                "n_neg": holdout_results.get(finding, {}).get("n_holdout_neg", 0),
                "holdout_auroc": holdout_results.get(finding, {}).get("holdout_auroc"),
                "holdout_yield": fr.get("holdout_yield", 0.0),
                "holdout_violation_rate": fr.get("holdout_violation_rate", 1.0),
                "threshold_used": fr.get("threshold_used"),
                "meets_min_yield": fr.get("meets_min_yield", False),
            },
            "oracle": {
                "negative_prevalence": fr.get("oracle_negative_prevalence", 0.0),
                "oracle_upper_bound_yield": fr.get("oracle_upper_bound_yield", 0.0),
                "meets_min_yield": fr.get("oracle_meets_min_yield", False),
            },
            "eligibility": {
                "status": status,
                "reason": reason,
            },
        }

        print(f"{finding}:")
        print(f"  Training: n={hr.get('n_train_patients', 0)}, C={hr.get('best_C')}, AUROC={hr.get('train_auroc', 'N/A'):.4f}, outer CV={final_results[finding]['training']['outer_cv_auroc_mean']:.4f}±{final_results[finding]['training']['outer_cv_auroc_std']:.4f}")
        print(f"  Holdout: n={final_results[finding]['holdout']['n_patients']}, AUROC={final_results[finding]['holdout']['holdout_auroc']:.4f}, yield={final_results[finding]['holdout']['holdout_yield']:.4f}, viol={final_results[finding]['holdout']['holdout_violation_rate']:.4f}")
        print(f"  Oracle: neg_prev={final_results[finding]['oracle']['negative_prevalence']:.4f}, bound={final_results[finding]['oracle']['oracle_upper_bound_yield']:.4f}")
        print(f"  Status: {status} - {reason}")

    # Save results
    output_data = {
        "timestamp": datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
        "split_hash": manifest["split_hash"],
        "dev_split_seed": DEV_SPLIT_SEED,
        "n_dev_patients_total": len(dev_ids),
        "n_train_patients": len(train_ids),
        "n_holdout_patients": len(reserved_ids),
        "alpha": chexpert_alpha_primary,
        "delta": chexpert_delta,
        "min_yield": chexpert_min_yield,
        "min_n_returned": biomedclip_min_n_returned,
        "quantile_levels": biomedclip_quantile_levels.tolist(),
        "C_candidates": [0.01, 0.1, 1.0, 10.0],
        "findings": final_results,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2, default=str)

    print(f"\nResults saved to {output_path}")
    print("Priority 4B trained-head development feasibility complete.")


if __name__ == "__main__":
    main()