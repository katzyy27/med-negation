#!/usr/bin/env python3
"""Priority 4: Development feasibility analysis for CheXpert-small.

Loads development partition, selects one image per patient (Option 2),
computes BiomedCLIP scores, builds finding-specific quantile grids,
applies strict policy eligibility, and evaluates frozen feasibility criteria.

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

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.constants import (
    chexpert_dir,
    chexpert_train_csv,
    chexpert_findings,
    chexpert_alpha_primary,
    chexpert_delta,
    chexpert_min_yield,
    chexpert_split_seed,
    chexpert_dev_frac,
    chexpert_cal_frac,
    biomedclip_model,
    biomedclip_embed_dim,
    biomedclip_quantile_levels,
    biomedclip_min_n_returned,
    chexpert_cache_dir,
)

from scripts.chexpert_split import (
    extract_patient_id,
    extract_study_id,
    load_chexpert_labels,
    get_all_frontal_images,
    load_split_manifest,
)

from src.feasibility import (
    oracle_yield_check,
    biomedclip_dev_feasibility_check,
    make_eligibility_decision,
    OracleYieldResult,
    BiomedCLIPDevFeasibilityResult,
)

from scripts.cache_biomedclip import (
    validate_biomedclip_cache,
    save_biomedclip_cache,
    load_biomedclip_cache,
)


# Frozen seeds
SELECTION_SEED = 20261106  # For Option 2 selection (shared constant)

# Frozen revision from prereg_amendment_2026-11-07_biomedclip_freeze.md
BIOMEDCLIP_REVISION = "9f341de24bfb00180f1b847274256e9b65a3a32e"
BIOMEDCLIP_REPO_ID = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
BIOMEDBERT_TOKENIZER_REVISION = "d673b8835373c6fa116d6d8006b33d48734e305d"
BIOMEDBERT_TOKENIZER_REPO_ID = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"


def finding_seed(finding: str, base_seed: int = 20261106) -> int:
    """Stable integer seed per finding (FNV-1a 32-bit)."""
    h = 0x811c9dc5
    for ch in finding.lower().replace(" ", "").encode('ascii'):
        h ^= ch
        h = (h * 0x01000193) & 0xffffffff
    return base_seed ^ h


def select_option2_images(
    frontal_df: pd.DataFrame,
    patient_ids: List[str],
    base_seed: int = SELECTION_SEED,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """
    Option 2: Finding-independent image sampling.
    Returns (patient_id -> selected_image_path, patient_id -> selected_study_id)
    Optimized with groupby for O(1) per-patient lookup.
    """
    rng = np.random.default_rng(base_seed)
    selected_paths = {}
    selected_studies = {}

    # Pre-group by patient_id for O(1) lookup
    grouped = frontal_df.groupby("patient_id")

    for pid in sorted(patient_ids):
        if pid not in grouped.groups:
            continue
        patient_images = grouped.get_group(pid).sort_values("Path")
        k = len(patient_images)
        if k == 0:
            continue
        idx = rng.integers(0, k)
        selected_row = patient_images.iloc[idx]
        selected_paths[pid] = selected_row["Path"]
        selected_studies[pid] = selected_row["study_id"]

    return selected_paths, selected_studies


def apply_strict_policy_on_selected(
    df: pd.DataFrame,
    selected_studies: Dict[str, str],
    findings: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply strict label policy on selected images.
    Returns (binary_labels, denominator_mask) both shape (n_patients, n_findings).
    - Strict: label ∈ {1, -1} → positive (1); label = 0 → negative (0); NaN → excluded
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
            if val in [1.0, -1.0]:
                binary[i, j] = 1
            elif val == 0.0:
                binary[i, j] = 0

    return binary, denominator


def build_quantile_grid(
    dev_scores: np.ndarray,
    quantile_levels: np.ndarray,
    min_n_returned: int = 50,
) -> np.ndarray:
    """
    Build prespecified quantile grid from development scores (per quantile-grid amendment).
    """
    # Compute raw quantile thresholds
    raw_thresholds = np.percentile(dev_scores, quantile_levels * 100)

    # Deduplicate
    thresholds = np.unique(raw_thresholds)

    # Ensure strict-to-loose ordering
    thresholds = np.sort(thresholds)

    # Enforce minimum retrieval at strictest threshold
    n_dev = len(dev_scores)
    if len(thresholds) > 0:
        n_ret_at_strictest = (dev_scores <= thresholds[0]).sum()
        if n_ret_at_strictest < min_n_returned:
            min_q = min_n_returned / n_dev
            candidate_qs = quantile_levels[quantile_levels > min_q]
            if len(candidate_qs) > 0:
                adjusted_strictest = np.percentile(dev_scores, candidate_qs[0] * 100)
                thresholds[0] = adjusted_strictest
                thresholds = np.unique(np.sort(thresholds))

    return thresholds.astype(np.float32)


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


def load_biomedclip_model(device: str, local_dir: str = "~/cache/negation_cxr/biomedclip_snapshot"):
    """Load BiomedCLIP from local snapshot."""
    import open_clip
    local_path = Path(local_dir).expanduser()
    if local_path.exists() and (local_path / "open_clip_config.json").exists():
        snapshot_path = str(local_path)
    else:
        # Fall back to HF Hub cache
        hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
        snapshot_dir = hf_cache / f"models--{BIOMEDCLIP_REPO_ID.replace('/', '--')}" / "snapshots" / BIOMEDCLIP_REVISION
        if snapshot_dir.exists() and (snapshot_dir / "open_clip_config.json").exists():
            snapshot_path = str(snapshot_dir)
        else:
            raise FileNotFoundError(f"BiomedCLIP snapshot not found at {local_path} or HF cache")

    print(f"Loading BiomedCLIP from: {snapshot_path}")
    model, _, preprocess = open_clip.create_model_and_transforms(
        f'local-dir:{snapshot_path}',
        device=device,
    )
    model.eval()
    return model, preprocess


def compute_biomedclip_scores(
    embeddings: np.ndarray,
    model,
    device: str,
    findings: List[str],
    tokenizer_dir: str = "~/cache/negation_cxr/biomedclip_snapshot/tokenizer",
) -> np.ndarray:
    """
    Compute cosine similarity scores between image embeddings and text prompts.

    Args:
        embeddings: Image embeddings (n_images, 512)
        model: Loaded BiomedCLIP model
        device: Device string
        findings: List of finding names
        tokenizer_dir: Local tokenizer directory (no network access)

    Returns:
        scores: (n_images, n_findings) cosine similarity scores
    """
    from transformers import AutoTokenizer
    from pathlib import Path

    tokenizer_path = Path(tokenizer_dir).expanduser()
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer not found at {tokenizer_path}")

    # Load tokenizer from local directory - NO NETWORK ACCESS
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)

    # Prepare prompts for all findings
    prompts = [f"a chest X-ray showing {f}" for f in findings]
    tokens = tokenizer(prompts, padding='max_length', max_length=256, truncation=True, return_tensors='pt')
    tokens = {k: v.to(device) for k, v in tokens.items()}

    # Compute text embeddings (normalized)
    with torch.no_grad():
        text_features = model.encode_text(tokens['input_ids'], normalize=True)

    # Compute scores (cosine similarity)
    image_features = torch.from_numpy(embeddings).to(device)
    with torch.no_grad():
        scores = image_features @ text_features.T  # (n_images, n_findings)

    return scores.cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description="Priority 4: Development feasibility analysis")
    parser.add_argument("--split-file", type=str, required=True, help="Path to split JSON file")
    parser.add_argument("--train-csv", type=str, required=True, help="Path to train.csv")
    parser.add_argument("--output", type=str, required=True, help="Output JSON path for results")
    parser.add_argument("--cache-dir", type=str, default=None, help="BiomedCLIP cache directory")
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"], help="Device")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for embedding extraction")
    parser.add_argument("--skip-extraction", action="store_true", help="Skip embedding extraction (assume cache exists)")
    parser.add_argument("--local-dir", type=str, default="~/cache/negation_cxr/biomedclip_snapshot", help="BiomedCLIP local snapshot dir")
    args = parser.parse_args()

    print("=" * 60)
    print("PRIORITY 4: DEVELOPMENT FEASIBILITY ANALYSIS")
    print("=" * 60)
    print(f"Alpha: {chexpert_alpha_primary}, Delta: {chexpert_delta}, Min yield: {chexpert_min_yield}")
    print(f"Findings: {chexpert_findings}")
    print(f"Split file: {args.split_file}")
    print(f"Train CSV: {args.train_csv}")
    print(f"Output: {args.output}")
    print(f"Device: {args.device}")
    print()

    # 1. Load split manifest
    split_path = Path(args.split_file)
    manifest = load_split_manifest(split_path)

    dev_ids = manifest["dev_patient_ids"]
    print(f"Development patients: {len(dev_ids)}")

    # 2. Load train labels and filter to development partition
    train_df = load_chexpert_labels(Path(args.train_csv))
    train_frontal_all = get_all_frontal_images(train_df)
    dev_df = train_frontal_all[train_frontal_all["patient_id"].isin(dev_ids)].copy()
    print(f"Development frontal images (after split): {len(dev_df)}")
    print(f"Development frontal patients (after split): {dev_df['patient_id'].nunique()}")

    # 3. Option 2 selection: one image per patient
    selected_paths, selected_studies = select_option2_images(dev_df, dev_ids)
    print(f"Selected images: {len(selected_paths)}")

    # Verify each patient has a selection
    assert len(selected_paths) == len(dev_ids), f"Missing selections: {len(dev_ids) - len(selected_paths)}"

    # 4. Load BiomedCLIP embeddings for selected development images
    cache_dir = Path(args.cache_dir) if args.cache_dir else chexpert_cache_dir
    dev_cache_path = cache_dir / "biomedclip_dev.npz"

    # Build expected image paths list (sorted by patient_id)
    expected_paths = [selected_paths[pid] for pid in sorted(dev_ids) if pid in selected_paths]

    if args.skip_extraction or dev_cache_path.exists():
        print(f"Loading cache from {dev_cache_path}")
        embeddings, image_ids, image_paths, metadata = load_biomedclip_cache(dev_cache_path)

        # Validate cache
        is_valid, msg = validate_biomedclip_cache(
            dev_cache_path,
            expected_n_images=len(expected_paths),
            expected_embed_dim=biomedclip_embed_dim,
            expected_image_paths=expected_paths,
        )
        if not is_valid:
            raise RuntimeError(f"Cache validation failed: {msg}")
        print(f"Cache validation: PASSED")

    else:
        print("Extracting BiomedCLIP embeddings (requires GPU)...")
        print("This requires: BiomedCLIP model download, CheXpert images accessible, GPU")
        print("Set --skip-extraction if cache already exists, or run extraction separately.")
        sys.exit(1)

    # Verify embeddings match selected patients
    assert image_ids == sorted(dev_ids), "Image IDs mismatch"

    # 5. Apply strict policy on selected studies (use dev_df which has one row per patient)
    binary_labels, denominator = apply_strict_policy_on_selected(
        dev_df, selected_studies, chexpert_findings
    )

    # 6. Compute BiomedCLIP scores (cosine similarity with text prompts)
    print("\nComputing BiomedCLIP scores...")
    model, _ = load_biomedclip_model(args.device, args.local_dir)
    scores = compute_biomedclip_scores(embeddings, model, args.device, chexpert_findings, args.local_dir + "/tokenizer")
    print(f"Scores shape: {scores.shape}")
    print(f"Score range: [{scores.min():.4f}, {scores.max():.4f}]")

    # Filter to only selected patients (in order)
    dev_patient_order = sorted(dev_ids)

    print("\n=== PER-FINDING ELIGIBILITY COUNTS ===")
    finding_results = {}

    for j, finding in enumerate(chexpert_findings):
        # Get denominator mask for this finding
        denom_mask = denominator[:, j].astype(bool)
        denom_patients = [dev_patient_order[i] for i in range(len(dev_patient_order)) if denom_mask[i]]

        n_eligible = len(denom_patients)
        n_pos = int(binary_labels[denom_mask, j].sum())
        n_neg = n_eligible - n_pos

        print(f"{finding}:")
        print(f"  Eligible denominator: {n_eligible}")
        print(f"  Positive (1/-1): {n_pos}")
        print(f"  Negative (0): {n_neg}")

        if n_eligible == 0:
            print(f"  WARNING: No eligible patients for {finding}")
            finding_results[finding] = {
                "eligible_denominator": 0,
                "positive_count": 0,
                "negative_count": 0,
                "oracle": None,
                "biomedclip": None,
                "eligibility": {"status": "exploratory", "reason": "No eligible patients"},
            }
            continue

        # 7. Oracle yield check
        oracle_result = oracle_yield_check(
            finding, binary_labels[denom_mask, j], chexpert_alpha_primary, chexpert_delta, chexpert_min_yield
        )

        # 8. BiomedCLIP development feasibility
        # Get scores for eligible patients only
        eligible_scores = scores[denom_mask, j]
        eligible_labels = binary_labels[denom_mask, j]

        # Build quantile grid from all development scores for this finding
        dev_scores_all = scores[:, j]
        threshold_grid = build_quantile_grid(dev_scores_all, biomedclip_quantile_levels, biomedclip_min_n_returned)
        print(f"  Quantile grid: {len(threshold_grid)} thresholds, range [{threshold_grid.min():.4f}, {threshold_grid.max():.4f}]")

        biomed_result = biomedclip_dev_feasibility_check(
            finding, eligible_scores, eligible_labels, threshold_grid,
            chexpert_alpha_primary, chexpert_delta, chexpert_min_yield, "strict"
        )

        finding_results[finding] = {
            "eligible_denominator": n_eligible,
            "positive_count": n_pos,
            "negative_count": n_neg,
            "oracle": {
                "negative_prevalence": oracle_result.negative_prevalence,
                "oracle_upper_bound_yield": oracle_result.oracle_upper_bound_yield,
                "meets_min_yield": oracle_result.meets_min_yield,
            },
            "biomedclip": {
                "development_yield": biomed_result.development_yield,
                "development_violation_rate": biomed_result.development_violation_rate,
                "threshold_used": biomed_result.threshold_used,
                "meets_min_yield": biomed_result.meets_min_yield,
                "n_thresholds_tested": len(threshold_grid),
            },
            "eligibility": {
                "status": "pending",
                "reason": "",
            },
        }

        # Make eligibility decision
        status, reason = make_eligibility_decision(oracle_result, biomed_result)
        finding_results[finding]["eligibility"] = {
            "status": status,
            "reason": reason,
        }
        print(f"  Oracle yield bound: {oracle_result.oracle_upper_bound_yield:.4f} (meets_min_yield={oracle_result.meets_min_yield})")
        print(f"  BiomedCLIP dev yield: {biomed_result.development_yield:.4f} (meets_min_yield={biomed_result.meets_min_yield})")
        print(f"  BiomedCLIP dev violation rate: {biomed_result.development_violation_rate:.4f}")
        print(f"  Eligibility: {status} - {reason}")

    # Save results
    output_data = {
        "timestamp": datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
        "split_hash": manifest["split_hash"],
        "n_dev_patients": len(dev_ids),
        "alpha": chexpert_alpha_primary,
        "delta": chexpert_delta,
        "min_yield": chexpert_min_yield,
        "findings": finding_results,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2, default=str)

    print(f"\nResults saved to {output_path}")
    print("Priority 4 development feasibility complete.")


if __name__ == "__main__":
    main()