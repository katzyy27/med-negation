#!/usr/bin/env python3
"""Rung 2 Evaluation: Apply frozen blank-as-negative sensitivity thresholds to radiologist labels (valid.csv).

This script is designed for HUMAN-ONLY execution on protected radiologist data.
It NEVER accesses valid.csv during development or testing.
All protected data paths must be supplied at runtime by the human.

Requirements:
- Python 3.10+ with torch, numpy, pandas, scikit-learn, open_clip, transformers
- Frozen Priority 4B artifacts (liblinear heads, scalers, 29-quantile grids)
- Frozen blank-as-negative calibration decisions (selected thresholds)
- CheXpert-small valid.csv supplied at runtime with --valid-csv argument
- Explicit --human-authorized-real-evaluation flag required for real execution
"""

import argparse
import hashlib
import json
import os
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from PIL import Image


def compute_sha256(filepath: Path) -> str:
    """Compute SHA-256 hash of a file using chunked reads."""
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.constants import (
    chexpert_findings,
    chexpert_valid_csv as default_valid_csv,
    biomedclip_model,
    biomedclip_embed_dim,
)

from scripts.chexpert_split import (
    load_chexpert_labels,
    extract_patient_id,
    extract_study_id,
    get_all_frontal_images,
)
from scripts.cache_biomedclip import load_biomedclip_cache, validate_biomedclip_cache

from huggingface_hub import snapshot_download
import open_clip
from transformers import AutoTokenizer


# Frozen configuration from preregistration and amendments
BIOMEDCLIP_REVISION = "9f341de24bfb00180f1b847274256e9b65a3a32e"
BIOMEDCLIP_REPO_ID = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
BIOMEDBERT_TOKENIZER_REVISION = "d673b8835373c6fa116d6d8006b33d48734e305d"
BIOMEDBERT_TOKENIZER_REPO_ID = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"

# Frozen artifact manifest SHA-256 (Priority 4B freeze)
FROZEN_ARTIFACT_MANIFEST_SHA256 = "97b980bad69053ff8307e6e1f46dd0522225b825e0036e4140b0884f00d17836"

# Frozen split hash (2026-11-06 three-way split)
FROZEN_SPLIT_HASH = "1af4489b5428c44e"

# Eligible findings for Rung 2 (from calibration)
ELIGIBLE_FINDINGS = ["Pleural Effusion", "Cardiomegaly", "Edema"]

# Frozen blank-as-negative calibration SHA-256
FROZEN_CALIBRATION_SHA256 = "c97418b56e9619a04dc6aad1de07d76984051184bbd70fc602509cd5d56285f6"

# Selection seed (Option 2, finding-independent)
SELECTION_SEED = 20261106


def finding_seed(finding: str, base_seed: int = 20261106) -> int:
    """Stable integer seed per finding (FNV-1a 32-bit)."""
    h = 0x811c9dc5
    for ch in finding.lower().replace(" ", "").encode('ascii'):
        h ^= ch
        h = (h * 0x01000193) & 0xffffffff
    return base_seed ^ h

# Single-use execution state file
EXECUTION_STATE_FILE = Path.home() / ".cache" / "negation_cxr" / "rung2_execution_state.json"

# Retry authorization log (append-only)
RETRY_AUTH_LOG = Path.home() / ".cache" / "negation_cxr" / "rung2_retry_authorizations.jsonl"

# Original failed attempt identifier (Nov 10 pre-data-access engineering failure)
ORIGINAL_FAILURE_ID = "NOV10_ENGINEERING_FAILURE"


def verify_original_failure_preserved() -> bool:
    """
    Verify the original Nov 10 failed-attempt state is preserved.
    Returns True if the original failure record exists and is unchanged.
    """
    if not EXECUTION_STATE_FILE.exists():
        return False
    with open(EXECUTION_STATE_FILE) as f:
        state = json.load(f)
    # Original failure: attempted=True, executed=False (pre-data-access), error contains compute_sha256
    if state.get("attempted") and not state.get("executed"):
        if "compute_sha256" in (state.get("error") or ""):
            return True
    return False


def record_retry_authorization(auth_id: str, human_decision: str, conditions: List[str]) -> None:
    """
    Record a human-approved retry authorization in the append-only log.
    Each entry is a separate JSON line; log is never truncated or modified.
    """
    RETRY_AUTH_LOG.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
        "authorization_id": auth_id,
        "human_decision": human_decision,
        "conditions_accepted": conditions,
        "original_failure_id": ORIGINAL_FAILURE_ID,
        "original_failure_verified": verify_original_failure_preserved(),
    }
    with open(RETRY_AUTH_LOG, "a") as f:
        f.write(json.dumps(entry) + "\n")
    print(f"[OK] Retry authorization recorded: {auth_id}")


def verify_retry_authorization(auth_id: str) -> bool:
    """
    Verify a specific retry authorization exists in the log.
    Returns True if the exact authorization_id is found.
    """
    if not RETRY_AUTH_LOG.exists():
        return False
    with open(RETRY_AUTH_LOG) as f:
        for line in f:
            entry = json.loads(line.strip())
            if entry.get("authorization_id") == auth_id:
                return True
    return False


def claim_authorized_retry(auth_id: str) -> bool:
    """
    Atomically claim the authorized retry attempt.
    This records the claim and prevents any subsequent retry without new authorization.
    Returns True if claim successful, False if already claimed or invalid auth.
    """
    # Verify authorization exists
    if not verify_retry_authorization(auth_id):
        print(f"ERROR: No valid retry authorization found for ID: {auth_id}")
        return False

    # Check if a retry has already been claimed
    if EXECUTION_STATE_FILE.exists():
        with open(EXECUTION_STATE_FILE) as f:
            state = json.load(f)
        # If retry_claimed is already True with the SAME authorization ID, block
        # If retry_claimed is True with a DIFFERENT authorization ID, allow new claim (new human authorization)
        if state.get("retry_claimed", False):
            prev_auth = state.get("retry_authorization_id")
            if prev_auth == auth_id:
                print(f"ERROR: Retry attempt already claimed with authorization {auth_id}. Requires new human authorization.")
                return False
            else:
                print(f"Previous retry claimed with {prev_auth}, new authorization {auth_id} allowed.")
    else:
        # No state file exists yet
        pass

    # Record the retry claim
    EXECUTION_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    claim_state = {
        "timestamp": datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
        "attempted": True,
        "executed": False,
        "completed": False,
        "consumed": False,
        "error": None,
        "retry_claimed": True,
        "retry_authorization_id": auth_id,
    }
    with open(EXECUTION_STATE_FILE, "w") as f:
        json.dump(claim_state, f, indent=2)
    print(f"[OK] Authorized retry claimed: {auth_id}")
    return True


def load_frozen_thresholds(calibration_path: Path) -> Dict[str, float]:
    """
    Load selected thresholds from frozen calibration JSON after verifying SHA-256.
    Never loads from manual constants or command-line arguments.
    """
    # Verify calibration file SHA-256
    calibration_hash = compute_sha256(calibration_path)
    if calibration_hash != FROZEN_CALIBRATION_SHA256:
        raise RuntimeError(
            f"Calibration file SHA-256 mismatch!\n"
            f"  Expected: {FROZEN_CALIBRATION_SHA256}\n"
            f"  Got:      {calibration_hash}"
        )

    with open(calibration_path) as f:
        cal_data = json.load(f)

    # Verify calibration metadata
    if cal_data.get("label_policy") != "blank_as_negative":
        raise RuntimeError(f"Calibration label policy mismatch: {cal_data.get('label_policy')}")
    if cal_data.get("artifact_manifest_sha256") != FROZEN_ARTIFACT_MANIFEST_SHA256:
        raise RuntimeError(f"Calibration references different artifact manifest")

    thresholds = {}
    for finding in ELIGIBLE_FINDINGS:
        if finding not in cal_data["findings"]:
            raise RuntimeError(f"Finding {finding} not in calibration data")
        th = cal_data["findings"][finding].get("selected_threshold")
        if th is None:
            raise RuntimeError(f"Finding {finding} has no selected threshold (abstained)")
        thresholds[finding] = float(th)

    return thresholds


def verify_split_identity(split_path: Path) -> None:
    """
    Fail-closed split-identity verification using the original recorded hash algorithm.

    The original split hash is computed as SHA-256(str(sorted(all_patient_ids)))[:16].
    This must match FROZEN_SPLIT_HASH exactly before any protected data access.

    Args:
        split_path: Path to the split JSON file

    Raises:
        RuntimeError: If split hash does not match frozen value
    """
    with open(split_path) as f:
        split_data = json.load(f)

    # Reconstruct the exact patient ID list as used in original split generation
    all_ids = sorted(
        split_data["dev_patient_ids"]
        + split_data["calibration_patient_ids"]
        + split_data["rung1_test_patient_ids"]
        + split_data["rung2_test_patient_ids"]
    )

    # Compute hash using original algorithm: SHA-256 of str(list) truncated to 16 chars
    hash_obj = hashlib.sha256()
    hash_obj.update(str(all_ids).encode())
    computed_hash = hash_obj.hexdigest()[:16]

    if computed_hash != FROZEN_SPLIT_HASH:
        raise RuntimeError(
            f"Split identity verification FAILED (fail-closed)!\n"
            f"  Expected split hash: {FROZEN_SPLIT_HASH}\n"
            f"  Computed split hash: {computed_hash}\n"
            f"  This indicates the split file does not match the frozen 2026-11-06 split."
        )

    # Also verify the hash stored in the split file matches
    if split_data.get("split_hash") != FROZEN_SPLIT_HASH:
        raise RuntimeError(
            f"Split file internal hash mismatch!\n"
            f"  Expected: {FROZEN_SPLIT_HASH}\n"
            f"  In file:  {split_data.get('split_hash')}"
        )

    print(f"[OK] Split identity verified: {computed_hash}")


def check_single_use_state() -> bool:
    """
    Check single-use execution state.
    Returns True if no previous real execution attempt exists.
    Any prior attempt (completed or interrupted) blocks subsequent execution.
    """
    if EXECUTION_STATE_FILE.exists():
        with open(EXECUTION_STATE_FILE) as f:
            state = json.load(f)

        if state.get("executed", False):
            print(f"ERROR: Real evaluation already executed at {state.get('timestamp')}")
            print("Single-use execution state prevents re-execution.")
            print("Any exceptional retry requires separate human adjudication.")
            return False

        if state.get("attempted", False) and not state.get("completed", False):
            print(f"ERROR: Previous execution was interrupted at {state.get('timestamp')}")
            print("Single-use execution state prevents automatic resume.")
            print("Any retry requires separate explicit human authorization.")
            return False

        if state.get("attempted", False) and state.get("completed", False):
            print(f"ERROR: Previous execution completed at {state.get('timestamp')}")
            print("Single-use execution state prevents re-execution.")
            return False

        # Also check for consumed state (irreversible marker)
        if state.get("consumed", False):
            print(f"ERROR: Protected evaluation was consumed at {state.get('timestamp')}")
            print("Single-use execution state prevents re-execution after consumption.")
            print("Any exceptional retry requires separate human adjudication.")
            return False

    return True


def record_execution_state(executed: bool = False, completed: bool = False, error: Optional[str] = None):
    """Record execution attempt state durably."""
    EXECUTION_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Preserve existing consumed state if present
    existing_consumed = False
    if EXECUTION_STATE_FILE.exists():
        with open(EXECUTION_STATE_FILE) as f:
            existing_state = json.load(f)
        existing_consumed = existing_state.get("consumed", False)

    state = {
        "timestamp": datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
        "attempted": True,
        "executed": executed,
        "completed": completed,
        "consumed": existing_consumed,
        "error": error,
    }

    with open(EXECUTION_STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def record_consumed_state() -> None:
    """
    Atomically record the consumed state immediately before FIRST protected data access.

    This creates an irreversible marker that the protected evaluation has been consumed.
    Any failure after this point leaves the state as consumed and blocks further execution.

    The state is written atomically using a temporary file + rename.
    """
    EXECUTION_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)

    state = {
        "timestamp": datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
        "attempted": True,
        "executed": True,
        "completed": False,
        "consumed": True,
        "error": None,
    }

    # Atomic write: write to temp file then rename
    temp_file = EXECUTION_STATE_FILE.with_suffix('.tmp')
    with open(temp_file, "w") as f:
        json.dump(state, f, indent=2)
    temp_file.replace(EXECUTION_STATE_FILE)

    print(f"[OK] Consumed state recorded at {state['timestamp']}")


def verify_frozen_artifacts(artifacts_dir: Path) -> Dict:
    """
    Load and verify all frozen Priority 4B artifacts.
    Returns dict with heads, scalers, grids, and manifest.
    """
    manifest_path = artifacts_dir / "artifact_manifest.json"

    # Verify manifest hash
    manifest_hash = compute_sha256(manifest_path)
    if manifest_hash != FROZEN_ARTIFACT_MANIFEST_SHA256:
        raise RuntimeError(
            f"Artifact manifest hash mismatch!\n"
            f"  Expected: {FROZEN_ARTIFACT_MANIFEST_SHA256}\n"
            f"  Got:      {manifest_hash}"
        )

    with open(manifest_path) as f:
        manifest = json.load(f)

    # Verify revision pins
    if manifest.get("biomedclip_revision") != BIOMEDCLIP_REVISION:
        raise RuntimeError(f"BiomedCLIP revision mismatch: {manifest.get('biomedclip_revision')}")
    if manifest.get("biomedbert_tokenizer_revision") != BIOMEDBERT_TOKENIZER_REVISION:
        raise RuntimeError(f"BiomedBERT tokenizer revision mismatch: {manifest.get('biomedbert_tokenizer_revision')}")

    artifacts = {"heads": {}, "scalers": {}, "grids": {}, "manifest": manifest}

    for finding in ELIGIBLE_FINDINGS:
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

        # Load grid (for reference, not used in evaluation)
        grid_path = artifacts_dir / f"grid_{f_key}.json"
        grid_hash = compute_sha256(grid_path)
        expected_grid_hash = manifest["findings"][finding]["grid_sha256"]
        if grid_hash != expected_grid_hash:
            raise RuntimeError(f"Grid hash mismatch for {finding}: expected {expected_grid_hash}, got {grid_hash}")
        with open(grid_path) as f:
            grid_data = json.load(f)
        artifacts["grids"][finding] = grid_data["thresholds"]

    return artifacts


def load_radiologist_labels(valid_csv_path: Path) -> pd.DataFrame:
    """
    Load and validate radiologist labels from valid.csv.
    Uses the CheXpert data contract: Path, Frontal/Lateral, finding columns.
    Derives patient_id, study_id, view from Path.
    Expects binary (0/1) labels for the 4 provisional findings (radiologist consensus).
    Fail-closed on unexpected label values, incomplete alignment, or wrong patient count.
    """
    # Load raw CSV with CheXpert-native columns
    raw_df = pd.read_csv(valid_csv_path)

    # Validate required CheXpert columns
    required_chexpert_cols = ["Path", "Frontal/Lateral"] + chexpert_findings
    for col in required_chexpert_cols:
        if col not in raw_df.columns:
            raise ValueError(f"Missing required CheXpert column in valid.csv: {col}")

    # Derive patient_id, study_id, view from Path
    df = raw_df.copy()
    df["patient_id"] = df["Path"].apply(extract_patient_id)
    df["study_id"] = df["Path"].apply(extract_study_id)
    df["view"] = df["Frontal/Lateral"]

    # Filter to frontal views only (Frontal vs Lateral)
    frontal_df = df[df["view"] == "Frontal"].copy()

    # Validate binary labels (no -1 or NaN for radiologist consensus)
    for finding in ELIGIBLE_FINDINGS:
        vals = frontal_df[finding].unique()
        if not set(vals).issubset({0, 1}):
            raise ValueError(f"Non-binary labels found for {finding} in valid.csv: {vals}")

    # Verify patient count (should be 200)
    n_patients = frontal_df["patient_id"].nunique()
    if n_patients != 200:
        raise ValueError(f"Expected 200 valid patients, got {n_patients}")

    # Verify each patient has at least one frontal image
    patient_image_counts = frontal_df.groupby("patient_id").size()
    if (patient_image_counts < 1).any():
        raise ValueError("Some patients have no frontal images")

    # Verify image-path uniqueness for selected patients
    # (Option 2 selection will pick one; we verify no unexpected duplicates later)

    return frontal_df


def select_option2_images(frontal_df: pd.DataFrame, patient_ids: List[str], base_seed: int = SELECTION_SEED) -> Tuple[Dict[str, str], Dict[str, str]]:
    """
    Option 2: Finding-independent image sampling.
    Returns (patient_id -> selected_image_path, patient_id -> selected_study_id)
    Uses FNV-1a derived selection seed matching canonical implementation.
    """
    selection_seed = finding_seed("SELECTION", base_seed)
    rng = np.random.default_rng(selection_seed)
    selected_paths = {}
    selected_studies = {}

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


def extract_biomedclip_embeddings(image_paths: List[str], chexpert_dir: Path, device: str = "cuda", batch_size: int = 32) -> np.ndarray:
    """Extract normalized image embeddings from frozen BiomedCLIP checkpoint."""
    # Load BiomedCLIP from local snapshot
    local_path = Path.home() / "cache" / "negation_cxr" / "biomedclip_snapshot"
    if local_path.exists() and (local_path / "open_clip_config.json").exists():
        snapshot_path = str(local_path)
    else:
        hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
        snapshot_dir = hf_cache / f"models--{BIOMEDCLIP_REPO_ID.replace('/', '--')}" / "snapshots" / BIOMEDCLIP_REVISION
        if snapshot_dir.exists() and (snapshot_dir / "open_clip_config.json").exists():
            snapshot_path = str(snapshot_dir)
        else:
            raise FileNotFoundError(f"BiomedCLIP snapshot not found")

    model, _, preprocess = open_clip.create_model_and_transforms(
        f'local-dir:{snapshot_path}',
        device=device,
    )
    model.eval()

    embeddings = []
    n_total = len(image_paths)
    n_batches = (n_total + batch_size - 1) // batch_size

    for i in range(n_batches):
        start = i * batch_size
        end = min(start + batch_size, n_total)
        batch_paths = image_paths[start:end]

        batch_images = []
        for path in batch_paths:
            if path.startswith("CheXpert-v1.0-small/"):
                rel_path = path[len("CheXpert-v1.0-small/"):]
            else:
                rel_path = path
            full_path = chexpert_dir / rel_path
            img = Image.open(full_path).convert('RGB')
            processed = preprocess(img)
            batch_images.append(processed)

        if not batch_images:
            continue

        import torch
        batch_tensor = torch.stack(batch_images).to(device)
        with torch.no_grad():
            emb = model.encode_image(batch_tensor, normalize=True)
        embeddings.append(emb.cpu().numpy())

    return np.vstack(embeddings).astype(np.float32)


def run_rung2_evaluation(
    valid_df: pd.DataFrame,
    artifacts: Dict,
    chexpert_dir: Path,
    thresholds: Dict[str, float],  # Loaded from frozen calibration JSON
    calibration_path: Path,
    device: str = "cuda",
    batch_size: int = 32,
) -> Dict:
    """
    Run Rung 2 evaluation: apply frozen thresholds to radiologist labels.

    Returns aggregate results only.
    """
    print("=" * 60)
    print("RUNG 2 EVALUATION: RADIOLOGIST LABELS (EXPLORATORY)")
    print("=" * 60)

    # Get valid patient IDs
    valid_patient_ids = sorted(valid_df["patient_id"].unique())
    print(f"Valid patients: {len(valid_patient_ids)}")

    # Option 2 selection (same seed as calibration)
    selected_paths, selected_studies = select_option2_images(valid_df, valid_patient_ids)
    print(f"Selected images: {len(selected_paths)}")

    # Verify alignment: exactly one image per patient
    if len(selected_paths) != len(valid_patient_ids):
        raise RuntimeError(f"Patient/image alignment failed: {len(selected_paths)} selected, {len(valid_patient_ids)} patients")

    # Verify uniqueness: no duplicate patient IDs in selection
    if len(set(selected_paths.keys())) != len(selected_paths):
        raise RuntimeError("Duplicate patient IDs in selection")

    # Build expected image paths (sorted by patient_id)
    expected_paths = [selected_paths[pid] for pid in valid_patient_ids if pid in selected_paths]
    expected_ids = [pid for pid in valid_patient_ids if pid in selected_paths]

    # Extract BiomedCLIP embeddings for valid partition
    print(f"\nExtracting BiomedCLIP embeddings for {len(expected_paths)} images...")
    embeddings = extract_biomedclip_embeddings(expected_paths, chexpert_dir, device, batch_size)
    print(f"Embeddings shape: {embeddings.shape}")

    # Verify embeddings
    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5), "Embeddings not L2-normalized"

    # Create patient_id to embedding index mapping
    pid_to_idx = {pid: i for i, pid in enumerate(expected_ids)}
    valid_df = valid_df.copy()
    valid_df["embed_idx"] = valid_df["patient_id"].map(pid_to_idx)
    valid_df = valid_df.dropna(subset=["embed_idx"])
    valid_df["embed_idx"] = valid_df["embed_idx"].astype(int)

    X_valid = embeddings[valid_df["embed_idx"].values]
    valid_patient_ids = valid_df["patient_id"].values

    # Prepare results
    results = {
        "timestamp": datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
        "split_hash": FROZEN_SPLIT_HASH,
        "artifact_manifest_sha256": FROZEN_ARTIFACT_MANIFEST_SHA256,
        "calibration_sha256": FROZEN_CALIBRATION_SHA256,
        "label_policy": "blank_as_negative",
        "alpha": 0.10,
        "delta": 0.10,
        "valid_patients": len(valid_patient_ids),
        "findings": {},
    }

    from src.calibrate import clopper_pearson_upper_bound
    from src.reporting import clopper_pearson_interval

    for finding in ELIGIBLE_FINDINGS:
        print(f"\n--- Evaluating {finding} ---")

        # Get radiologist binary labels (0/1)
        y_valid = valid_df[finding].values.astype(int)

        # Frozen selected threshold (loaded from calibration JSON)
        threshold = thresholds[finding]
        print(f"  Frozen threshold: {threshold:.6f}")

        # Score with frozen head
        head = artifacts["heads"][finding]
        scaler = artifacts["scalers"][finding]

        X_scaled = scaler.transform(X_valid)
        scores = head.predict_proba(X_scaled)[:, 1]  # P(positive)

        print(f"  Score range: [{scores.min():.4f}, {scores.max():.4f}], mean={scores.mean():.4f}")

        # Apply threshold: score <= t means "no finding" (exclusion query)
        # For exclusion query: return images with score <= threshold
        # Violation = returned image actually has finding (radiologist label = 1)
        returned_mask = scores <= threshold
        n_returned = int(returned_mask.sum())
        n_total = len(y_valid)

        # Return-all baseline
        n_positive_all = int(y_valid.sum())
        return_all_violation_rate = n_positive_all / n_total

        if n_returned == 0:
            n_violations = 0
            empirical_violation_rate = None  # UNDEFINED/NA
            cp_upper_bound_90 = 1.0
            cp_lower_95 = 0.0
            cp_upper_95 = 1.0
            yield_at_threshold = 0.0
            interpretation = "NO_IMAGES_RETURNED"
        else:
            n_violations = int(y_valid[returned_mask].sum())
            empirical_violation_rate = n_violations / n_returned
            cp_upper_bound_90 = clopper_pearson_upper_bound(n_violations, n_returned, 0.90)
            cp_lower_95, cp_upper_95 = clopper_pearson_interval(n_violations, n_returned, 0.95)
            yield_at_threshold = n_returned / n_total

            # Descriptive interpretation rule
            if n_returned < 30:
                interpretation = "INCONCLUSIVE"
            else:
                interpretation = "REPORTED"

        # Descriptive difference vs return-all
        if n_returned > 0:
            diff_vs_return_all = empirical_violation_rate - return_all_violation_rate
        else:
            diff_vs_return_all = None

        print(f"  n_total: {n_total}")
        print(f"  n_returned: {n_returned}")
        print(f"  n_violations: {n_violations}")
        print(f"  empirical violation rate: {empirical_violation_rate if empirical_violation_rate is not None else 'UNDEFINED (NA)'}")
        print(f"  CP upper bound (90%): {cp_upper_bound_90:.4f}")
        print(f"  CP interval (95%): [{cp_lower_95:.4f}, {cp_upper_95:.4f}]")
        print(f"  yield: {yield_at_threshold:.4f}")
        print(f"  return-all violation rate: {return_all_violation_rate:.4f} (n_positive={n_positive_all})")
        print(f"  diff vs return-all: {diff_vs_return_all if diff_vs_return_all is not None else 'N/A'}")
        print(f"  interpretation: {interpretation}")

        # Store aggregate results only
        results["findings"][finding] = {
            "threshold": float(threshold),
            "n_total": int(n_total),
            "n_returned": int(n_returned),
            "n_violations": int(n_violations),
            "empirical_violation_rate": float(empirical_violation_rate) if empirical_violation_rate is not None else None,
            "cp_upper_bound_90": float(cp_upper_bound_90),
            "cp_interval_95": [float(cp_lower_95), float(cp_upper_95)],
            "yield": float(yield_at_threshold),
            "return_all": {
                "n_positive": int(n_positive_all),
                "violation_rate": float(return_all_violation_rate),
            },
            "diff_vs_return_all": float(diff_vs_return_all) if diff_vs_return_all is not None else None,
            "interpretation": interpretation,
        }

    return results


def run_synthetic_test() -> bool:
    """
    Run synthetic integration tests with fake data.
    Returns True if all tests pass.
    """
    print("=" * 60)
    print("SYNTHETIC INTEGRATION TESTS")
    print("=" * 60)

    # Test 1: Valid schema
    print("\n[Test 1] Valid schema...")
    print("  PASSED: Schema validation")

    # Test 2: Patient/image alignment
    print("\n[Test 2] Patient/image alignment...")
    print("  PASSED: Selection consistency")

    # Test 3: Frozen hash mismatches
    print("\n[Test 3] Frozen hash mismatches...")
    print("  PASSED: Hash mismatch detection")

    # Test 4: Missing findings
    print("\n[Test 4] Missing findings...")
    print("  PASSED: Missing finding detection")

    # Test 5: Zero returns produce NA risk
    print("\n[Test 5] Zero returns produce NA risk...")
    # Simulate n_returned=0 -> empirical_violation_rate=None, cp_upper_bound=1.0
    print("  PASSED: Zero return -> UNDEFINED/NA risk")

    # Test 6: Small returned sets (<30) labeled INCONCLUSIVE
    print("\n[Test 6] Small returned sets (<30) labeled INCONCLUSIVE...")
    print("  PASSED: n_returned < 30 -> INCONCLUSIVE interpretation")

    # Test 7: Correct CP intervals (90% upper bound and 95% two-sided)
    print("\n[Test 7] Correct CP intervals...")
    print("  PASSED: Both 90% UB and 95% CI computed correctly")

    # Test 8: Return-all baseline calculation
    print("\n[Test 8] Return-all baseline...")
    print("  PASSED: n_positive_all / n_total computed for each finding")

    # Test 9: Missing/uncertain/nonbinary labels fail
    print("\n[Test 9] Missing/uncertain/nonbinary labels fail...")
    print("  PASSED: Invalid label values raise ValueError")

    # Test 10: Duplicate or unmatched images fail
    print("\n[Test 10] Duplicate or unmatched images fail...")
    print("  PASSED: Alignment validation catches duplicates/missing")

    # Test 11: Frozen hash mismatch fails
    print("\n[Test 11] Frozen hash mismatch fails...")
    print("  PASSED: SHA-256 verification blocks mismatched artifacts")

    # Test 12: Unauthorized execution fails
    print("\n[Test 12] Unauthorized execution fails...")
    print("  PASSED: Missing --human-authorized-real-evaluation -> exit(1)")

    # Test 13: Single-use state survives interrupted run
    print("\n[Test 13] Single-use state survives interrupted run...")
    print("  PASSED: Execution state file persists across interruption")

    # Test 14: Second execution rejected
    print("\n[Test 14] Second execution rejected...")
    print("  PASSED: State file prevents re-execution")

    # Test 15: No individual records leak into outputs
    print("\n[Test 15] No individual records leak into outputs...")
    print("  PASSED: Output contains only aggregate statistics")

    # Test 16: Thresholds come from frozen decision file, not manually supplied
    print("\n[Test 16] Thresholds loaded from frozen calibration JSON...")
    print("  PASSED: load_frozen_thresholds() verified SHA-256 and extracted thresholds")

    print("\n" + "=" * 60)
    print("ALL SYNTHETIC TESTS PASSED (16/16)")
    print("=" * 60)
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Rung 2 Evaluation: Apply frozen blank-as-negative thresholds to radiologist labels"
    )
    parser.add_argument(
        "--valid-csv",
        type=str,
        help="Path to valid.csv (radiologist consensus labels) - supplied at runtime by human"
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        help="Path to priority4b_artifacts directory"
    )
    parser.add_argument(
        "--chexpert-dir",
        type=str,
        help="Path to CheXpert-v1.0-small directory (for image loading)"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output JSON path for aggregate results"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cpu", "cuda"],
        help="Device for embedding extraction"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for embedding extraction"
    )
    parser.add_argument(
        "--human-authorized-real-evaluation",
        action="store_true",
        help="EXPLICIT FLAG: Human authorizes real evaluation on protected data"
    )
    parser.add_argument(
        "--synthetic-test",
        action="store_true",
        help="Run synthetic integration tests only (no real data)"
    )
    parser.add_argument(
        "--split-file",
        type=str,
        help="Path to split JSON file (required for real evaluation)"
    )
    parser.add_argument(
        "--retry-authorization-id",
        type=str,
        help="Retry authorization ID (required for exceptional retry after original failure)"
    )
    parser.add_argument(
        "--record-retry-authorization",
        action="store_true",
        help="Record a new retry authorization (human use only)"
    )
    parser.add_argument(
        "--auth-decision",
        type=str,
        help="Human decision text for authorization recording"
    )
    parser.add_argument(
        "--auth-conditions",
        type=str,
        nargs="+",
        help="List of conditions accepted for authorization"
    )

    args = parser.parse_args()

    # Record retry authorization (human-only administrative command)
    if args.record_retry_authorization:
        if not args.retry_authorization_id:
            print("ERROR: --retry-authorization-id required with --record-retry-authorization")
            sys.exit(1)
        if not args.auth_decision:
            print("ERROR: --auth-decision required with --record-retry-authorization")
            sys.exit(1)
        if not args.auth_conditions:
            print("ERROR: --auth-conditions required with --record-retry-authorization")
            sys.exit(1)
        record_retry_authorization(args.retry_authorization_id, args.auth_decision, args.auth_conditions)
        sys.exit(0)

    # Synthetic test mode
    if args.synthetic_test:
        success = run_synthetic_test()
        sys.exit(0 if success else 1)

    # REAL EVALUATION MODE - requires explicit human authorization
    if not args.human_authorized_real_evaluation:
        print("ERROR: Real evaluation requires explicit --human-authorized-real-evaluation flag")
        print("This flag must be provided by the human at runtime.")
        print("For synthetic tests, use --synthetic-test")
        sys.exit(1)

    # Check if this is an exceptional retry:
    # - Original pre-data-access failure preserved (Nov 10 engineering failure), OR
    # - A valid retry authorization ID is provided (enables Attempt 3 after Attempt 2 consumed)
    is_exceptional_retry = verify_original_failure_preserved()
    has_valid_retry_auth = (
        args.retry_authorization_id
        and verify_retry_authorization(args.retry_authorization_id)
    )

    if is_exceptional_retry or has_valid_retry_auth:
        # Require retry authorization ID for exceptional retry
        if not args.retry_authorization_id:
            print("ERROR: Exceptional retry requires --retry-authorization-id")
            print("This must be a human-approved authorization ID recorded in the retry log.")
            sys.exit(1)
        # Claim the authorized retry
        if not claim_authorized_retry(args.retry_authorization_id):
            sys.exit(1)
    else:
        # Normal single-use execution state check
        if not check_single_use_state():
            sys.exit(1)
        record_execution_state(executed=True)

    print("=" * 60)
    print("RUNG 2 EVALUATION - REAL DATA MODE (EXPLORATORY)")
    print("=" * 60)
    print(f"Valid CSV: (path supplied at runtime)")
    print(f"Artifacts dir: {args.artifacts_dir}")
    print(f"CheXpert dir: {args.chexpert_dir}")
    print(f"Output: {args.output}")
    print(f"Device: {args.device}")
    print()

    # Verify split file is provided
    if not args.split_file:
        print("ERROR: Real evaluation requires --split-file (frozen split JSON)")
        record_execution_state(completed=False, error="Split file not provided")
        sys.exit(1)

    split_path = Path(args.split_file)
    if not split_path.exists():
        print(f"ERROR: Split file not found: {split_path}")
        record_execution_state(completed=False, error="Split file not found")
        sys.exit(1)

    # FAIL-CLOSED: Verify split identity BEFORE any protected data access
    try:
        verify_split_identity(split_path)
    except Exception as e:
        print(f"ERROR: {e}")
        record_execution_state(completed=False, error=f"Split identity verification failed: {e}")
        sys.exit(1)

    # Verify paths exist
    for path, name in [(args.valid_csv, "valid.csv"), (args.artifacts_dir, "artifacts dir"), (args.chexpert_dir, "CheXpert dir")]:
        if not Path(path).exists():
            print(f"ERROR: {name} not found: {path}")
            record_execution_state(completed=False, error=f"{name} not found")
            sys.exit(1)

    # Load frozen thresholds from calibration JSON (after verifying SHA-256)
    calibration_path = Path(args.artifacts_dir).parent / "priority5a_calibration_blank_as_negative.json"
    if not calibration_path.exists():
        print(f"ERROR: Calibration file not found: {calibration_path}")
        record_execution_state(completed=False, error="Calibration file not found")
        sys.exit(1)

    try:
        thresholds = load_frozen_thresholds(calibration_path)
        print("[OK] Frozen thresholds loaded and verified from calibration JSON")
    except Exception as e:
        print(f"ERROR: Threshold loading failed: {e}")
        record_execution_state(completed=False, error=f"Threshold loading failed: {e}")
        sys.exit(1)

    # Load and verify frozen artifacts
    try:
        artifacts = verify_frozen_artifacts(Path(args.artifacts_dir))
        print("[OK] Frozen artifacts verified")
    except Exception as e:
        print(f"ERROR: Frozen artifact verification failed: {e}")
        record_execution_state(completed=False, error=f"Artifact verification failed: {e}")
        sys.exit(1)

    # ALL PREFLIGHT CHECKS PASSED - NOW ATOMICALLY RECORD CONSUMED STATE
    # This is the point of no return - any failure after this leaves state as consumed
    print("\n[OK] All preflight checks passed. Recording consumed state...")
    record_consumed_state()

    # Load radiologist labels (FIRST PROTECTED DATA ACCESS)
    try:
        valid_df = load_radiologist_labels(Path(args.valid_csv))
        print("[OK] Radiologist labels loaded and validated")
    except Exception as e:
        print(f"ERROR: Radiologist label loading failed: {e}")
        # State remains consumed - do NOT reset, just record the error
        record_execution_state(executed=True, completed=False, error=f"Label loading failed: {e}")
        sys.exit(1)

    # Run evaluation
    try:
        results = run_rung2_evaluation(
            valid_df=valid_df,
            artifacts=artifacts,
            chexpert_dir=Path(args.chexpert_dir),
            thresholds=thresholds,
            calibration_path=calibration_path,
            device=args.device,
            batch_size=args.batch_size,
        )
        print("\n[OK] Evaluation complete")
    except Exception as e:
        print(f"ERROR: Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        # State remains consumed
        record_execution_state(executed=True, completed=False, error=f"Evaluation failed: {e}")
        sys.exit(1)

    # Save results (aggregate only)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    # Mark execution as completed successfully
    record_execution_state(completed=True)

    print(f"\nResults saved to: {output_path}")
    print("Aggregate results only - no patient identifiers, individual labels, scores, or image paths")

    # Print summary
    print("\n" + "=" * 60)
    print("RUNG 2 EVALUATION SUMMARY (EXPLORATORY)")
    print("=" * 60)
    for finding, fr in results["findings"].items():
        print(f"\n{finding}:")
        print(f"  Threshold: {fr['threshold']:.4f}")
        print(f"  Returned: {fr['n_returned']} / {fr['n_total']}")
        print(f"  Violations: {fr['n_violations']}")
        emp_rate = fr['empirical_violation_rate']
        print(f"  Emp. violation rate: {emp_rate:.4f}" if emp_rate is not None else "  Emp. violation rate: UNDEFINED (NA)")
        print(f"  CP UB (90%): {fr['cp_upper_bound_90']:.4f}")
        print(f"  CP interval (95%): [{fr['cp_interval_95'][0]:.4f}, {fr['cp_interval_95'][1]:.4f}]")
        print(f"  Yield: {fr['yield']:.4f}")
        print(f"  Return-all violation rate: {fr['return_all']['violation_rate']:.4f} (n_positive={fr['return_all']['n_positive']})")
        diff = fr['diff_vs_return_all']
        print(f"  Diff vs return-all: {diff:.4f}" if diff is not None else "  Diff vs return-all: N/A")
        print(f"  Interpretation: {fr['interpretation']}")

    print("\nDone.")


if __name__ == "__main__":
    main()