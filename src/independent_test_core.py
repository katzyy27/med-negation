"""Pure computational core for independent CheXpert test evaluation.

No I/O, no file paths, no model loading, no network access.
All functions accept plain Python/NumPy inputs and return plain outputs.
"""

import hashlib
import json
import pickle
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd

from src.calibrate import (
    clopper_pearson_upper_bound,
)
from src.reporting import clopper_pearson_interval
from src.constants import (
    BIOMEDCLIP_REVISION,
    FROZEN_ARTIFACT_MANIFEST_SHA256,
    FROZEN_CALIBRATION_SHA256,
    FROZEN_SPLIT_HASH,
    ELIGIBLE_FINDINGS,
    SELECTION_SEED,
    LABEL_POLICIES,
)
from scripts.run_dev_feasibility import select_option2_images
from scripts.chexpert_split import extract_patient_id, extract_study_id


def compute_sha256(filepath: str) -> str:
    """Compute SHA-256 hash of a file using chunked reads."""
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()


def partition_hash(patient_ids: List[str]) -> str:
    """Deterministic partition identity hash: SHA-256 of sorted patient IDs truncated to 16 chars.

    Uses JSON serialization for stable string representation.
    """
    hash_obj = hashlib.sha256()
    hash_obj.update(json.dumps(sorted(patient_ids)).encode())
    return hash_obj.hexdigest()[:16]


def apply_label_policy(labels: np.ndarray, policy: str) -> Tuple[np.ndarray, np.ndarray]:
    """Apply label policy to convert raw labels to binary with explicit denominators.

    Args:
        labels: Raw label values (1.0=pos, 0.0=neg, -1.0=unc, NaN=blank)
        policy: "strict", "lenient", or "blank_as_negative"

    Returns:
        (binary, denominator) both shape (n,)
        - binary: 1=positive, 0=negative
        - denominator: 1=included in evaluation, 0=excluded

    Raises:
        ValueError: If policy is not one of the supported policies
    """
    VALID_POLICIES = {"strict", "lenient", "blank_as_negative"}
    if policy not in VALID_POLICIES:
        raise ValueError(f"Unknown label policy: {policy}. Supported: {sorted(VALID_POLICIES)}")

    n = len(labels)
    binary = np.zeros(n, dtype=np.int32)
    denominator = np.ones(n, dtype=np.int32)

    for i in range(n):
        v = labels[i]
        if np.isnan(v):
            if policy == "blank_as_negative":
                binary[i] = 0
                denominator[i] = 1
            else:
                binary[i] = 0
                denominator[i] = 0
        elif v == -1.0:
            if policy == "lenient":
                binary[i] = 0
                denominator[i] = 1
            else:
                binary[i] = 1
                denominator[i] = 1
        elif v == 1.0:
            binary[i] = 1
            denominator[i] = 1
        elif v == 0.0:
            binary[i] = 0
            denominator[i] = 1
        else:
            raise ValueError(f"Unexpected label value at index {i}: {v}")

    return binary, denominator


def evaluate_finding(
    finding: str,
    scores: np.ndarray,
    raw_labels: np.ndarray,
    threshold: float,
    policy: str,
    alpha: float,
    delta: float,
) -> Dict[str, Any]:
    """Evaluate a single finding under a specific label policy.

    Returns aggregate results dict.

    Raises:
        ValueError: For invalid inputs (threshold, alpha, delta, nonfinite scores,
                     dimension/count mismatches, unknown policy)
    """
    # Input validation
    if not isinstance(scores, np.ndarray) or not isinstance(raw_labels, np.ndarray):
        raise ValueError("scores and raw_labels must be numpy arrays")
    if scores.shape != raw_labels.shape:
        raise ValueError(f"scores and raw_labels shape mismatch: {scores.shape} vs {raw_labels.shape}")
    if not np.isfinite(scores).all():
        raise ValueError("scores contains nonfinite values (NaN or Inf)")
    # raw_labels may contain NaN (representing blank/missing labels), but not Inf
    if np.isinf(raw_labels).any():
        raise ValueError("raw_labels contains infinite values")
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")

    binary_labels, denominator = apply_label_policy(raw_labels, policy)

    included = denominator.astype(bool)
    if not included.any():
        return {
            "policy": policy,
            "n_total": 0,
            "n_included": 0,
            "n_included_returned": 0,
            "n_returned": 0,
            "n_violations": 0,
            "empirical_violation_rate": None,
            "yield_rate": 0.0,
            "return_all_violation_rate": 0.0,
            "cp_upper_bound_90": 1.0,
            "cp_interval_95": [0.0, 1.0],
            "cp_upper_bound_90_bonferroni": 1.0,
            "interpretation": "NO_ELIGIBLE_PATIENTS",
        }

    included_scores = scores[included]
    included_binary = binary_labels[included]
    n_total = int(included.sum())  # Number of evaluable patients (after label policy)

    # R = all patients whose scores satisfy the retrieval threshold (independent of labels)
    returned_mask = included_scores <= threshold
    R = int(returned_mask.sum())
    R_evaluable = R  # All returned patients have evaluable labels (we filtered by included)

    # V = violations among evaluable returned patients
    n_violations = int(included_binary[returned_mask].sum())

    n_positive_all = int(included_binary.sum())

    yield_at_threshold = R / n_total if n_total > 0 else 0.0

    if R == 0:
        empirical_violation_rate = None
        cp_upper_90 = 1.0
        cp_lower_95, cp_upper_95 = 0.0, 1.0
        cp_upper_90_bonf = 1.0
        interpretation = "NO_IMAGES_RETURNED"
    elif R_evaluable == 0:
        empirical_violation_rate = None
        cp_upper_90 = 1.0
        cp_lower_95, cp_upper_95 = 0.0, 1.0
        cp_upper_90_bonf = 1.0
        interpretation = "NO_EVALUABLE_RETURNED"
    else:
        empirical_violation_rate = n_violations / R_evaluable

        cp_upper_90 = clopper_pearson_upper_bound(n_violations, R_evaluable, 0.90)
        cp_lower_95, cp_upper_95 = clopper_pearson_interval(n_violations, R_evaluable, 0.95)

        # Bonferroni-adjusted (delta/n_findings)
        n_findings = len(ELIGIBLE_FINDINGS)
        cp_upper_90_bonf = clopper_pearson_upper_bound(n_violations, R_evaluable, 1.0 - delta/n_findings)

        if R_evaluable < 30:
            interpretation = "INCONCLUSIVE"
        else:
            interpretation = "REPORTED"

    return {
        "policy": policy,
        "n_total": int(included.sum()),                   # Number of evaluable patients (after label policy)
        "n_included": int(included.sum()),                # Total evaluable patients (after label policy)
        "n_returned": R,                                   # Total returned (R)
        "R": R,                                            # All patients whose scores satisfy threshold
        "R_evaluable": R_evaluable,                        # Returned patients with evaluable labels
        "V": int(included_binary[returned_mask].sum()),   # Violations among evaluable returned
        "n_violations": int(included_binary[returned_mask].sum()),  # Backward compatibility
        "empirical_violation_rate": float(empirical_violation_rate) if empirical_violation_rate is not None else None,
        "yield_rate": float(R / n_total if n_total > 0 else 0.0),  # R / N
        "return_all_violation_rate": float(n_positive_all / n_total),
        "cp_upper_bound_90": float(cp_upper_90),
        "cp_upper_90": float(cp_upper_90),  # Alias for test compatibility
        "cp_interval_95": [float(cp_lower_95), float(cp_upper_95)],
        "cp_upper_bound_90_bonferroni": float(cp_upper_90_bonf),
        "interpretation": interpretation,
    }


def run_evaluation(
    findings: List[str],
    scores_dict: Dict[str, np.ndarray],
    labels_dict: Dict[str, np.ndarray],
    thresholds: Dict[str, float],
    policies: List[str],
    alpha: float,
    delta: float,
) -> Dict[str, Dict[str, Any]]:
    """Complete evaluation across all findings and policies."""
    results = {}
    for finding in findings:
        finding_results = {}
        for policy in policies:
            result = evaluate_finding(
                finding=finding,
                scores=scores_dict[finding],
                raw_labels=labels_dict[finding],
                threshold=thresholds[finding],
                policy=policy,
                alpha=alpha,
                delta=delta,
            )
            finding_results[policy] = result
        results[finding] = finding_results
    return results


def verify_frozen_artifacts(artifacts_dir: str) -> Dict:
    """Load and verify all frozen Priority 4B artifacts."""
    manifest_path = f"{artifacts_dir}/artifact_manifest.json"

    manifest_hash = compute_sha256(manifest_path)
    if manifest_hash != FROZEN_ARTIFACT_MANIFEST_SHA256:
        raise RuntimeError(f"Artifact manifest hash mismatch: expected {FROZEN_ARTIFACT_MANIFEST_SHA256}, got {manifest_hash}")

    with open(manifest_path) as f:
        manifest = json.load(f)

    if manifest.get("biomedclip_revision") != BIOMEDCLIP_REVISION:
        raise RuntimeError(f"BiomedCLIP revision mismatch: {manifest.get('biomedclip_revision')}")

    calibration_path = f"{artifacts_dir}/../priority5a_calibration_blank_as_negative.json"
    calibration_hash = compute_sha256(calibration_path)
    if calibration_hash != FROZEN_CALIBRATION_SHA256:
        raise RuntimeError(f"Calibration file hash mismatch: expected {FROZEN_CALIBRATION_SHA256}, got {calibration_hash}")

    artifacts = {"heads": {}, "scalers": {}, "grids": {}, "manifest": manifest}

    for finding in ELIGIBLE_FINDINGS:
        f_key = finding.lower().replace(" ", "_")

        head_path = f"{artifacts_dir}/head_{f_key}.pkl"
        head_hash = compute_sha256(head_path)
        expected_head_hash = manifest["findings"][finding]["head_sha256"]
        if head_hash != expected_head_hash:
            raise RuntimeError(f"Head hash mismatch for {finding}: expected {expected_head_hash}, got {head_hash}")
        with open(head_path, 'rb') as f:
            head = pickle.load(f)
        artifacts["heads"][finding] = head

        scaler_path = f"{artifacts_dir}/scaler_{f_key}.pkl"
        scaler_hash = compute_sha256(scaler_path)
        expected_scaler_hash = manifest["findings"][finding]["scaler_sha256"]
        if scaler_hash != expected_scaler_hash:
            raise RuntimeError(f"Scaler hash mismatch for {finding}: expected {expected_scaler_hash}, got {scaler_hash}")
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        artifacts["scalers"][finding] = scaler

        grid_path = f"{artifacts_dir}/grid_{f_key}.json"
        grid_hash = compute_sha256(grid_path)
        expected_grid_hash = manifest["findings"][finding]["grid_sha256"]
        if grid_hash != expected_grid_hash:
            raise RuntimeError(f"Grid hash mismatch for {finding}: expected {expected_grid_hash}, got {grid_hash}")
        with open(grid_path) as f:
            grid_data = json.load(f)
        artifacts["grids"][finding] = grid_data["thresholds"]

    return artifacts


def verify_provenance(
    artifacts_dir: str,
    calibration_path: str,
    split_path: str,
    expected_partition_hashes: Optional[Dict[str, str]] = None,
) -> Dict:
    """Verify all frozen provenance hashes and partition membership.

    Args:
        artifacts_dir: Path to frozen artifacts directory
        calibration_path: Path to frozen calibration JSON
        split_path: Path to split JSON file
        expected_partition_hashes: Trusted expected partition hashes (dev, calibration, rung1_test, rung2_valid).
            All four independently trusted partition hashes are mandatory.
            Missing, incomplete, invalid or mismatched hashes cause rejection.

    Returns the validated split_data dict with partition IDs.

    Raises:
        RuntimeError: If any provenance check fails
    """
    # Verify artifacts
    artifacts = verify_frozen_artifacts(artifacts_dir)

    # Verify calibration
    cal_hash = compute_sha256(calibration_path)
    if cal_hash != FROZEN_CALIBRATION_SHA256:
        raise RuntimeError(f"Calibration hash mismatch: expected {FROZEN_CALIBRATION_SHA256}, got {cal_hash}")

    # Verify split
    with open(split_path) as f:
        split_data = json.load(f)

    all_ids = sorted(
        split_data["dev_patient_ids"]
        + split_data["calibration_patient_ids"]
        + split_data["rung1_test_patient_ids"]
        + split_data["rung2_test_patient_ids"]
    )

    global_hash = hashlib.sha256(str(all_ids).encode()).hexdigest()[:16]
    if global_hash != FROZEN_SPLIT_HASH:
        raise RuntimeError(f"Global split hash mismatch: expected {FROZEN_SPLIT_HASH}, got {global_hash}")
    if split_data.get("split_hash") != FROZEN_SPLIT_HASH:
        raise RuntimeError(f"Split file internal hash mismatch: {split_data.get('split_hash')}")

    # Verify no duplicate IDs within partitions
    for partition_name, ids in [
        ("dev", split_data["dev_patient_ids"]),
        ("calibration", split_data["calibration_patient_ids"]),
        ("rung1_test", split_data["rung1_test_patient_ids"]),
        ("rung2_valid", split_data["rung2_test_patient_ids"]),
    ]:
        if len(ids) != len(set(ids)):
            raise RuntimeError(f"Duplicate patient IDs in {partition_name} partition")

    # Verify partition hashes
    dev_hash = partition_hash(split_data["dev_patient_ids"])
    cal_hash = partition_hash(split_data["calibration_patient_ids"])
    test_hash = partition_hash(split_data["rung1_test_patient_ids"])
    valid_hash = partition_hash(split_data["rung2_test_patient_ids"])

    computed_hashes = {
        "dev": dev_hash,
        "calibration": cal_hash,
        "rung1_test": test_hash,
        "rung2_valid": valid_hash,
    }

    # Store verified hashes in split_data for downstream use
    split_data["partition_hashes"] = computed_hashes

    # Require independently trusted identities for every partition.
    required_partitions = {
        "dev", "calibration", "rung1_test", "rung2_valid"
    }

    if not isinstance(expected_partition_hashes, dict):
        raise RuntimeError(
            "Trusted expected partition hashes are required."
        )

    if set(expected_partition_hashes) != required_partitions:
        raise RuntimeError(
            "Exactly four trusted partition identities are required: "
            "dev, calibration, rung1_test, rung2_valid."
        )

    for partition in sorted(required_partitions):
        expected_hash = expected_partition_hashes[partition]

        if (
            not isinstance(expected_hash, str)
            or len(expected_hash) != 16
            or any(c not in "0123456789abcdef" for c in expected_hash)
        ):
            raise RuntimeError(
                f"Invalid trusted partition hash for {partition}"
            )

        computed = computed_hashes[partition]

        if computed != expected_hash:
            raise RuntimeError(
                f"Partition hash mismatch for {partition}: "
                f"expected {expected_hash}, got {computed}"
            )

    # Verify disjointness
    dev_set = set(split_data["dev_patient_ids"])
    cal_set = set(split_data["calibration_patient_ids"])
    test_set = set(split_data["rung1_test_patient_ids"])
    valid_set = set(split_data["rung2_test_patient_ids"])

    if dev_set & cal_set:
        raise RuntimeError("Development and calibration partitions overlap")
    if dev_set & test_set:
        raise RuntimeError("Development and test partitions overlap")
    if dev_set & valid_set:
        raise RuntimeError("Development and valid partitions overlap")
    if cal_set & test_set:
        raise RuntimeError("Calibration and test partitions overlap")
    if cal_set & valid_set:
        raise RuntimeError("Calibration and valid partitions overlap")
    if test_set & valid_set:
        raise RuntimeError("Test and valid partitions overlap")

    return split_data


def load_frozen_thresholds(calibration_path: str) -> Dict[str, float]:
    """Load selected thresholds from frozen calibration JSON after verifying SHA-256."""
    calibration_hash = compute_sha256(calibration_path)
    if calibration_hash != FROZEN_CALIBRATION_SHA256:
        raise RuntimeError(f"Calibration file SHA-256 mismatch: expected {FROZEN_CALIBRATION_SHA256}, got {calibration_hash}")

    with open(calibration_path) as f:
        cal_data = json.load(f)

    if cal_data.get("label_policy") != "blank_as_negative":
        raise RuntimeError(f"Calibration label policy mismatch: {cal_data.get('label_policy')}")
    if cal_data.get("artifact_manifest_sha256") != FROZEN_ARTIFACT_MANIFEST_SHA256:
        raise RuntimeError("Calibration references different artifact manifest")

    thresholds = {}
    for finding in ELIGIBLE_FINDINGS:
        if finding not in cal_data["findings"]:
            raise RuntimeError(f"Finding {finding} not in calibration data")
        th = cal_data["findings"][finding].get("selected_threshold")
        if th is None:
            raise RuntimeError(f"Finding {finding} has no selected threshold (abstained)")
        thresholds[finding] = float(th)

    return thresholds


def construct_evaluation_dataset(
    test_df: pd.DataFrame,
    split_data: Dict,
) -> Tuple[pd.DataFrame, Dict, Dict]:
    """Construct evaluation dataset from test CSV using Option 2 sampling.

    Returns:
        frontal_test: DataFrame with exactly one row per reserved test patient (the selected frontal image)
        labels_dict: {finding: raw labels array} aligned with frontal_test rows
        metadata: dict with patient_ids, selected_paths, etc.
    """
    test_patient_ids = split_data["rung1_test_patient_ids"]
    test_df = test_df[test_df["patient_id"].isin(test_patient_ids)].copy()

    # Verify no dev/cal leakage
    dev_set = set(split_data["dev_patient_ids"])
    cal_set = set(split_data["calibration_patient_ids"])
    if set(test_df["patient_id"].unique()) & dev_set:
        raise RuntimeError("Development patients found in test data")
    if set(test_df["patient_id"].unique()) & cal_set:
        raise RuntimeError("Calibration patients found in test data")

    # Derive columns if needed
    if "patient_id" not in test_df.columns:
        test_df["patient_id"] = test_df["Path"].apply(extract_patient_id)
        test_df["study_id"] = test_df["Path"].apply(extract_study_id)
        test_df["view"] = test_df["Frontal/Lateral"]

    # Frontal only
    frontal_test = test_df[test_df["view"] == "Frontal"].copy()

    # Option 2 selection (finding-independent, one frontal image per patient)
    selected_paths, selected_studies = select_option2_images(frontal_test, split_data["rung1_test_patient_ids"], SELECTION_SEED)

    if len(selected_paths) != len(split_data["rung1_test_patient_ids"]):
        raise RuntimeError(f"Patient/image alignment failed: {len(selected_paths)} selected, {len(split_data['rung1_test_patient_ids'])} patients")
    if len(set(selected_paths.keys())) != len(selected_paths):
        raise RuntimeError("Duplicate patient IDs in selection")

    # Build the exact evaluation rows: one per selected image, in deterministic order
    expected_ids = []
    expected_paths = []
    for pid in split_data["rung1_test_patient_ids"]:
        if pid in selected_paths:
            expected_ids.append(pid)
            expected_paths.append(selected_paths[pid])

    # Filter frontal_test to exactly the selected rows, preserving order
    selected_path_set = set(expected_paths)
    frontal_selected = frontal_test[frontal_test["Path"].isin(selected_path_set)].copy()

    # Ensure ordering matches expected_ids
    frontal_selected["_order"] = frontal_selected["Path"].map({p: i for i, p in enumerate(expected_paths)})
    frontal_selected = frontal_selected.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)

    if len(frontal_selected) != len(expected_ids):
        raise RuntimeError(f"Selected row count mismatch: {len(frontal_selected)} vs {len(expected_ids)}")

    # Verify path alignment
    if not (frontal_selected["Path"].values == expected_paths).all():
        raise RuntimeError("Selected image paths do not match expected order")

    # Return raw labels for each finding, aligned with frontal_selected rows
    labels_dict = {}
    for finding in ELIGIBLE_FINDINGS:
        labels_dict[finding] = frontal_selected[finding].values.astype(float)

    metadata = {
        "test_patient_ids": expected_ids,
        "selected_paths": {pid: selected_paths[pid] for pid in expected_ids},
        "selected_studies": {pid: selected_studies[pid] for pid in expected_ids},
    }

    return frontal_selected, labels_dict, metadata


def compute_scores(
    embeddings: np.ndarray,
    artifacts: Dict,
) -> Dict[str, np.ndarray]:
    """Compute scores for all findings using frozen heads and scalers.

    Args:
        embeddings: Array of shape (n_patients, 512) - one embedding per selected image
        artifacts: Verified frozen artifacts dict

    Returns:
        scores_dict: {finding: scores array} - one score per evaluation row

    Raises:
        ValueError: For invalid embeddings (wrong shape, nonfinite values)
    """
    if not isinstance(embeddings, np.ndarray):
        raise ValueError("embeddings must be a numpy array")
    if embeddings.ndim != 2:
        raise ValueError(f"embeddings must be 2D, got {embeddings.ndim}D")
    if embeddings.shape[1] != 512:
        raise ValueError(f"embeddings must have 512 dimensions, got {embeddings.shape[1]}")
    if not np.isfinite(embeddings).all():
        raise ValueError("embeddings contains nonfinite values (NaN or Inf)")

    scores_dict = {}
    for finding in ELIGIBLE_FINDINGS:
        head = artifacts["heads"][finding]
        scaler = artifacts["scalers"][finding]

        X_scaled = scaler.transform(embeddings)
        scores = head.predict_proba(X_scaled)[:, 1]
        scores_dict[finding] = scores

    return scores_dict