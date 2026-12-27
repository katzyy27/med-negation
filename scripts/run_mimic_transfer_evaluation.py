#!/usr/bin/env python3
"""MIMIC-CXR transfer evaluation runner (Protocol v0.4 Stage C).

Evaluates frozen CheXpert-trained presence heads and thresholds on MIMIC-CXR
embeddings. Supports synthetic testing and real evaluation with full
governance, authorization, manifest verification, and single-use controls.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.independent_test_core import compute_scores, verify_frozen_artifacts
from src.mimic_transfer_eval import (
    Decision,
    LabelPolicy,
    apply_option2_sampling,
    evaluate_all_findings,
    generate_synthetic_mimic_cohort,
    generate_synthetic_mimic_images,
    get_frozen_thresholds,
    select_option2_image,
    serialize_all_results,
    validate_subject_id,
)
from src.verification import (
    verify_artifact_manifest,
    verify_threshold_values,
)
from scripts.extract_biomedclip_mimic import (
    EXPECTED_BIOMEDCLIP_CONFIG_SHA256,
    EXPECTED_BIOMEDCLIP_WEIGHTS_SHA256,
    verify_extraction,
)

SYNTHETIC_DISCLAIMER = "SYNTHETIC TEST DATA — NOT MIMIC RESULTS — NOT SCIENTIFIC EVIDENCE"

# Default frozen artifact paths (real local CheXpert cache)
DEFAULT_ARTIFACTS_DIR = Path.home() / "cache" / "negation_cxr" / "chexpert" / "priority4b_artifacts"
ARTIFACT_MANIFEST_PATH = str(DEFAULT_ARTIFACTS_DIR / "artifact_manifest.json")
BLANK_AS_NEG_CAL_PATH = str(
    Path.home() / "cache" / "negation_cxr" / "chexpert" / "priority5a_calibration_blank_as_negative.json"
)
DEFAULT_AUTH_LOG_PATH = Path.home() / ".cache" / "negation_cxr" / "mimic_authorizations.jsonl"

# Frozen artifact hashes (from Phase 3)
EXPECTED_ARTIFACT_MANIFEST_SHA256 = "97b980bad69053ff8307e6e1f46dd0522225b825e0036e4140b0884f00d17836"
EXPECTED_BLANK_AS_NEG_CAL_SHA256 = "c97418b56e9619a04dc6aad1de07d76984051184bbd70fc602509cd5d56285f6"
EXPECTED_BIOMEDCLIP_REVISION = "9f341de24bfb00180f1b847274256e9b65a3a32e"
EXPECTED_BIOMEDBERT_TOKENIZER_REVISION = "d673b8835373c6fa116d6d8006b33d48734e305d"

# Prohibited Phase 3 Rung 2 authorization ID (Protocol v0.4 Sec 14)
FORBIDDEN_AUTHORIZATION_IDS = frozenset({"0416"})

# MIMIC schema expectations
MIMIC_SCHEMA_COLUMNS = {
    "required": ["subject_id", "study_id", "dicom_id", "ViewPosition"],
    "findings": [
        "Pleural Effusion",
        "Cardiomegaly",
        "Edema",
        "Atelectasis",
        "Consolidation",
        "Pneumonia",
        "Pneumothorax",
        "Pleural Other",
        "Fracture",
        "Support Devices",
        "No Finding",
    ],
}

FINDINGS = ["Pleural Effusion", "Cardiomegaly", "Edema"]
VALID_LABEL_VALUES = frozenset({-1.0, 0.0, 1.0})


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def compute_sha256(filepath: Path) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Atomically write JSON to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2))
    os.replace(tmp_path, path)


def find_protected_volume(expected_label: str = "MED_NEGATION_MIMIC_v1") -> Optional[dict]:
    """Find the protected VeraCrypt volume by label using findmnt/blkid."""
    try:
        result = subprocess.run(
            ["findmnt", "-J", "-o", "TARGET,SOURCE,FSTYPE,LABEL"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        data = json.loads(result.stdout)
        for fs in data.get("filesystems", []):
            if fs.get("label") == expected_label:
                return {
                    "target": fs["target"],
                    "source": fs["source"],
                    "fstype": fs["fstype"],
                    "label": fs.get("label", ""),
                }
    except (subprocess.CalledProcessError, json.JSONDecodeError, FileNotFoundError, subprocess.TimeoutExpired):
        pass

    for base in [Path("/mnt"), Path("/media")]:
        if base.exists():
            for mount_point in base.iterdir():
                if mount_point.is_mount():
                    try:
                        result = subprocess.run(
                            ["blkid", "-o", "value", "-s", "LABEL", str(mount_point)],
                            capture_output=True,
                            text=True,
                            timeout=5,
                        )
                        label = result.stdout.strip() if result.returncode == 0 else ""
                    except Exception:
                        label = ""
                    if label == expected_label:
                        return {
                            "target": str(mount_point),
                            "source": "unknown",
                            "fstype": "unknown",
                            "label": label,
                        }
    return None


def check_windows_ai_gateways() -> Tuple[bool, str]:
    """Check Windows host processes/ports for live AI gateways when running under WSL."""
    tasklist = shutil.which("tasklist.exe")
    if tasklist:
        try:
            res = subprocess.run([tasklist], capture_output=True, text=True, timeout=10)
            lower = res.stdout.lower()
            for proc in ("freellmapi", "omniroute", "claude"):
                if proc in lower:
                    return False, f"Windows AI/gateway process still running: {proc}"
        except Exception as exc:
            return False, f"Failed to inspect Windows processes: {exc}"

    netstat = shutil.which("netstat.exe")
    if netstat:
        try:
            res = subprocess.run([netstat, "-ano"], capture_output=True, text=True, timeout=10)
            for line in res.stdout.splitlines():
                if "LISTENING" in line and (":20128 " in line or ":31415 " in line):
                    return False, f"Windows gateway port still listening: {line.strip()}"
        except Exception as exc:
            return False, f"Failed to inspect Windows ports: {exc}"

    return True, "OK"


def validate_governance_checks(protected_root: Path) -> bool:
    """Validate governance and isolation requirements before real evaluation."""
    # 1. Check WSL AI / gateway processes
    result = subprocess.run(["ps", "aux"], capture_output=True, text=True)
    ps_lower = result.stdout.lower()
    for token in ("claude", "freellm", "omniroute"):
        if token in ps_lower:
            print(f"ERROR: AI/gateway service still running in WSL ({token}). Stop all AI services.", file=sys.stderr)
            return False

    # 2. Check Windows-side gateways (ports 20128/31415, FreeLLMAPI/omniroute)
    win_ok, win_msg = check_windows_ai_gateways()
    if not win_ok:
        print(f"ERROR: {win_msg}", file=sys.stderr)
        return False

    # 3. Check no background cron jobs
    result = subprocess.run(["crontab", "-l"], capture_output=True, text=True)
    if result.returncode == 0 and result.stdout.strip():
        print("ERROR: Background cron jobs detected. Stop all cron jobs.", file=sys.stderr)
        return False

    # 4. Check network isolation
    result = subprocess.run(["ping", "-c", "1", "-W", "2", "8.8.8.8"], capture_output=True, text=True)
    if result.returncode == 0:
        print("ERROR: Network is reachable. Disconnect network before evaluation.", file=sys.stderr)
        return False

    # 5. Check protected root exists and is writable
    if not protected_root.exists():
        print(f"ERROR: Protected root does not exist: {protected_root}", file=sys.stderr)
        return False
    if not protected_root.is_dir():
        print(f"ERROR: Protected root is not a directory: {protected_root}", file=sys.stderr)
        return False

    test_file = protected_root / ".governance_test"
    try:
        test_file.write_text("test")
        test_file.unlink()
    except (OSError, PermissionError) as exc:
        print(f"ERROR: Protected root not writable: {protected_root} ({exc})", file=sys.stderr)
        return False

    return True


def verify_authorization_id(
    authorization_id: str,
    auth_log_path: Path = DEFAULT_AUTH_LOG_PATH,
) -> Dict[str, Any]:
    """Verify authorization ID is non-empty, not forbidden (e.g. 0416), and recorded in log."""
    auth_id = (authorization_id or "").strip()
    if not auth_id:
        raise ValueError("Authorization ID cannot be empty")
    if auth_id in FORBIDDEN_AUTHORIZATION_IDS:
        raise ValueError(
            f"Authorization ID {auth_id!r} is forbidden by Protocol v0.4 Sec 14 (Phase 3 Rung 2 ID cannot be reused)"
        )
    if not auth_log_path.is_file():
        raise FileNotFoundError(
            f"Authorization log not found at {auth_log_path}. Record authorization via --record-retry-authorization first."
        )

    matched: Optional[Dict[str, Any]] = None
    for lineno, line in enumerate(auth_log_path.read_text().splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupt authorization log line {lineno} in {auth_log_path}: {exc}") from exc
        if str(rec.get("authorization_id", "")).strip() == auth_id:
            matched = rec

    if matched is None:
        raise ValueError(f"Authorization ID {auth_id!r} not found in {auth_log_path}")
    if not str(matched.get("decision", "")).strip() or not str(matched.get("timestamp", "")).strip():
        raise ValueError(f"Authorization record for {auth_id!r} is missing decision or timestamp")

    return matched


def parse_mimic_label_cell(raw_val: Any, finding: str, study_id: str) -> Optional[float]:
    """Parse a MIMIC CheXpert label cell; fail closed on any value outside {1, 0, -1, blank/NaN}."""
    if raw_val is None:
        return None
    if isinstance(raw_val, float) and np.isnan(raw_val):
        return None
    s = str(raw_val).strip()
    if s == "" or s.lower() == "nan":
        return None
    try:
        val = float(s)
    except ValueError as exc:
        raise ValueError(f"Unrecognized label value {raw_val!r} for {finding} in study_id={study_id}") from exc
    if val not in VALID_LABEL_VALUES:
        raise ValueError(
            f"Invalid label encoding {val} for {finding} in study_id={study_id} (allowed: -1, 0, 1, blank)"
        )
    return val


def load_mimic_metadata(mimic_root: Path, labels_csv: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """Load and validate MIMIC CheXpert report labels indexed strictly by study_id.

    Fails closed on missing columns, invalid subject_ids, duplicate study_ids,
    or unrecognized label encodings.
    """
    import pandas as pd

    if labels_csv is not None:
        csv_path = Path(labels_csv).resolve()
    else:
        candidates = [
            Path(mimic_root) / "mimic-cxr-2.0.0-chexpert.csv.gz",
            Path(mimic_root) / "mimic-cxr-2.0.0-chexpert.csv",
        ]
        csv_path = next((p for p in candidates if p.is_file()), candidates[0])

    if not csv_path.is_file():
        raise FileNotFoundError(f"MIMIC CheXpert label file not found: {csv_path}")

    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    required = ["subject_id", "study_id"] + FINDINGS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"MIMIC label CSV missing required columns: {missing}")

    labels_by_study: Dict[str, Dict[str, Any]] = {}
    for _, row in df.iterrows():
        sid = str(row["subject_id"]).strip()
        study_id = str(row["study_id"]).strip()
        validate_subject_id(sid)
        if not study_id:
            raise ValueError(f"Empty study_id in label table for subject_id={sid}")
        if study_id in labels_by_study:
            raise ValueError(f"Duplicate study_id in MIMIC label table: {study_id!r}")

        parsed_findings = {
            finding: parse_mimic_label_cell(row[finding], finding, study_id)
            for finding in FINDINGS
        }
        labels_by_study[study_id] = {
            "subject_id": sid,
            "study_id": study_id,
            "labels": parsed_findings,
        }

    return labels_by_study


def load_mimic_scores_and_labels(
    mimic_root: Path,
    protected_root: Path,
    findings: List[str],
) -> tuple:
    """Synthetic helper preserved for backward compatibility with synthetic unit tests."""
    n_patients = 100
    scores_dict, labels_dict, subject_ids = generate_synthetic_mimic_cohort(
        n_patients=n_patients, n_findings=len(findings), seed=20261120
    )

    images_by_subject = generate_synthetic_mimic_images(
        subject_ids=subject_ids,
        max_images_per_patient=3,
        seed=20261121,
    )
    selected_subjects, selected_images = apply_option2_sampling(
        subject_ids=subject_ids,
        images_by_subject=images_by_subject,
        base_seed=20261120,
    )

    subject_to_idx = {sid: i for i, sid in enumerate(subject_ids)}
    filtered_scores = {}
    filtered_labels = {}
    for finding in findings:
        indices = [subject_to_idx[sid] for sid in selected_subjects]
        filtered_scores[finding] = scores_dict[finding][indices]
        filtered_labels[finding] = [labels_dict[finding][i] for i in indices]

    return filtered_scores, filtered_labels, selected_subjects, selected_images


def run_evaluation(
    scores_dict: Dict[str, np.ndarray],
    labels_dict: Dict[str, List[Any]],
    findings: List[str],
    policies: List[LabelPolicy],
    delta: float,
    alpha: float,
) -> dict:
    """Run evaluation with frozen thresholds."""
    frozen_thresholds = get_frozen_thresholds()

    results = evaluate_all_findings(
        findings=findings,
        scores_dict=scores_dict,
        labels_dict=labels_dict,
        frozen_thresholds=frozen_thresholds,
        policies=policies,
        delta=delta,
        alpha=alpha,
    )

    return serialize_all_results(results)


def evaluate_cohort_from_embeddings(
    cohort_name: str,
    cohort_subjects: List[Dict[str, Any]],
    embeddings_dir: Path,
    labels_by_study: Dict[str, Dict[str, Any]],
    artifacts: Dict[str, Any],
    policies: List[LabelPolicy],
    delta: float = 0.10,
    alpha: float = 0.10,
) -> Dict[str, Any]:
    """Join study labels without replacement, score embeddings via frozen heads, and return aggregate-only results."""
    matched_embeddings: List[np.ndarray] = []
    labels_dict: Dict[str, List[Optional[float]]] = {f: [] for f in FINDINGS}
    n_missing_label_row = 0

    for subj in cohort_subjects:
        sid = str(subj["subject_id"])
        study_id = str(subj["study_id"])
        label_rec = labels_by_study.get(study_id)
        if label_rec is None:
            # Protocol v0.4 Sec 6.4 & 8.3: exclude without replacement and count attrition
            n_missing_label_row += 1
            continue
        if label_rec["subject_id"] != sid:
            raise ValueError(
                f"Ambiguous study/subject join for study_id={study_id}: "
                f"embedding subject_id={sid} vs label subject_id={label_rec['subject_id']}"
            )

        embed_path = embeddings_dir / subj["embed_path"]
        matched_embeddings.append(np.load(embed_path))
        for finding in FINDINGS:
            labels_dict[finding].append(label_rec["labels"][finding])

    attrition = {
        "n_extracted": len(cohort_subjects),
        "n_excluded_missing_study_label": n_missing_label_row,
        "n_joined_with_labels": len(matched_embeddings),
    }

    if not matched_embeddings:
        return {
            "cohort": cohort_name,
            "attrition": attrition,
            "results": {},
        }

    embeddings_arr = np.stack(matched_embeddings, axis=0).astype(np.float32)
    scores_dict = compute_scores(embeddings_arr, artifacts)
    results = run_evaluation(
        scores_dict=scores_dict,
        labels_dict=labels_dict,
        findings=FINDINGS,
        policies=policies,
        delta=delta,
        alpha=alpha,
    )

    return {
        "cohort": cohort_name,
        "attrition": attrition,
        "results": results,
    }


def run_synthetic_mode(
    n_patients: int,
    seed: int,
    output_dir: Path,
) -> dict:
    """Run evaluation in synthetic mode."""
    print(f"{SYNTHETIC_DISCLAIMER}")
    print(f"Synthetic mode: {n_patients} patients, seed {seed}")

    findings = FINDINGS
    policies = [LabelPolicy.STRICT, LabelPolicy.LENIENT, LabelPolicy.BLANK_AS_NEGATIVE]
    delta = 0.10
    alpha = 0.10

    scores_dict, labels_dict, subject_ids = generate_synthetic_mimic_cohort(
        n_patients=n_patients,
        n_findings=len(findings),
        seed=seed,
    )

    images_by_subject = generate_synthetic_mimic_images(
        subject_ids=subject_ids,
        max_images_per_patient=3,
        seed=seed + 1,
    )
    selected_subjects, selected_images = apply_option2_sampling(
        subject_ids=subject_ids,
        images_by_subject=images_by_subject,
        base_seed=20261120,
    )

    subject_to_idx = {sid: i for i, sid in enumerate(subject_ids)}
    filtered_scores = {}
    filtered_labels = {}
    for finding in findings:
        indices = [subject_to_idx[sid] for sid in selected_subjects]
        filtered_scores[finding] = scores_dict[finding][indices]
        filtered_labels[finding] = [labels_dict[finding][i] for i in indices]

    results = run_evaluation(
        filtered_scores, filtered_labels, findings, policies, delta, alpha
    )

    output = {
        "disclaimer": SYNTHETIC_DISCLAIMER,
        "protocol_version": "v0.4 (DRAFT)",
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
            for finding, t in get_frozen_thresholds().items()
        },
        "results": results,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"mimic_transfer_evaluation_synthetic_seed{seed}_n{n_patients}.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"Results written to: {output_path}")
    print(f"{SYNTHETIC_DISCLAIMER}")

    return output


def run_real_mode(
    mimic_root: Path,
    protected_root: Path,
    retry_authorization_id: str,
    output_dir: Path,
    embeddings_dir: Optional[Path] = None,
    labels_csv: Optional[Path] = None,
    artifacts_dir: Optional[Path] = None,
    auth_log_path: Path = DEFAULT_AUTH_LOG_PATH,
    governance_checker: Callable[[Path], bool] = validate_governance_checks,
    require_pinned_model_hashes: bool = True,
) -> dict:
    """Run Protocol v0.4 Stage C evaluation in real mode with full governance controls."""
    mimic_root = Path(mimic_root).resolve()
    protected_root = Path(protected_root).resolve()
    output_dir = Path(output_dir).resolve()
    emb_dir = Path(embeddings_dir).resolve() if embeddings_dir else (protected_root / "embeddings_out")
    art_dir = Path(artifacts_dir).expanduser().resolve() if artifacts_dir else DEFAULT_ARTIFACTS_DIR

    print("REAL EVALUATION MODE (Protocol v0.4 Stage C)")
    print(f"Protected root: {protected_root}")
    print(f"Authorization ID: {retry_authorization_id}")

    # 1. Governance & isolation checks (before any protected state mutation)
    if not governance_checker(protected_root):
        raise RuntimeError("Governance checks failed")

    # 2. Single-use consumed-state check (fail closed if already consumed)
    consumed_state_path = protected_root / "consumed_state.json"
    if consumed_state_path.exists():
        raise RuntimeError(
            f"Evaluation already consumed ({consumed_state_path}). "
            "No automatic retry is allowed after consumption."
        )

    # 3. Verify authorization ID against recorded authorization log
    auth_record = verify_authorization_id(retry_authorization_id, auth_log_path=auth_log_path)
    print(f"Authorization verified: {auth_record['authorization_id']} (recorded {auth_record['timestamp']})")

    # 4. Verify Stage B extraction manifest, metadata, and embedding SHA-256s
    if not verify_extraction(emb_dir):
        raise RuntimeError(f"Stage B embedding verification failed for {emb_dir}")

    extraction_manifest = json.loads((emb_dir / "extraction_manifest.json").read_text())
    extraction_meta = json.loads((emb_dir / "extraction_metadata.json").read_text())

    if extraction_manifest.get("biomedclip_revision") != EXPECTED_BIOMEDCLIP_REVISION:
        raise RuntimeError(
            f"BiomedCLIP revision mismatch in extraction manifest: {extraction_manifest.get('biomedclip_revision')}"
        )
    if extraction_manifest.get("biomedclip_tokenizer_revision") != EXPECTED_BIOMEDBERT_TOKENIZER_REVISION:
        raise RuntimeError(
            f"Tokenizer revision mismatch in extraction manifest: {extraction_manifest.get('biomedclip_tokenizer_revision')}"
        )
    if require_pinned_model_hashes:
        if extraction_manifest.get("biomedclip_weights_sha256") != EXPECTED_BIOMEDCLIP_WEIGHTS_SHA256:
            raise RuntimeError("BiomedCLIP weights SHA-256 mismatch in extraction manifest")
        if extraction_manifest.get("biomedclip_config_sha256") != EXPECTED_BIOMEDCLIP_CONFIG_SHA256:
            raise RuntimeError("BiomedCLIP config SHA-256 mismatch in extraction manifest")

    # 5. Check cohort disjointness from Stage B metadata
    subjects = extraction_meta.get("subjects", [])
    primary_subjects = [s for s in subjects if s.get("cohort") == "primary"]
    secondary_subjects = [s for s in subjects if s.get("cohort") == "secondary"]
    if not primary_subjects and not secondary_subjects:
        raise RuntimeError("No primary or secondary cohort subjects found in extraction_metadata.json")

    primary_ids = {str(s["subject_id"]) for s in primary_subjects}
    secondary_ids = {str(s["subject_id"]) for s in secondary_subjects}
    if not primary_ids.isdisjoint(secondary_ids):
        raise RuntimeError("Primary and secondary cohorts are not patient-disjoint")

    # 6. Verify frozen Phase 3 artifacts (manifest, calibration, heads, scalers, grids)
    print("Verifying frozen Phase 3 artifacts...")
    artifacts = verify_frozen_artifacts(str(art_dir))
    print("Frozen artifact verification passed.")

    # 7. Check label CSV exists BEFORE consuming (do NOT read label values yet)
    if labels_csv is not None:
        label_file = Path(labels_csv).resolve()
    else:
        candidates = [
            mimic_root / "mimic-cxr-2.0.0-chexpert.csv.gz",
            mimic_root / "mimic-cxr-2.0.0-chexpert.csv",
        ]
        label_file = next((p for p in candidates if p.is_file()), candidates[0])
    if not label_file.is_file():
        raise FileNotFoundError(f"MIMIC CheXpert label file not found: {label_file}")

    # 8. Atomically record consumed state IMMEDIATELY before first read of finding labels
    consumed_ts = utc_now_iso()
    consumed_state = {
        "timestamp_utc": consumed_ts,
        "completed": False,
        "consumed": True,
        "retry_authorization_id": retry_authorization_id,
        "protocol_version": "v0.4",
        "artifact_manifest_sha256": EXPECTED_ARTIFACT_MANIFEST_SHA256,
        "calibration_sha256": EXPECTED_BLANK_AS_NEG_CAL_SHA256,
        "biomedclip_revision": EXPECTED_BIOMEDCLIP_REVISION,
        "biomedbert_tokenizer_revision": EXPECTED_BIOMEDBERT_TOKENIZER_REVISION,
        "biomedclip_weights_sha256": extraction_manifest.get("biomedclip_weights_sha256"),
        "biomedclip_config_sha256": extraction_manifest.get("biomedclip_config_sha256"),
        "extraction_metadata_sha256": extraction_manifest.get("metadata_sha256"),
        "extraction_hashes_sha256": extraction_manifest.get("hashes_sha256"),
    }
    atomic_write_json(consumed_state_path, consumed_state)
    print(f"Consumed state recorded atomically: {consumed_state_path}")

    # 9. Read clinical finding labels and evaluate Primary & Secondary cohorts SEPARATELY
    labels_by_study = load_mimic_metadata(mimic_root, labels_csv=label_file)
    policies = [LabelPolicy.BLANK_AS_NEGATIVE, LabelPolicy.STRICT, LabelPolicy.LENIENT]

    cohorts_output: Dict[str, Any] = {}
    if primary_subjects:
        cohorts_output["primary"] = evaluate_cohort_from_embeddings(
            cohort_name="primary",
            cohort_subjects=primary_subjects,
            embeddings_dir=emb_dir,
            labels_by_study=labels_by_study,
            artifacts=artifacts,
            policies=policies,
        )
    if secondary_subjects:
        cohorts_output["secondary"] = evaluate_cohort_from_embeddings(
            cohort_name="secondary",
            cohort_subjects=secondary_subjects,
            embeddings_dir=emb_dir,
            labels_by_study=labels_by_study,
            artifacts=artifacts,
            policies=policies,
        )

    # 10. Write aggregate-only results JSON (never contains patient/study/dicom IDs)
    completed_ts = utc_now_iso()
    output = {
        "protocol_version": "v0.4",
        "timestamp_utc": completed_ts,
        "authorization_id": retry_authorization_id,
        "cohorts_pooled": False,
        "biomedclip_revision": EXPECTED_BIOMEDCLIP_REVISION,
        "biomedbert_tokenizer_revision": EXPECTED_BIOMEDBERT_TOKENIZER_REVISION,
        "biomedclip_weights_sha256": extraction_manifest.get("biomedclip_weights_sha256"),
        "biomedclip_config_sha256": extraction_manifest.get("biomedclip_config_sha256"),
        "extraction_metadata_sha256": extraction_manifest.get("metadata_sha256"),
        "stage_b_cohort_attrition": extraction_meta.get("cohort_attrition"),
        "stage_b_failed_images_count": extraction_meta.get("n_failed_images", 0),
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
            for finding, t in get_frozen_thresholds().items()
        },
        "cohorts": cohorts_output,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"mimic_transfer_evaluation_v0.4_{retry_authorization_id}.json"
    atomic_write_json(output_path, output)
    output_sha256 = compute_sha256(output_path)

    consumed_state["completed"] = True
    consumed_state["completed_timestamp_utc"] = completed_ts
    consumed_state["output_path"] = str(output_path)
    consumed_state["output_sha256"] = output_sha256
    atomic_write_json(consumed_state_path, consumed_state)

    print(f"Real evaluation completed. Aggregate-only results written to: {output_path}")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(
        description="MIMIC-CXR transfer evaluation runner (Protocol v0.4 Stage C)",
        add_help=True,
    )
    parser.add_argument(
        "--mode",
        choices=["synthetic", "real"],
        required=True,
        help="Evaluation mode: synthetic (testing) or real (with governance checks)",
    )
    parser.add_argument("--n-patients", type=int, default=100, help="Number of synthetic patients")
    parser.add_argument("--seed", type=int, default=20261120, help="Random seed for synthetic data")
    parser.add_argument("--mimic-root", type=str, default=None, help="Path to MIMIC-CXR data root (real mode)")
    parser.add_argument("--mimic-labels-csv", type=str, default=None, help="Explicit path to mimic-cxr-2.0.0-chexpert.csv.gz")
    parser.add_argument("--embeddings-dir", type=str, default=None, help="Stage B embeddings output directory")
    parser.add_argument("--artifacts-dir", type=str, default=None, help="Frozen Phase 3 priority4b_artifacts directory")
    parser.add_argument("--protected-root", type=str, default=None, help="Path to protected storage root")
    parser.add_argument("--auth-log", type=str, default=str(DEFAULT_AUTH_LOG_PATH), help="Authorization JSONL log path")
    parser.add_argument(
        "--auto-detect",
        action="store_true",
        help="Auto-detect protected VeraCrypt volume by label (MED_NEGATION_MIMIC_v1)",
    )
    parser.add_argument("--output-dir", type=str, default="results/raw/synthetic", help="Output directory for results")
    parser.add_argument("--retry-authorization-id", type=str, default=None, help="Recorded authorization ID (real mode)")
    parser.add_argument(
        "--record-retry-authorization",
        action="store_true",
        help="Record a new authorization entry (human administrative command)",
    )
    parser.add_argument("--synthetic-test", action="store_true", help="Run synthetic test for CI validation")

    args = parser.parse_args()
    auth_log_path = Path(args.auth_log).expanduser().resolve()

    if args.record_retry_authorization:
        auth_id = input("Enter new authorization ID: ").strip()
        if not auth_id or auth_id in FORBIDDEN_AUTHORIZATION_IDS:
            print(f"ERROR: Invalid or forbidden authorization ID: {auth_id!r}", file=sys.stderr)
            return 1
        decision = input("Enter decision text: ").strip()
        print("Enter accepted conditions (one per line, empty line to finish):")
        conditions_list = []
        while True:
            try:
                line = input().strip()
            except EOFError:
                break
            if not line:
                break
            conditions_list.append(line)

        auth_record = {
            "authorization_id": auth_id,
            "decision": decision,
            "conditions_accepted": conditions_list,
            "timestamp": utc_now_iso(),
        }

        auth_log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(auth_log_path, "a") as f:
            f.write(json.dumps(auth_record) + "\n")
        print(f"Authorization {auth_id} recorded at {auth_log_path}.")
        return 0

    if args.mode == "synthetic" or args.synthetic_test:
        n_patients = args.n_patients if not args.synthetic_test else 50
        seed = args.seed if not args.synthetic_test else 20261120
        output = run_synthetic_mode(n_patients, seed, Path(args.output_dir).resolve())

        if args.synthetic_test:
            assert "disclaimer" in output
            assert output["disclaimer"] == SYNTHETIC_DISCLAIMER
            assert "results" in output
            assert all(f in output["results"] for f in FINDINGS)
            print("Synthetic test PASSED")
        return 0

    # Real mode
    if args.auto_detect:
        volume = find_protected_volume()
        if not volume:
            print("ERROR: No VeraCrypt volume with label 'MED_NEGATION_MIMIC_v1' found", file=sys.stderr)
            return 1
        protected_root = Path(volume["target"]).resolve()
        print(f"Auto-detected protected volume: {protected_root} (label: {volume['label']})")
    elif args.protected_root:
        protected_root = Path(args.protected_root).resolve()
    else:
        print("ERROR: Either --protected-root or --auto-detect must be specified in real mode", file=sys.stderr)
        return 1

    if not args.mimic_root:
        print("ERROR: --mimic-root required for real mode", file=sys.stderr)
        return 1
    if not args.retry_authorization_id:
        print("ERROR: --retry-authorization-id required for real mode", file=sys.stderr)
        return 1

    run_real_mode(
        mimic_root=Path(args.mimic_root).resolve(),
        protected_root=protected_root,
        retry_authorization_id=args.retry_authorization_id,
        output_dir=Path(args.output_dir).resolve(),
        embeddings_dir=Path(args.embeddings_dir).resolve() if args.embeddings_dir else None,
        labels_csv=Path(args.mimic_labels_csv).resolve() if args.mimic_labels_csv else None,
        artifacts_dir=Path(args.artifacts_dir).resolve() if args.artifacts_dir else None,
        auth_log_path=auth_log_path,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
