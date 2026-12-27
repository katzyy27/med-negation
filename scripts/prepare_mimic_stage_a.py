#!/usr/bin/env python3
"""Protocol v0.4 Stage A: Outcome-blind preflight and selective download list generator.

Reads ONLY image metadata (mimic-cxr-2.0.0-metadata.csv.gz) and official splits
(mimic-cxr-2.0.0-split.csv.gz), freezes the Primary and Secondary cohorts, and
exports exact relative paths and PhysioNet URLs for selective image download.

Optional --labels-structure-csv checks structural study_id join availability
using usecols=["subject_id", "study_id"] ONLY — never reading finding labels.
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.mimic_transfer_eval import select_mimic_cohorts, validate_subject_id
from scripts.extract_biomedclip_mimic import (
    DEFAULT_PRIMARY_COHORT_SIZE,
    OPTION2_SEED,
    validate_mimic_metadata,
)

DEFAULT_PHYSIONET_BASE_URL = "https://physionet.org/files/mimic-cxr-jpg/2.1.0"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_study_join_availability_blind(
    labels_csv: Path,
    primary_records: List[Dict[str, Any]],
    secondary_records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Check structural study_id join availability WITHOUT reading any finding-label columns."""
    import pandas as pd

    header_cols = list(pd.read_csv(labels_csv, nrows=0).columns)
    for req in ("subject_id", "study_id"):
        if req not in header_cols:
            raise ValueError(f"Label CSV missing required structural column: {req}")

    # Strictly read ONLY subject_id and study_id — never clinical finding values
    df = pd.read_csv(
        labels_csv,
        usecols=["subject_id", "study_id"],
        dtype=str,
        keep_default_na=False,
    )

    study_to_subject: Dict[str, str] = {}
    for _, row in df.iterrows():
        sid = str(row["subject_id"]).strip()
        study_id = str(row["study_id"]).strip()
        validate_subject_id(sid)
        if not study_id:
            raise ValueError(f"Empty study_id in label table for subject_id={sid}")
        if study_id in study_to_subject:
            raise ValueError(f"Duplicate study_id in label table: {study_id!r}")
        study_to_subject[study_id] = sid

    def _summarize(records: List[Dict[str, Any]]) -> Dict[str, int]:
        matched = 0
        missing = 0
        for rec in records:
            sid = str(rec["subject_id"])
            study_id = str(rec["study_id"])
            if study_id not in study_to_subject:
                missing += 1
            elif study_to_subject[study_id] != sid:
                raise ValueError(
                    f"Subject/study mismatch for study_id={study_id}: "
                    f"cohort subject_id={sid} vs label subject_id={study_to_subject[study_id]}"
                )
            else:
                matched += 1
        return {
            "n_selected": len(records),
            "n_structural_study_match": matched,
            "n_missing_study_row": missing,
        }

    return {
        "labels_csv_columns_verified": sorted(header_cols),
        "finding_values_read": False,
        "primary": _summarize(primary_records),
        "secondary": _summarize(secondary_records),
    }


def prepare_stage_a(
    mimic_metadata_csv: Path,
    mimic_split_csv: Path,
    output_dir: Path,
    primary_cohort_size: int = DEFAULT_PRIMARY_COHORT_SIZE,
    base_url: str = DEFAULT_PHYSIONET_BASE_URL,
    labels_structure_csv: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run Stage A label-blind cohort freeze and export selective download lists."""
    import pandas as pd

    mimic_metadata_csv = Path(mimic_metadata_csv).resolve()
    mimic_split_csv = Path(mimic_split_csv).resolve()
    output_dir = Path(output_dir).resolve()

    if not mimic_metadata_csv.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {mimic_metadata_csv}")
    if not mimic_split_csv.is_file():
        raise FileNotFoundError(f"Split CSV not found: {mimic_split_csv}")

    metadata_df = validate_mimic_metadata(mimic_metadata_csv)
    split_df = pd.read_csv(mimic_split_csv, dtype=str, keep_default_na=False)

    cohorts = select_mimic_cohorts(
        metadata_df,
        split_df,
        primary_cohort_size=primary_cohort_size,
        base_seed=OPTION2_SEED,
    )

    all_selected = cohorts["primary"] + cohorts["secondary"]
    rel_paths: List[str] = []
    urls: List[str] = []
    base = base_url.rstrip("/")

    for rec in all_selected:
        sid = rec["subject_id"]
        study_id = rec["study_id"]
        dicom_id = rec["dicom_id"]
        rel_path = f"files/p{sid[:2]}/p{sid}/s{study_id}/{dicom_id}.jpg"
        rec["relative_image_path"] = rel_path
        rel_paths.append(rel_path)
        urls.append(f"{base}/{rel_path}")

    structural_join = None
    if labels_structure_csv is not None:
        labels_path = Path(labels_structure_csv).resolve()
        if not labels_path.is_file():
            raise FileNotFoundError(f"Label CSV not found: {labels_path}")
        structural_join = check_study_join_availability_blind(
            labels_path, cohorts["primary"], cohorts["secondary"]
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    cohort_path = output_dir / "stage_a_selected_cohort.json"
    rel_paths_file = output_dir / "selected_relative_paths.txt"
    urls_file = output_dir / "selected_physionet_urls.txt"
    manifest_path = output_dir / "stage_a_manifest.json"

    cohort_payload = {
        "timestamp_utc": utc_now_iso(),
        "protocol_version": "v0.4",
        "option2_seed": OPTION2_SEED,
        "primary_cohort_requested_n": primary_cohort_size,
        "attrition": cohorts["attrition"],
        "primary": cohorts["primary"],
        "secondary": cohorts["secondary"],
    }
    cohort_path.write_text(json.dumps(cohort_payload, indent=2))
    rel_paths_file.write_text("\n".join(rel_paths) + ("\n" if rel_paths else ""))
    urls_file.write_text("\n".join(urls) + ("\n" if urls else ""))

    # Aggregate-only manifest (contains NO subject_id/study_id/dicom_id)
    manifest = {
        "timestamp_utc": cohort_payload["timestamp_utc"],
        "protocol_version": "v0.4",
        "stage": "A",
        "finding_values_read": False,
        "option2_seed": OPTION2_SEED,
        "primary_cohort_requested_n": primary_cohort_size,
        "n_primary_selected": len(cohorts["primary"]),
        "n_secondary_selected": len(cohorts["secondary"]),
        "n_total_images_to_download": len(all_selected),
        "attrition": cohorts["attrition"],
        "structural_join_check": structural_join,
        "selected_cohort_sha256": compute_sha256(cohort_path),
        "selected_relative_paths_sha256": compute_sha256(rel_paths_file),
        "selected_physionet_urls_sha256": compute_sha256(urls_file),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Protocol v0.4 Stage A: label-blind cohort freeze and selective download list generator"
    )
    parser.add_argument("--mimic-metadata-csv", required=True, help="Path to mimic-cxr-2.0.0-metadata.csv.gz")
    parser.add_argument("--mimic-split-csv", required=True, help="Path to mimic-cxr-2.0.0-split.csv.gz")
    parser.add_argument("--output-dir", required=True, help="Protected output directory for Stage A files")
    parser.add_argument(
        "--primary-cohort-size",
        type=int,
        default=DEFAULT_PRIMARY_COHORT_SIZE,
        help=f"Primary cohort size N without replacement (default: {DEFAULT_PRIMARY_COHORT_SIZE})",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_PHYSIONET_BASE_URL,
        help="PhysioNet MIMIC-CXR-JPG base URL",
    )
    parser.add_argument(
        "--labels-structure-csv",
        default=None,
        help="Optional path to mimic-cxr-2.0.0-chexpert.csv.gz for study_id-only structural join check (label-blind)",
    )
    args = parser.parse_args()

    manifest = prepare_stage_a(
        mimic_metadata_csv=Path(args.mimic_metadata_csv),
        mimic_split_csv=Path(args.mimic_split_csv),
        output_dir=Path(args.output_dir),
        primary_cohort_size=args.primary_cohort_size,
        base_url=args.base_url,
        labels_structure_csv=Path(args.labels_structure_csv) if args.labels_structure_csv else None,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
