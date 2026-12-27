#!/usr/bin/env python3
"""Extract BiomedCLIP embeddings for MIMIC-CXR cohorts (Protocol v0.4 Stage B).

NO MIMIC FINDING LABELS ARE ACCESSED. This script enforces label-blind
metadata checks, offline local-dir BiomedCLIP loading with SHA-256 weight and
config verification, deterministic Option 2 image selection, and manifest-backed
embedding verification.
"""

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.mimic_transfer_eval import (
    fnv1a_32,
    select_mimic_cohorts,
    select_option2_image,
    validate_subject_id,
)

# Frozen BiomedCLIP configuration
BIOMEDCLIP_REVISION = "9f341de24bfb00180f1b847274256e9b65a3a32e"
BIOMEDCLIP_TOKENIZER_REVISION = "d673b8835373c6fa116d6d8006b33d48734e305d"
# Retrospectively hashed from ~/cache/negation_cxr/biomedclip_snapshot (2026-12-09)
EXPECTED_BIOMEDCLIP_WEIGHTS_SHA256 = "52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be"
EXPECTED_BIOMEDCLIP_CONFIG_SHA256 = "9a41f334a8c444678772c0ebb9ab854c97ab350bced3a17b803e258d39c23dc0"
OPTION2_SEED = 20261120
DEFAULT_PRIMARY_COHORT_SIZE = 2543
DEFAULT_SNAPSHOT_DIR = Path.home() / "cache" / "negation_cxr" / "biomedclip_snapshot"

# Expected MIMIC image metadata columns (mimic-cxr-2.0.0-metadata.csv.gz)
MIMIC_REQUIRED_COLUMNS = ["subject_id", "study_id", "dicom_id", "ViewPosition"]

# Forbidden clinical label columns (Stage B must remain strictly label-blind)
FORBIDDEN_LABEL_COLUMNS = frozenset({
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
    "Enlarged Cardiomediastinum",
    "Lung Lesion",
    "Lung Opacity",
})


def compute_sha256(filepath: Path) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def validate_mimic_metadata(metadata_path: Path):
    """Validate MIMIC image metadata CSV structure and enforce label-blindness."""
    import pandas as pd

    df = pd.read_csv(metadata_path, dtype=str, keep_default_na=False)

    leaked_labels = sorted(FORBIDDEN_LABEL_COLUMNS.intersection(df.columns))
    if leaked_labels:
        raise ValueError(
            f"Stage B label-blind violation: clinical label columns present in metadata CSV: {leaked_labels}. "
            "Pass mimic-cxr-2.0.0-metadata.csv.gz, never mimic-cxr-2.0.0-chexpert.csv.gz."
        )

    missing = [c for c in MIMIC_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    seen_dicoms = set()
    for _, row in df.iterrows():
        sid = str(row["subject_id"]).strip()
        validate_subject_id(sid)
        dicom_id = str(row["dicom_id"]).strip()
        if not dicom_id:
            raise ValueError(f"Empty dicom_id for subject_id={sid}")
        if dicom_id in seen_dicoms:
            raise ValueError(f"Duplicate dicom_id in metadata CSV: {dicom_id}")
        seen_dicoms.add(dicom_id)

    return df


def select_option2_images_for_subject(
    subject_id: str,
    subject_images: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Select one frontal image per subject using Option 2 (FNV-1a)."""
    frontal = [img for img in subject_images if img.get("view_position") in ("AP", "PA")]
    if not frontal:
        return None
    return select_option2_image(subject_id, frontal, base_seed=OPTION2_SEED)


def resolve_mimic_image_path(
    mimic_root: Path,
    subject_id: str,
    study_id: str,
    dicom_id: str,
) -> Optional[Path]:
    """Resolve MIMIC-CXR-JPG image path across standard nested and flat layouts."""
    prefix = f"p{subject_id[:2]}"
    subject_dir = f"p{subject_id}"
    study_dir = f"s{study_id}"

    candidates: List[Path] = []
    for ext in (".jpg", ".jpeg", ".png"):
        candidates.append(mimic_root / "files" / prefix / subject_dir / study_dir / f"{dicom_id}{ext}")
        candidates.append(mimic_root / prefix / subject_dir / study_dir / f"{dicom_id}{ext}")
        candidates.append(mimic_root / f"{dicom_id}{ext}")
    candidates.append(mimic_root / dicom_id)

    for path in candidates:
        if path.is_file():
            return path
    return None


def verify_biomedclip_snapshot(
    snapshot_dir: Path,
    expected_weights_sha256: str = EXPECTED_BIOMEDCLIP_WEIGHTS_SHA256,
    expected_config_sha256: str = EXPECTED_BIOMEDCLIP_CONFIG_SHA256,
) -> Dict[str, str]:
    """Verify local BiomedCLIP snapshot files and SHA-256 hashes."""
    config_path = snapshot_dir / "open_clip_config.json"
    weights_path = snapshot_dir / "open_clip_pytorch_model.bin"

    if not config_path.is_file():
        raise FileNotFoundError(f"Missing BiomedCLIP config: {config_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing BiomedCLIP weights: {weights_path}")

    actual_config_sha = compute_sha256(config_path)
    if actual_config_sha != expected_config_sha256:
        raise RuntimeError(
            f"BiomedCLIP config SHA-256 mismatch: expected {expected_config_sha256}, got {actual_config_sha}"
        )

    actual_weights_sha = compute_sha256(weights_path)
    if actual_weights_sha != expected_weights_sha256:
        raise RuntimeError(
            f"BiomedCLIP weights SHA-256 mismatch: expected {expected_weights_sha256}, got {actual_weights_sha}"
        )

    return {
        "snapshot_dir": str(snapshot_dir),
        "config_sha256": actual_config_sha,
        "weights_sha256": actual_weights_sha,
    }


def load_frozen_biomedclip_offline(
    device: str,
    snapshot_dir: Optional[Path] = None,
    verify_hashes: bool = True,
) -> Tuple[Any, Any, Dict[str, str]]:
    """Load BiomedCLIP strictly offline from verified local snapshot."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    snap = (snapshot_dir or DEFAULT_SNAPSHOT_DIR).expanduser().resolve()
    if verify_hashes:
        snap_info = verify_biomedclip_snapshot(snap)
    else:
        snap_info = {
            "snapshot_dir": str(snap),
            "config_sha256": compute_sha256(snap / "open_clip_config.json"),
            "weights_sha256": compute_sha256(snap / "open_clip_pytorch_model.bin"),
        }

    import open_clip

    print(f"Loading BiomedCLIP strictly offline from: {snap}")
    model, _, preprocess = open_clip.create_model_and_transforms(
        f"local-dir:{snap}",
        device=device,
    )
    model.eval()
    return model, preprocess, snap_info


def verify_extraction(output_dir: Path) -> bool:
    """Verify extraction_manifest.json, extraction_metadata.json, embedding_hashes.json, and all .npy files."""
    output_dir = Path(output_dir).resolve()
    manifest_path = output_dir / "extraction_manifest.json"
    metadata_path = output_dir / "extraction_metadata.json"
    hashes_path = output_dir / "embedding_hashes.json"

    for p in (manifest_path, metadata_path, hashes_path):
        if not p.is_file():
            print(f"ERROR: Missing required verification file: {p}", file=sys.stderr)
            return False

    manifest = json.loads(manifest_path.read_text())
    actual_meta_sha = compute_sha256(metadata_path)
    if actual_meta_sha != manifest.get("metadata_sha256"):
        print(
            f"ERROR: Metadata hash mismatch: expected {manifest.get('metadata_sha256')}, got {actual_meta_sha}",
            file=sys.stderr,
        )
        return False

    actual_hashes_sha = compute_sha256(hashes_path)
    if actual_hashes_sha != manifest.get("hashes_sha256"):
        print(
            f"ERROR: Hashes file mismatch: expected {manifest.get('hashes_sha256')}, got {actual_hashes_sha}",
            file=sys.stderr,
        )
        return False

    metadata = json.loads(metadata_path.read_text())
    hashes = json.loads(hashes_path.read_text())
    subjects = metadata.get("subjects", [])

    meta_dicoms = {s["dicom_id"] for s in subjects}
    hash_dicoms = set(hashes.keys())
    if meta_dicoms != hash_dicoms:
        print(
            f"ERROR: Subject/hash dicom_id mismatch: {len(meta_dicoms)} in metadata vs {len(hash_dicoms)} in hashes",
            file=sys.stderr,
        )
        return False

    for subj in subjects:
        dicom_id = subj["dicom_id"]
        embed_path = output_dir / subj["embed_path"]
        if not embed_path.is_file():
            print(f"ERROR: Missing embedding: {embed_path}", file=sys.stderr)
            return False
        actual_hash = compute_sha256(embed_path)
        if actual_hash != hashes[dicom_id]:
            print(
                f"ERROR: Hash mismatch for {dicom_id}: expected {hashes[dicom_id]}, got {actual_hash}",
                file=sys.stderr,
            )
            return False
        arr = np.load(embed_path)
        if arr.shape != (512,) or arr.dtype != np.float32 or not np.isfinite(arr).all():
            print(f"ERROR: Invalid embedding array for {dicom_id}: shape={arr.shape}, dtype={arr.dtype}", file=sys.stderr)
            return False

    print(f"Verification PASSED ({len(subjects)} embeddings verified)")
    return True


def extract_embeddings(
    mimic_root: Path,
    output_dir: Path,
    mimic_metadata_csv: Path,
    batch_size: int = 32,
    device: str = "cuda",
    mimic_split_csv: Optional[Path] = None,
    primary_cohort_size: int = DEFAULT_PRIMARY_COHORT_SIZE,
    biomedclip_snapshot: Optional[Path] = None,
    verify_model_hashes: bool = True,
    model_override: Any = None,
    preprocess_override: Any = None,
) -> Dict[str, Any]:
    """Extract frozen BiomedCLIP embeddings for selected MIMIC-CXR cohorts."""
    import pandas as pd
    import torch
    from PIL import Image

    mimic_root = Path(mimic_root).resolve()
    output_dir = Path(output_dir).resolve()
    mimic_metadata_csv = Path(mimic_metadata_csv).resolve()

    if not mimic_root.exists():
        raise FileNotFoundError(f"MIMIC root not found: {mimic_root}")
    if not mimic_metadata_csv.exists():
        raise FileNotFoundError(f"MIMIC metadata CSV not found: {mimic_metadata_csv}")

    print("Loading and validating MIMIC image metadata (label-blind)...")
    metadata_df = validate_mimic_metadata(mimic_metadata_csv)
    print(f"Loaded {len(metadata_df)} metadata records")

    cohort_attrition: Optional[Dict[str, Any]] = None
    if mimic_split_csv is not None:
        split_path = Path(mimic_split_csv).resolve()
        if not split_path.exists():
            raise FileNotFoundError(f"MIMIC split CSV not found: {split_path}")
        split_df = pd.read_csv(split_path, dtype=str, keep_default_na=False)
        cohorts = select_mimic_cohorts(
            metadata_df,
            split_df,
            primary_cohort_size=primary_cohort_size,
            base_seed=OPTION2_SEED,
        )
        selected_images = cohorts["primary"] + cohorts["secondary"]
        cohort_attrition = cohorts["attrition"]
        print(
            f"Protocol v0.4 cohorts selected: primary={len(cohorts['primary'])}, "
            f"secondary={len(cohorts['secondary'])}"
        )
    else:
        subject_images: Dict[str, List[Dict[str, Any]]] = {}
        for _, row in metadata_df.iterrows():
            sid = str(row["subject_id"]).strip()
            subject_images.setdefault(sid, []).append({
                "subject_id": sid,
                "dicom_id": str(row["dicom_id"]).strip(),
                "study_id": str(row["study_id"]).strip(),
                "view_position": str(row["ViewPosition"]).strip(),
                "cohort": "unspecified",
                "split": "unspecified",
            })
        selected_images = []
        for sid in sorted(subject_images.keys(), key=int):
            sel = select_option2_images_for_subject(sid, subject_images[sid])
            if sel is not None:
                selected_images.append(sel)
        print(f"Selected {len(selected_images)} subjects (one frontal image each)")

    if model_override is not None and preprocess_override is not None:
        model, preprocess = model_override, preprocess_override
        snap_info = {
            "snapshot_dir": "injected_test_model",
            "config_sha256": "injected_test_model",
            "weights_sha256": "injected_test_model",
        }
    else:
        model, preprocess, snap_info = load_frozen_biomedclip_offline(
            device=device,
            snapshot_dir=biomedclip_snapshot,
            verify_hashes=verify_model_hashes,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    embeddings_dir = output_dir / "embeddings"
    embeddings_dir.mkdir(parents=True, exist_ok=True)

    processed_subjects: List[Dict[str, Any]] = []
    failed_images: List[Dict[str, str]] = []

    for i in range(0, len(selected_images), batch_size):
        batch = selected_images[i:i + batch_size]
        batch_tensors = []
        batch_records = []

        for img_info in batch:
            sid = img_info["subject_id"]
            study_id = img_info["study_id"]
            dicom_id = img_info["dicom_id"]
            img_path = resolve_mimic_image_path(mimic_root, sid, study_id, dicom_id)
            if img_path is None:
                print(f"WARNING: Image not found for dicom_id={dicom_id}", file=sys.stderr)
                failed_images.append({
                    "subject_id": sid,
                    "study_id": study_id,
                    "dicom_id": dicom_id,
                    "cohort": img_info.get("cohort", "unspecified"),
                    "reason": "image_not_found",
                })
                continue
            try:
                with Image.open(img_path) as im:
                    img_tensor = preprocess(im.convert("RGB"))
                batch_tensors.append(img_tensor)
                batch_records.append(img_info)
            except Exception as exc:
                print(f"WARNING: Failed to load {dicom_id}: {exc}", file=sys.stderr)
                failed_images.append({
                    "subject_id": sid,
                    "study_id": study_id,
                    "dicom_id": dicom_id,
                    "cohort": img_info.get("cohort", "unspecified"),
                    "reason": f"load_error: {type(exc).__name__}",
                })

        if not batch_tensors:
            continue

        batch_tensor = torch.stack(batch_tensors).to(device)
        with torch.no_grad():
            embeds = model.encode_image(batch_tensor)
            embeds = embeds / embeds.norm(dim=-1, keepdim=True)
            embeds_np = embeds.cpu().numpy().astype(np.float32)

        for j, img_info in enumerate(batch_records):
            embed_path = embeddings_dir / f"{img_info['dicom_id']}_embed.npy"
            np.save(embed_path, embeds_np[j])
            rec = {
                "subject_id": img_info["subject_id"],
                "study_id": img_info["study_id"],
                "dicom_id": img_info["dicom_id"],
                "view_position": img_info["view_position"],
                "cohort": img_info.get("cohort", "unspecified"),
                "split": img_info.get("split", "unspecified"),
                "embed_path": str(embed_path.relative_to(output_dir)),
            }
            if "ranking_hash" in img_info:
                rec["ranking_hash"] = img_info["ranking_hash"]
            processed_subjects.append(rec)

    metadata_path = output_dir / "extraction_metadata.json"
    metadata = {
        "timestamp_utc": utc_now_iso(),
        "protocol_version": "v0.4",
        "biomedclip_revision": BIOMEDCLIP_REVISION,
        "biomedclip_tokenizer_revision": BIOMEDCLIP_TOKENIZER_REVISION,
        "biomedclip_config_sha256": snap_info["config_sha256"],
        "biomedclip_weights_sha256": snap_info["weights_sha256"],
        "option2_seed": OPTION2_SEED,
        "n_subjects_attempted": len(selected_images),
        "n_subjects_selected": len(processed_subjects),
        "n_failed_images": len(failed_images),
        "cohort_attrition": cohort_attrition,
        "embedding_dim": 512,
        "embedding_dtype": "float32",
        "l2_normalized": True,
        "subjects": processed_subjects,
        "failed_images": failed_images,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))
    metadata_sha256 = compute_sha256(metadata_path)

    embedding_hashes = {
        subj["dicom_id"]: compute_sha256(output_dir / subj["embed_path"])
        for subj in processed_subjects
    }
    hashes_path = output_dir / "embedding_hashes.json"
    hashes_path.write_text(json.dumps(embedding_hashes, indent=2))
    hashes_sha256 = compute_sha256(hashes_path)

    manifest_path = output_dir / "extraction_manifest.json"
    manifest = {
        "timestamp_utc": metadata["timestamp_utc"],
        "protocol_version": "v0.4",
        "biomedclip_revision": BIOMEDCLIP_REVISION,
        "biomedclip_tokenizer_revision": BIOMEDCLIP_TOKENIZER_REVISION,
        "biomedclip_config_sha256": snap_info["config_sha256"],
        "biomedclip_weights_sha256": snap_info["weights_sha256"],
        "metadata_path": str(metadata_path.relative_to(output_dir)),
        "metadata_sha256": metadata_sha256,
        "hashes_path": str(hashes_path.relative_to(output_dir)),
        "hashes_sha256": hashes_sha256,
        "embeddings_dir": "embeddings",
        "n_subjects": len(processed_subjects),
        "n_failed_images": len(failed_images),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))

    print(f"Extraction complete: {len(processed_subjects)} succeeded, {len(failed_images)} failed.")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract BiomedCLIP embeddings for MIMIC-CXR cohorts (Stage B, label-blind)",
        add_help=True,
    )
    parser.add_argument("--mimic-root", type=str, required=False, help="Root directory of MIMIC-CXR-JPG dataset")
    parser.add_argument(
        "--mimic-metadata-csv",
        type=str,
        required=False,
        help="Path to mimic-cxr-2.0.0-metadata.csv.gz (label-blind image metadata only)",
    )
    parser.add_argument(
        "--mimic-split-csv",
        type=str,
        default=None,
        help="Path to mimic-cxr-2.0.0-split.csv.gz (enables Protocol v0.4 primary/secondary selection)",
    )
    parser.add_argument(
        "--primary-cohort-size",
        type=int,
        default=DEFAULT_PRIMARY_COHORT_SIZE,
        help=f"Primary cohort size N without replacement (default: {DEFAULT_PRIMARY_COHORT_SIZE})",
    )
    parser.add_argument(
        "--biomedclip-snapshot",
        type=str,
        default=None,
        help="Local BiomedCLIP snapshot directory (defaults to local cached snapshot)",
    )
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for embeddings and manifest")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for inference (default: 32)")
    parser.add_argument("--device", type=str, default="cuda", help="Device for inference (cuda/cpu, default: cuda)")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing extraction manifest and hashes")
    args = parser.parse_args()

    if args.verify_only:
        return 0 if verify_extraction(Path(args.output_dir)) else 1

    if not args.mimic_root or not args.mimic_metadata_csv:
        print("ERROR: --mimic-root and --mimic-metadata-csv are required unless --verify-only is set", file=sys.stderr)
        return 1

    result = extract_embeddings(
        mimic_root=Path(args.mimic_root),
        output_dir=Path(args.output_dir),
        mimic_metadata_csv=Path(args.mimic_metadata_csv),
        batch_size=args.batch_size,
        device=args.device,
        mimic_split_csv=Path(args.mimic_split_csv) if args.mimic_split_csv else None,
        primary_cohort_size=args.primary_cohort_size,
        biomedclip_snapshot=Path(args.biomedclip_snapshot) if args.biomedclip_snapshot else None,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
