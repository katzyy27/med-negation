#!/usr/bin/env python3
"""
Synthetic data generator for offline security dry run.

Generates small fake image files, fake labels, fake patient IDs, and fake embeddings.
Everything is clearly marked as synthetic and written to a user-supplied protected storage root.

NO REAL DATA IS ACCESSED. This is purely for testing the offline workflow isolation.
"""

import argparse
import json
import os
import sys
import hashlib
import tempfile
from pathlib import Path
from typing import Dict, List, Any
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


SYNTHETIC_MARKER = "SYNTHETIC_OFFLINE_TEST_"
SYNTHETIC_DISCLAIMER = "SYNTHETIC OFFLINE SECURITY DRY RUN DATA — NOT REAL MIMIC-CXR DATA"


def validate_protected_root(root: Path) -> bool:
    """Validate that the protected root exists and is writable."""
    if not root.exists():
        print(f"ERROR: Protected root does not exist: {root}", file=sys.stderr)
        return False
    if not root.is_dir():
        print(f"ERROR: Protected root is not a directory: {root}", file=sys.stderr)
        return False
    # Test write access
    try:
        test_file = root / ".write_test"
        test_file.write_text("test")
        test_file.unlink()
    except (OSError, PermissionError) as e:
        print(f"ERROR: Protected root not writable: {root} ({e})", file=sys.stderr)
        return False
    return True


def generate_synthetic_patient_ids(n_patients: int, seed: int = 42) -> List[str]:
    """Generate synthetic MIMIC-style patient IDs (decimal strings, no prefix)."""
    rng = np.random.default_rng(seed)
    # MIMIC subject_ids are typically 8-digit numbers
    ids = rng.integers(10000000, 99999999, size=n_patients, endpoint=True)
    return [f"{SYNTHETIC_MARKER}{int(id_)}" for id_ in ids]


def generate_synthetic_study_ids(patient_ids: List[str], seed: int = 43) -> Dict[str, str]:
    """Generate synthetic study IDs for each patient."""
    rng = np.random.default_rng(seed)
    return {pid: f"{SYNTHETIC_MARKER}study_{rng.integers(100000, 999999)}" for pid in patient_ids}


def generate_synthetic_dicom_ids(patient_ids: List[str], max_images: int = 3, seed: int = 44) -> Dict[str, List[Dict[str, Any]]]:
    """Generate synthetic DICOM image metadata for each patient."""
    rng = np.random.default_rng(seed)
    images_by_patient = {}
    for pid in patient_ids:
        n_images = rng.integers(1, max_images + 1)
        patient_images = []
        for i in range(n_images):
            view = rng.choice(["AP", "PA", "LATERAL"], p=[0.45, 0.45, 0.10])
            patient_images.append({
                "dicom_id": f"{SYNTHETIC_MARKER}{pid}_img{i:03d}",
                "study_id": f"{SYNTHETIC_MARKER}study_{rng.integers(100000, 999999)}",
                "view_position": view,
                "path": f"/SYNTHETIC/{pid}_img{i:03d}.jpg",
            })
        images_by_patient[pid] = patient_images
    return images_by_patient


def generate_synthetic_labels(
    patient_ids: List[str],
    findings: List[str],
    seed: int = 45
) -> Dict[str, List[Any]]:
    """Generate synthetic labels with all policy-relevant values (1, 0, -1, NaN)."""
    rng = np.random.default_rng(seed)
    labels = {}
    for finding in findings:
        finding_labels = []
        for _ in patient_ids:
            r = rng.random()
            if r < 0.10:
                finding_labels.append(np.nan)      # Blank
            elif r < 0.15:
                finding_labels.append(-1)           # Uncertain
            elif r < 0.40:
                finding_labels.append(1)            # Positive
            else:
                finding_labels.append(0)            # Negative
        labels[finding] = finding_labels
    return labels


def generate_synthetic_embeddings(n_patients: int, embed_dim: int = 512, seed: int = 46) -> np.ndarray:
    """Generate synthetic BiomedCLIP-like embeddings (L2-normalized)."""
    rng = np.random.default_rng(seed)
    embeddings = rng.normal(0, 1, size=(n_patients, embed_dim)).astype(np.float32)
    # L2 normalize
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / (norms + 1e-8)
    return embeddings


def generate_synthetic_scores(
    patient_ids: List[str],
    findings: List[str],
    seed: int = 47
) -> Dict[str, np.ndarray]:
    """Generate synthetic presence scores P(positive) in [0, 1]."""
    rng = np.random.default_rng(seed)
    scores = {}
    for finding in findings:
        # Beta distribution to get realistic score distribution
        scores[finding] = rng.beta(2, 5, size=len(patient_ids)).astype(np.float32)
    return scores


def write_synthetic_images(
    images_by_patient: Dict[str, List[Dict[str, Any]]],
    image_dir: Path,
    seed: int = 48
) -> Dict[str, List[Path]]:
    """Write tiny synthetic JPEG files (just headers, not real images)."""
    rng = np.random.default_rng(seed)
    written_paths = {}
    for pid, images in images_by_patient.items():
        written_paths[pid] = []
        for img in images:
            # Only write frontal images
            if img["view_position"] in ("AP", "PA"):
                # Create a minimal JPEG-like file with synthetic marker
                img_path = image_dir / f"{img['dicom_id']}.jpg"
                img_path.parent.mkdir(parents=True, exist_ok=True)
                # Write a tiny fake JPEG with clear synthetic marker
                synthetic_content = (
                    b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x01\x00H\x00H\x00\x00"
                    + SYNTHETIC_MARKER.encode()
                    + b"\x00\x00\x00\x00\xff\xd9"
                )
                img_path.write_bytes(synthetic_content)
                written_paths[pid].append(img_path)
    return written_paths


def write_synthetic_metadata(
    patient_ids: List[str],
    study_ids: Dict[str, str],
    images_by_patient: Dict[str, List[Dict[str, Any]]],
    labels: Dict[str, List[Any]],
    findings: List[str],
    metadata_dir: Path,
) -> None:
    """Write synthetic metadata CSV files."""
    metadata_dir.mkdir(parents=True, exist_ok=True)

    # mimic-cxr-2.0.0-split.csv.gz equivalent
    split_rows = []
    for pid in patient_ids:
        # All synthetic patients in "train" partition for dry run
        split_rows.append(f"{pid},{study_ids[pid]},train\n")
    split_file = metadata_dir / "mimic_split_synthetic.csv"
    split_file.write_text("subject_id,study_id,split\n" + "".join(split_rows))

    # mimic-cxr-2.0.0-chexpert.csv.gz equivalent
    chexpert_rows = []
    for pid in patient_ids:
        row = [pid, study_ids[pid]]
        for finding in findings:
            val = labels[finding][patient_ids.index(pid)]
            if isinstance(val, float) and np.isnan(val):
                row.append("")
            else:
                row.append(str(int(val)))
        chexpert_rows.append(",".join(row) + "\n")
    header = "subject_id,study_id," + ",".join(findings) + "\n"
    chexpert_file = metadata_dir / "mimic_chexpert_synthetic.csv"
    chexpert_file.write_text(header + "".join(chexpert_rows))

    # Image metadata
    img_rows = []
    for pid, images in images_by_patient.items():
        for img in images:
            img_rows.append(f"{img['dicom_id']},{pid},{img['study_id']},{img['view_position']},{img['path']}\n")
    img_file = metadata_dir / "mimic_images_synthetic.csv"
    img_file.write_text("dicom_id,subject_id,study_id,ViewPosition,Path\n" + "".join(img_rows))


def write_synthetic_embeddings(embeddings: np.ndarray, embed_dir: Path, patient_ids: List[str]) -> None:
    """Write synthetic embeddings as .npy files."""
    embed_dir.mkdir(parents=True, exist_ok=True)
    # One file per patient (simulating per-image embedding extraction)
    for i, pid in enumerate(patient_ids):
        embed_path = embed_dir / f"{SYNTHETIC_MARKER}{pid}_embed.npy"
        np.save(embed_path, embeddings[i])


def write_manifest(
    protected_root: Path,
    patient_ids: List[str],
    findings: List[str],
    image_dir: Path,
    metadata_dir: Path,
    embed_dir: Path,
    output_dir: Path,
    seed: int,
) -> None:
    """Write a manifest of all generated synthetic data with SHA-256 hashes."""
    manifest = {
        "disclaimer": SYNTHETIC_DISCLAIMER,
        "seed": seed,
        "n_patients": len(patient_ids),
        "findings": findings,
        "protected_root": str(protected_root),
        "directories": {
            "images": str(image_dir),
            "metadata": str(metadata_dir),
            "embeddings": str(embed_dir),
            "outputs": str(output_dir),
        },
        "files": [],
    }

    for dir_path, desc in [(image_dir, "synthetic_image"), (metadata_dir, "synthetic_metadata"), (embed_dir, "synthetic_embedding")]:
        if dir_path.exists():
            for f in sorted(dir_path.rglob("*")):
                if f.is_file():
                    content = f.read_bytes()
                    sha256 = hashlib.sha256(content).hexdigest()
                    manifest["files"].append({
                        "path": str(f.relative_to(protected_root)),
                        "size_bytes": len(content),
                        "sha256": sha256,
                        "type": desc,
                    })

    manifest_path = output_dir / "synthetic_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Manifest written: {manifest_path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate synthetic data for offline security dry run",
        add_help=True,
    )
    parser.add_argument(
        "--protected-root",
        type=str,
        required=True,
        help="Path to protected storage root (e.g., /mnt/research or R:/research)",
    )
    parser.add_argument(
        "--n-patients",
        type=int,
        default=50,
        help="Number of synthetic patients (default: 50)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261120,
        help="Random seed (default: 20261120)",
    )
    parser.add_argument(
        "--findings",
        type=str,
        default="Pleural Effusion,Cardiomegaly,Edema",
        help="Comma-separated findings (default: Pleural Effusion,Cardiomegaly,Edema)",
    )
    args = parser.parse_args()

    protected_root = Path(args.protected_root).resolve()
    if not validate_protected_root(protected_root):
        return 1

    findings = [f.strip() for f in args.findings.split(",")]

    # Create subdirectories under protected root
    image_dir = protected_root / "images"
    metadata_dir = protected_root / "metadata"
    embed_dir = protected_root / "embeddings"
    output_dir = protected_root / "outputs"
    logs_dir = protected_root / "logs"

    for d in [image_dir, metadata_dir, embed_dir, output_dir, logs_dir]:
        d.mkdir(parents=True, exist_ok=True)

    print(f"{SYNTHETIC_DISCLAIMER}")
    print(f"Protected root: {protected_root}")
    print(f"Generating {args.n_patients} synthetic patients...")
    print(f"Findings: {findings}")
    print(f"Seed: {args.seed}")
    print()

    # Generate all synthetic data
    patient_ids = generate_synthetic_patient_ids(args.n_patients, args.seed)
    study_ids = generate_synthetic_study_ids(patient_ids, args.seed + 1)
    images_by_patient = generate_synthetic_dicom_ids(patient_ids, max_images=3, seed=args.seed + 2)
    labels = generate_synthetic_labels(patient_ids, findings, args.seed + 3)
    embeddings = generate_synthetic_embeddings(args.n_patients, seed=args.seed + 4)
    scores = generate_synthetic_scores(patient_ids, findings, args.seed + 5)

    # Write everything
    print("Writing synthetic images...")
    write_synthetic_images(images_by_patient, image_dir, args.seed + 6)

    print("Writing synthetic metadata...")
    write_synthetic_metadata(patient_ids, study_ids, images_by_patient, labels, findings, metadata_dir)

    print("Writing synthetic embeddings...")
    write_synthetic_embeddings(embeddings, embed_dir, patient_ids)

    # Write scores and labels for the workflow test
    scores_file = output_dir / "synthetic_scores.npz"
    np.savez_compressed(scores_file, **{f: scores[f] for f in findings})

    labels_file = output_dir / "synthetic_labels.json"
    # Convert numpy types for JSON
    labels_json = {}
    for f in findings:
        labels_json[f] = [int(v) if not (isinstance(v, float) and np.isnan(v)) else None for v in labels[f]]
    labels_file.write_text(json.dumps(labels_json, indent=2))

    # Write manifest
    write_manifest(protected_root, patient_ids, findings, image_dir, metadata_dir, embed_dir, output_dir, args.seed)

    print()
    print(f"{SYNTHETIC_DISCLAIMER}")
    print(f"Synthetic data generation complete. All files under: {protected_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())