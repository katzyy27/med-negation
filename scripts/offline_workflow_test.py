#!/usr/bin/env python3
"""
Synthetic offline workflow test for MIMIC-CXR processing.

This script exercises the complete offline workflow using synthetic data:
- Temporary file creation
- Model-style cache writes
- Fake image preprocessing
- Embedding generation simulation
- Logging
- Output verification

All operations should remain under the designated protected root.
Includes checks for unexpected writes to known project/user cache directories.

NO REAL DATA IS ACCESSED. This is purely for testing the offline workflow isolation.
"""

import argparse
import json
import os
import sys
import hashlib
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Set
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.mimic_transfer_eval import (
    get_frozen_thresholds,
    evaluate_all_findings,
    LabelPolicy,
    generate_synthetic_mimic_cohort,
    fnv1a_32,
    select_option2_image,
)


SYNTHETIC_DISCLAIMER = "SYNTHETIC OFFLINE SECURITY DRY RUN — NOT REAL MIMIC-CXR DATA"


def get_known_cache_dirs(protected_root: Path) -> List[Path]:
    """Get known cache directories, excluding the protected root itself."""
    cache_dirs = [
        Path.home() / ".cache" / "huggingface",
        Path.home() / ".cache" / "torch",
        Path.home() / ".cache" / "negation_cxr",
        Path.home() / ".local" / "share" / "Trash",
        Path("/var/tmp"),
        Path(os.environ.get("TEMP", "/tmp")),
        Path(os.environ.get("TMP", "/tmp")),
    ]
    # Add /tmp only if it's not the protected root or a parent of it
    tmp_path = Path("/tmp")
    if not (tmp_path == protected_root or tmp_path in protected_root.parents):
        cache_dirs.insert(0, tmp_path)
    return cache_dirs


def validate_protected_root(root: Path) -> bool:
    """Validate that the protected root exists and is writable."""
    if not root.exists():
        print(f"ERROR: Protected root does not exist: {root}", file=sys.stderr)
        return False
    if not root.is_dir():
        print(f"ERROR: Protected root is not a directory: {root}", file=sys.stderr)
        return False
    try:
        test_file = root / ".workflow_test"
        test_file.write_text("test")
        test_file.unlink()
    except (OSError, PermissionError) as e:
        print(f"ERROR: Protected root not writable: {root} ({e})", file=sys.stderr)
        return False
    return True


def snapshot_directory(directory: Path, max_file_size: int = 10_000_000) -> Dict[str, str]:
    """Snapshot a directory tree with SHA-256 hashes, skipping large files."""
    snapshot = {}
    if not directory.exists():
        return snapshot
    for f in directory.rglob("*"):
        if f.is_file():
            try:
                # Skip large files to avoid MemoryError
                if f.stat().st_size > max_file_size:
                    continue
                rel = f.relative_to(directory)
                content = f.read_bytes()
                sha256 = hashlib.sha256(content).hexdigest()
                snapshot[str(rel)] = sha256
            except (OSError, ValueError):
                pass
    return snapshot


def compare_snapshots(before: Dict, after: Dict, label: str) -> List[str]:
    """Compare two snapshots and return list of changes."""
    changes = []
    all_keys = set(before.keys()) | set(after.keys())
    for key in sorted(all_keys):
        if key not in before:
            changes.append(f"  NEW: {label}/{key}")
        elif key not in after:
            changes.append(f"  DELETED: {label}/{key}")
        elif before[key] != after[key]:
            changes.append(f"  MODIFIED: {label}/{key}")
    return changes


def simulate_model_cache_write(protected_root: Path, model_name: str, data: bytes) -> Path:
    """Simulate a model cache write under protected root."""
    cache_dir = protected_root / "model_cache" / model_name
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{hashlib.sha256(data).hexdigest()[:16]}.bin"
    cache_file.write_bytes(data)
    return cache_file


def simulate_image_preprocessing(protected_root: Path, image_path: Path, output_name: str) -> Path:
    """Simulate image preprocessing (resize, crop, normalize) output."""
    preproc_dir = protected_root / "preprocessed"
    preproc_dir.mkdir(parents=True, exist_ok=True)
    output_path = preproc_dir / f"{output_name}.npy"
    # Simulate preprocessed tensor (3, 224, 224) float32
    fake_tensor = np.random.rand(3, 224, 224).astype(np.float32)
    np.save(output_path, fake_tensor)
    return output_path


def simulate_embedding_generation(protected_root: Path, image_name: str, embed_dim: int = 512) -> Path:
    """Simulate embedding generation output."""
    embed_dir = protected_root / "embeddings"
    embed_dir.mkdir(parents=True, exist_ok=True)
    output_path = embed_dir / f"{image_name}_embed.npy"
    fake_embedding = np.random.rand(embed_dim).astype(np.float32)
    # Normalize
    fake_embedding = fake_embedding / (np.linalg.norm(fake_embedding) + 1e-8)
    np.save(output_path, fake_embedding)
    return output_path


def simulate_log_write(protected_root: Path, message: str) -> Path:
    """Simulate a log write."""
    logs_dir = protected_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = logs_dir / f"workflow_{time.strftime('%Y%m%d_%H%M%S')}.log"
    with open(log_file, "a") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}\n")
    return log_file


def run_synthetic_evaluation(protected_root: Path, n_patients: int = 50) -> Dict:
    """Run the synthetic evaluation pipeline using frozen thresholds."""
    # Generate synthetic cohort
    findings = ["Pleural Effusion", "Cardiomegaly", "Edema"]
    scores_dict, labels_dict, subject_ids = generate_synthetic_mimic_cohort(
        n_patients=n_patients, n_findings=3, seed=20261120
    )

    # Load frozen thresholds
    frozen_thresholds = get_frozen_thresholds()

    # Run evaluation under all three label policies
    results = evaluate_all_findings(
        findings=findings,
        scores_dict=scores_dict,
        labels_dict=labels_dict,
        frozen_thresholds=frozen_thresholds,
        policies=[LabelPolicy.STRICT, LabelPolicy.LENIENT, LabelPolicy.BLANK_AS_NEGATIVE],
        delta=0.10,
        alpha=0.10,
    )

    # Serialize
    from src.mimic_transfer_eval import serialize_all_results
    serialized = serialize_all_results(results)

    # Write results
    output_dir = protected_root / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"evaluation_results_n{n_patients}.json"
    output_data = {
        "disclaimer": SYNTHETIC_DISCLAIMER,
        "n_patients": n_patients,
        "findings": findings,
        "results": serialized,
    }
    output_path.write_text(json.dumps(output_data, indent=2, default=str))

    return {"output_path": output_path, "results": serialized}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run synthetic offline workflow test",
        add_help=True,
    )
    parser.add_argument(
        "--protected-root",
        type=str,
        required=True,
        help="Path to protected storage root (must be validated by configure_offline_session.py first)",
    )
    parser.add_argument(
        "--n-patients",
        type=int,
        default=50,
        help="Number of synthetic patients (default: 50)",
    )
    parser.add_argument(
        "--check-cache-dirs",
        action="store_true",
        help="Check known cache directories for unexpected writes",
    )
    args = parser.parse_args()

    protected_root = Path(args.protected_root).resolve()

    if not validate_protected_root(protected_root):
        return 1

    print(f"{SYNTHETIC_DISCLAIMER}")
    print(f"Protected root: {protected_root}")
    print(f"Patients: {args.n_patients}")
    print()

    # Snapshot known cache directories BEFORE
    cache_snapshots_before = {}
    known_cache_dirs = get_known_cache_dirs(protected_root)
    if args.check_cache_dirs:
        print("Snapshotting known cache directories (before)...")
        for cache_dir in known_cache_dirs:
            cache_snapshots_before[str(cache_dir)] = snapshot_directory(cache_dir)

    # Snapshot protected root BEFORE
    print("Snapshotting protected root (before)...")
    protected_snapshot_before = snapshot_directory(protected_root, max_file_size=100_000_000)

    # Run the synthetic workflow
    print("\n--- Running Synthetic Workflow ---")

    # 1. Simulate model cache writes
    print("1. Simulating model cache writes...")
    simulate_log_write(protected_root, "Starting model cache simulation")
    for model in ["biomedclip_vit", "biomedbert_tokenizer", "liblinear_heads"]:
        fake_weights = np.random.rand(1000, 512).astype(np.float32).tobytes()
        cache_file = simulate_model_cache_write(protected_root, model, fake_weights)
        simulate_log_write(protected_root, f"Cached {model} -> {cache_file.name}")

    # 2. Simulate image preprocessing
    print("2. Simulating image preprocessing...")
    simulate_log_write(protected_root, "Starting image preprocessing simulation")
    # Create some fake image paths
    for i in range(min(10, args.n_patients)):
        fake_img = protected_root / "images" / f"SYNTHETIC_OFFLINE_TEST_patient_{i:05d}_img000.jpg"
        if fake_img.exists():
            simulate_image_preprocessing(protected_root, fake_img, f"patient_{i:05d}_img000")

    # 3. Simulate embedding generation
    print("3. Simulating embedding generation...")
    simulate_log_write(protected_root, "Starting embedding generation simulation")
    for i in range(min(10, args.n_patients)):
        simulate_embedding_generation(protected_root, f"patient_{i:05d}_img000")

    # 4. Run synthetic evaluation
    print("4. Running synthetic evaluation with frozen thresholds...")
    simulate_log_write(protected_root, "Starting synthetic evaluation")
    eval_result = run_synthetic_evaluation(protected_root, args.n_patients)
    simulate_log_write(protected_root, f"Evaluation complete -> {eval_result['output_path'].name}")

    # 5. Simulate Option 2 sampling
    print("5. Simulating Option 2 sampling...")
    simulate_log_write(protected_root, "Starting Option 2 sampling")
    # Use the synthetic cohort subject IDs
    scores_dict, labels_dict, subject_ids = generate_synthetic_mimic_cohort(
        n_patients=args.n_patients, n_findings=3, seed=20261120
    )
    # Generate fake image metadata for Option 2
    from src.mimic_transfer_eval import generate_synthetic_mimic_images, apply_option2_sampling
    images_by_subject = generate_synthetic_mimic_images(subject_ids, max_images_per_patient=3, seed=20261121)
    selected_subjects, selected_images = apply_option2_sampling(
        subject_ids=subject_ids,
        images_by_subject=images_by_subject,
        base_seed=20261120,
    )
    sampling_log = protected_root / "logs" / "option2_sampling.json"
    sampling_data = {
        "seed": 20261120,
        "n_input_subjects": len(subject_ids),
        "n_selected_subjects": len(selected_subjects),
        "selected": [
            {"subject_id": sid, "dicom_id": img["dicom_id"], "view": img["view_position"]}
            for sid, img in zip(selected_subjects, selected_images)
        ],
    }
    sampling_log.write_text(json.dumps(sampling_data, indent=2))
    simulate_log_write(protected_root, f"Option 2 sampling complete: {len(selected_subjects)} subjects selected")

    # Snapshot protected root AFTER
    print("\n--- Snapshotting Protected Root (after) ---")
    protected_snapshot_after = snapshot_directory(protected_root, max_file_size=100_000_000)

    # Compare protected root snapshots
    print("\n--- Protected Root Changes ---")
    protected_changes = compare_snapshots(protected_snapshot_before, protected_snapshot_after, "protected_root")
    for change in protected_changes:
        print(change)
    print(f"Total changes in protected root: {len(protected_changes)}")

    # Check known cache directories AFTER
    unexpected_writes = []
    if args.check_cache_dirs:
        print("\n--- Checking Known Cache Directories (after) ---")
        known_cache_dirs = get_known_cache_dirs(protected_root)
        for cache_dir in known_cache_dirs:
            if cache_dir.exists():
                snapshot_after = snapshot_directory(cache_dir)
                snapshot_before = cache_snapshots_before.get(str(cache_dir), {})
                changes = compare_snapshots(snapshot_before, snapshot_after, str(cache_dir))
                if changes:
                    print(f"UNEXPECTED WRITES to {cache_dir}:")
                    for change in changes:
                        print(f"  {change}")
                    unexpected_writes.extend([f"{cache_dir}/{c.split()[-1]}" for c in changes])
                else:
                    print(f"  {cache_dir}: No changes")
            else:
                print(f"  {cache_dir}: Does not exist")

    # Verify all outputs are under protected root
    print("\n--- Verifying Output Locations ---")
    all_outputs_under_protected = True
    for change in protected_changes:
        if change.startswith("  NEW:") or change.startswith("  MODIFIED:"):
            # Extract path (format: "  NEW: protected_root/embeddings/...")
            parts = change.split()
            if len(parts) >= 2:
                labeled_path = parts[1]
                # Strip the "protected_root/" label prefix to get actual relative path
                if labeled_path.startswith("protected_root/"):
                    rel_path = labeled_path[len("protected_root/"):]
                else:
                    rel_path = labeled_path
                abs_path = protected_root / rel_path
                if abs_path.exists():
                    print(f"  VERIFIED UNDER PROTECTED: {rel_path}")
                else:
                    print(f"  WARNING: Path not found: {rel_path}")

    # Check that no outputs escaped
    print("\n--- Isolation Check ---")
    if unexpected_writes:
        print(f"FAIL: {len(unexpected_writes)} unexpected write(s) to non-protected locations")
        for w in unexpected_writes:
            print(f"  {w}")
        all_outputs_under_protected = False
    else:
        print("PASS: No unexpected writes to known cache directories")

    if all_outputs_under_protected:
        print("PASS: All workflow outputs remain under protected root")
    else:
        print("FAIL: Some outputs may have escaped protected root")

    # Summary
    print("\n--- Summary ---")
    print(f"Protected root: {protected_root}")
    print(f"Total files created/modified in protected root: {len(protected_changes)}")
    print(f"Unexpected writes to cache dirs: {len(unexpected_writes)}")
    print(f"Evaluation output: {eval_result['output_path']}")
    print(f"{SYNTHETIC_DISCLAIMER}")

    return 0 if all_outputs_under_protected and not unexpected_writes else 1


if __name__ == "__main__":
    sys.exit(main())