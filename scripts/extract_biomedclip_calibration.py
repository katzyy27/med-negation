#!/usr/bin/env python3
"""Extract BiomedCLIP embeddings for CheXpert-small CALIBRATION partition.

This script extracts frozen image embeddings for all calibration partition
frontal images (one per patient, Option 2 selection). Requires explicit
human authorization to run on real medical images.

Output: /home/ktz/cache/negation_cxr/chexpert/biomedclip_calibration.npz
"""

import argparse
import json
import hashlib
import os
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, List, Tuple
import sys

# Set environment variables BEFORE importing src.constants
# In WSL, use Linux paths; on Windows, use Windows paths
import platform
if platform.system() == "Linux" or "microsoft" in platform.release().lower():
    # Running in WSL
    os.environ.setdefault("DATA_ROOT", "/home/ktz/data")
    os.environ.setdefault("CACHE_ROOT", "/home/ktz/cache/negation_cxr")
else:
    # Running on Windows
    os.environ.setdefault("DATA_ROOT", r"V:\Projects\Medi-Negation\Datasets")
    os.environ.setdefault("CACHE_ROOT", r"V:\Projects\Medi-Negation\cache")

import numpy as np
import pandas as pd
import torch
from PIL import Image

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.constants import (
    chexpert_dir,
    chexpert_train_csv,
    chexpert_findings,
    biomedclip_model,
    biomedclip_embed_dim,
    chexpert_split_seed,
    chexpert_dev_frac,
    chexpert_cal_frac,
    chexpert_cache_dir,
)

from scripts.chexpert_split import (
    extract_patient_id,
    extract_study_id,
    load_chexpert_labels,
    get_all_frontal_images,
    load_split_manifest,
)

from scripts.cache_biomedclip import (
    validate_biomedclip_cache,
    save_biomedclip_cache,
)

from huggingface_hub import snapshot_download
import open_clip
from transformers import AutoTokenizer


# Frozen revision from prereg_amendment_2026-11-07_biomedclip_freeze.md
BIOMEDCLIP_REVISION = "9f341de24bfb00180f1b847274256e9b65a3a32e"
BIOMEDCLIP_REPO_ID = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
BIOMEDBERT_TOKENIZER_REVISION = "d673b8835373c6fa116d6d8006b33d48734e305d"
BIOMEDBERT_TOKENIZER_REPO_ID = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"

# Option 2 selection seed
SELECTION_SEED = 20261106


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


def load_biomedclip_model(device: str, local_dir: str = "~/cache/negation_cxr/biomedclip_snapshot"):
    """Load BiomedCLIP from local snapshot."""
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


def extract_embeddings(
    model,
    preprocess,
    image_paths: List[str],
    device: str,
    batch_size: int = 32,
) -> np.ndarray:
    """Extract normalized image embeddings from BiomedCLIP."""
    embeddings = []
    n_total = len(image_paths)
    n_batches = (n_total + batch_size - 1) // batch_size

    for i in range(n_batches):
        start = i * batch_size
        end = min(start + batch_size, n_total)
        batch_paths = image_paths[start:end]

        batch_images = []
        for path in batch_paths:
            # Path in CSV is like "CheXpert-v1.0-small/train/patient00001/study1/view1_frontal.jpg"
            # chexpert_dir is /home/ktz/data/chexpert/CheXpert-v1.0-small
            # So we need to join chexpert_dir with the relative part after "CheXpert-v1.0-small/"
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

        batch_tensor = torch.stack(batch_images).to(device)
        with torch.no_grad():
            emb = model.encode_image(batch_tensor, normalize=True)
        embeddings.append(emb.cpu().numpy())

        if (i + 1) % 10 == 0 or i == n_batches - 1:
            print(f"  Processed {end}/{n_total} images")

    return np.vstack(embeddings)


def main():
    parser = argparse.ArgumentParser(description="Extract BiomedCLIP embeddings for calibration partition")
    parser.add_argument("--split-file", type=str, required=True, help="Path to split JSON file")
    parser.add_argument("--train-csv", type=str, required=True, help="Path to train.csv")
    parser.add_argument("--output", type=str, required=True, help="Output NPZ path")
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"], help="Device")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--local-dir", type=str, default="~/cache/negation_cxr/biomedclip_snapshot", help="BiomedCLIP local snapshot dir")
    parser.add_argument("--confirm", action="store_true", help="Confirm real data processing")
    args = parser.parse_args()

    if not args.confirm:
        print("ERROR: This script processes REAL medical images.")
        print("You must pass --confirm to authorize real data processing.")
        print("Run with --confirm only after explicit human authorization.")
        sys.exit(1)

    print("=" * 60)
    print("BIOMEDCLIP EXTRACTION - CALIBRATION PARTITION")
    print("=" * 60)
    print(f"Split file: {args.split_file}")
    print(f"Train CSV: {args.train_csv}")
    print(f"Output: {args.output}")
    print(f"Device: {args.device}")
    print(f"Batch size: {args.batch_size}")
    print(f"BiomedCLIP revision: {BIOMEDCLIP_REVISION}")
    print()

    # 1. Load split manifest
    manifest = load_split_manifest(Path(args.split_file))
    cal_ids = manifest["calibration_patient_ids"]
    print(f"Calibration patients: {len(cal_ids)}")

    # 2. Load train labels and filter to calibration partition
    train_df = load_chexpert_labels(Path(args.train_csv))
    train_frontal_all = get_all_frontal_images(train_df)
    cal_df = train_frontal_all[train_frontal_all["patient_id"].isin(cal_ids)].copy()
    print(f"Calibration frontal images (after split): {len(cal_df)}")
    print(f"Calibration frontal patients (after split): {cal_df['patient_id'].nunique()}")

    # 3. Option 2 selection: one image per patient
    selected_paths, selected_studies = select_option2_images(cal_df, cal_ids)
    print(f"Selected images: {len(selected_paths)}")
    assert len(selected_paths) == len(cal_ids), f"Missing selections: {len(cal_ids) - len(selected_paths)}"

    # Build expected image paths list (sorted by patient_id)
    expected_paths = [selected_paths[pid] for pid in sorted(cal_ids) if pid in selected_paths]
    expected_ids = [pid for pid in sorted(cal_ids) if pid in selected_paths]

    # 4. Load BiomedCLIP model
    model, preprocess = load_biomedclip_model(args.device, args.local_dir)

    # 5. Extract embeddings
    print(f"\nExtracting embeddings for {len(expected_paths)} images...")
    embeddings = extract_embeddings(model, preprocess, expected_paths, args.device, args.batch_size)

    # Verify embeddings
    print(f"\nEmbeddings shape: {embeddings.shape}")
    print(f"Expected shape: ({len(expected_paths)}, {biomedclip_embed_dim})")
    assert embeddings.shape == (len(expected_paths), biomedclip_embed_dim)

    # Check normalization
    norms = np.linalg.norm(embeddings, axis=1)
    print(f"Embedding norms: min={norms.min():.6f}, max={norms.max():.6f}, mean={norms.mean():.6f}")
    assert np.allclose(norms, 1.0, atol=1e-5), "Embeddings not L2-normalized"

    # 6. Save cache
    metadata = {
        "split_hash": manifest["split_hash"],
        "selection_seed": SELECTION_SEED,
        "selection_method": "Option2",
        "model_revision": BIOMEDCLIP_REVISION,
        "tokenizer_revision": BIOMEDBERT_TOKENIZER_REVISION,
        "device": args.device,
        "batch_size": args.batch_size,
        "n_patients": len(expected_ids),
        "partition": "calibration",
        # patient_ids and image_paths are saved explicitly in save_biomedclip_cache
    }

    save_biomedclip_cache(
        Path(args.output),
        embeddings.astype(np.float32),
        expected_ids,
        expected_paths,
        biomedclip_model,
        metadata,
    )

    # 7. Validate cache
    print("\nValidating cache...")
    is_valid, msg = validate_biomedclip_cache(
        Path(args.output),
        expected_n_images=len(expected_paths),
        expected_embed_dim=biomedclip_embed_dim,
        expected_image_paths=expected_paths,
    )
    print(f"Cache validation: {'PASSED' if is_valid else 'FAILED'} - {msg}")

    if is_valid:
        print("\nOK CALIBRATION PARTITION EXTRACTION COMPLETE")
    else:
        print("\nFAIL CACHE VALIDATION FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()