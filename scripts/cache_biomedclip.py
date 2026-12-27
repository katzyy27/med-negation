#!/usr/bin/env python3
"""BiomedCLIP embedding cache for CheXpert-small.

Extracts frozen image embeddings for all CheXpert-small frontal images.
Caches to disk with validation. Does NOT download model weights or run real
medical images without authorization - this is the interface definition.
"""

import argparse
import json
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import sys

import numpy as np
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.constants import (
    chexpert_dir,
    chexpert_train_csv,
    chexpert_valid_csv,
    chexpert_cache_dir,
    biomedclip_model,
    biomedclip_embed_dim,
    chexpert_findings,
)


def extract_patient_id(path: str) -> str:
    """Extract patient ID from CheXpert image path."""
    import re
    match = re.search(r"patient(\d+)", path)
    if not match:
        raise ValueError(f"Could not extract patient ID from {path}")
    return match.group(1)


def extract_study_id(path: str) -> str:
    """Extract study ID from CheXpert image path."""
    import re
    match = re.search(r"study(\d+)", path)
    if not match:
        raise ValueError(f"Could not extract study ID from {path}")
    return match.group(1)


def load_chexpert_labels(csv_path: Path) -> pd.DataFrame:
    """Load CheXpert labels CSV and add patient/study IDs."""
    df = pd.read_csv(csv_path)
    df["patient_id"] = df["Path"].apply(extract_patient_id)
    df["study_id"] = df["Path"].apply(extract_study_id)
    return df


def get_frontal_images(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to frontal images only."""
    return df[df["Frontal/Lateral"] == "Frontal"].copy()


def compute_file_hashes(image_paths: List[str]) -> str:
    """Compute deterministic hash of image file paths for cache validation."""
    hash_obj = hashlib.sha256()
    for path in sorted(image_paths):
        hash_obj.update(path.encode())
    return hash_obj.hexdigest()[:16]


def validate_biomedclip_cache(
    cache_path: Path,
    expected_n_images: int,
    expected_embed_dim: int,
    expected_image_paths: List[str],
) -> Tuple[bool, str]:
    """
    Validate BiomedCLIP cache file.

    Returns:
        (is_valid, message)
    """
    if not cache_path.exists():
        return False, "Cache file does not exist"

    try:
        data = np.load(cache_path, allow_pickle=False)
    except Exception as e:
        return False, f"Failed to load cache: {e}"

    # Check required keys
    required_keys = ["embeddings", "image_ids", "image_paths"]
    for key in required_keys:
        if key not in data:
            return False, f"Missing key in cache: {key}"

    embeddings = data["embeddings"]
    image_ids = data["image_ids"]
    image_paths = data["image_paths"]

    # Check embeddings shape
    if embeddings.shape != (expected_n_images, expected_embed_dim):
        return False, f"Embeddings shape mismatch: got {embeddings.shape}, expected ({expected_n_images}, {expected_embed_dim})"

    # Check finiteness
    if not np.all(np.isfinite(embeddings)):
        return False, "Embeddings contain non-finite values"

    # Check L2 normalization
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-5):
        return False, f"Embeddings not L2-normalized: norm range [{norms.min():.6f}, {norms.max():.6f}]"

    # Check image IDs count and uniqueness
    if len(image_ids) != expected_n_images:
        return False, f"Image ID count mismatch: got {len(image_ids)}, expected {expected_n_images}"
    if len(np.unique(image_ids)) != expected_n_images:
        return False, "Duplicate image IDs in cache"

    # Check image paths match
    if list(image_paths) != expected_image_paths:
        return False, "Image paths in cache do not match expected paths"

    # Check image path hash
    expected_hash = compute_file_hashes(expected_image_paths)
    if "path_hash" in data:
        if data["path_hash"] != expected_hash:
            return False, f"Path hash mismatch: got {data['path_hash']}, expected {expected_hash}"

    return True, "All validations passed"


def save_biomedclip_cache(
    cache_path: Path,
    embeddings: np.ndarray,
    image_ids: List[str],
    image_paths: List[str],
    model_name: str,
    metadata: Dict,
) -> None:
    """Save BiomedCLIP cache with metadata."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    path_hash = compute_file_hashes(image_paths)

    np.savez_compressed(
        cache_path,
        embeddings=embeddings.astype(np.float32),
        image_ids=np.array(image_ids, dtype=object),
        image_paths=np.array(image_paths, dtype=object),
        model_name=model_name,
        path_hash=path_hash,
        created_at=datetime.utcnow().isoformat() + "Z",
        embed_dim=embeddings.shape[1],
        n_images=embeddings.shape[0],
        **metadata,
    )

    print(f"Saved BiomedCLIP cache to {cache_path}")
    print(f"  Embeddings shape: {embeddings.shape}")
    print(f"  Path hash: {path_hash}")


def load_biomedclip_cache(cache_path: Path) -> Tuple[np.ndarray, List[str], List[str], Dict]:
    """Load BiomedCLIP cache and return embeddings, image_ids, image_paths, metadata."""
    data = np.load(cache_path, allow_pickle=False)

    embeddings = data["embeddings"]
    image_ids = data["image_ids"].tolist()
    image_paths = data["image_paths"].tolist()

    metadata = {}
    for key in data.keys():
        if key not in ["embeddings", "image_ids", "image_paths"]:
            val = data[key]
            if isinstance(val, np.ndarray):
                metadata[key] = val.item() if val.ndim == 0 else val.tolist()
            else:
                metadata[key] = val

    return embeddings, image_ids, image_paths, metadata


def get_all_frontal_image_paths() -> Tuple[List[str], List[str], List[str]]:
    """Get all frontal image paths from train and valid sets.

    Returns:
        (train_frontal_paths, valid_frontal_paths, all_frontal_paths)
    """
    train_df = load_chexpert_labels(chexpert_train_csv)
    valid_df = load_chexpert_labels(chexpert_valid_csv)

    train_frontal = get_frontal_images(train_df)
    valid_frontal = get_frontal_images(valid_df)

    train_paths = train_frontal["Path"].tolist()
    valid_paths = valid_frontal["Path"].tolist()
    all_paths = train_paths + valid_paths

    return train_paths, valid_paths, all_paths


def main():
    parser = argparse.ArgumentParser(description="BiomedCLIP cache for CheXpert-small")
    parser.add_argument("--cache-path", type=str, help="Output cache path")
    parser.add_argument("--validate-only", action="store_true", help="Only validate existing cache")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    args = parser.parse_args()

    print("BiomedCLIP CheXpert-small cache interface")
    print("=" * 50)

    # Get all image paths
    train_paths, valid_paths, all_paths = get_all_frontal_image_paths()

    print(f"Train frontal images: {len(train_paths)}")
    print(f"Valid frontal images: {len(valid_paths)}")
    print(f"Total frontal images: {len(all_paths)}")

    cache_path = Path(args.cache_path) if args.cache_path else chexpert_cache_dir / "biomedclip_embeddings.npz"

    if args.validate_only:
        if not cache_path.exists():
            print(f"Cache not found at {cache_path}")
            return

        is_valid, msg = validate_biomedclip_cache(
            cache_path,
            expected_n_images=len(all_paths),
            expected_embed_dim=biomedclip_embed_dim,
            expected_image_paths=all_paths,
        )
        print(f"Validation: {'PASSED' if is_valid else 'FAILED'} - {msg}")
        return

    print(f"\nCache path: {cache_path}")
    print(f"Model: {biomedclip_model}")
    print(f"Embed dim: {biomedclip_embed_dim}")
    print()
    print("This is the cache interface. Real extraction requires:")
    print("1. BiomedCLIP model download (authorized separately)")
    print("2. CheXpert-small images accessible at ~/data/chexpert/CheXpert-v1.0-small")
    print("3. GPU for batch processing")
    print()
    print("Example extraction code (NOT RUN HERE):")
    print("""
    import open_clip
    import torch
    from torchvision import transforms
    from PIL import Image

    model, _, preprocess = open_clip.create_model_and_transforms(
        biomedclip_model, pretrained='hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
    )
    model.eval()
    model.to(device)

    embeddings = []
    for batch_paths in batches(all_paths, batch_size):
        images = [preprocess(Image.open(chexpert_dir / p).convert('RGB')) for p in batch_paths]
        batch = torch.stack(images).to(device)
        with torch.no_grad():
            emb = model.encode_image(batch)
            emb = emb / emb.norm(dim=-1, keepdim=True)
        embeddings.append(emb.cpu().numpy())

    embeddings = np.vstack(embeddings)
    save_biomedclip_cache(cache_path, embeddings, all_ids, all_paths, biomedclip_model, {})
    """)


if __name__ == "__main__":
    main()