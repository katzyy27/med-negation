"""COCO presence-score caching: CLIP image embeddings and YOLO per-class max confidences.

Implements the Stage A engineering checkpoint for per-image presence scores on COCO val2017.
"""

import json
import os
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from tqdm import tqdm

# open_clip import
try:
    import open_clip
except ImportError:
    open_clip = None

# ultralytics YOLO import
try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

from src.constants import (
    coco_dir,
    coco_image_dir,
    coco_annotations,
    coco_num_images,
    clip_model,
    clip_pretrained,
    clip_embed_dim,
    yolo_weights,
    yolo_num_classes,
    coco_cache_dir,
    clip_cache_name,
    yolo_cache_name,
    cache_metadata_name,
)


@dataclass
class CacheMetadata:
    """Metadata for cached presence scores."""
    # COCO
    coco_split: str = "val2017"
    coco_num_images: int = 0
    coco_image_ids: List[int] = None

    # CLIP
    clip_model: str = ""
    clip_pretrained: str = ""
    clip_embed_dim: int = 0
    clip_device: str = ""
    clip_dtype: str = ""
    clip_normalized: bool = True

    # YOLO
    yolo_weights: str = ""
    yolo_num_classes: int = 0
    yolo_class_names: List[str] = None
    yolo_confidence_threshold: float = 0.0
    yolo_iou_threshold: float = 0.7
    yolo_device: str = ""

    # General
    created_at: str = ""
    git_commit: str = ""

    def __post_init__(self):
        if self.coco_image_ids is None:
            self.coco_image_ids = []
        if self.yolo_class_names is None:
            self.yolo_class_names = []


def get_coco_image_ids(coco_ann_path: Path) -> List[int]:
    """Get sorted COCO image IDs from annotations."""
    coco = COCO(str(coco_ann_path))
    img_ids = sorted(coco.getImgIds())
    return img_ids


def load_coco_image_paths(coco_ann_path: Path, image_dir: Path, img_ids: List[int]) -> Dict[int, Path]:
    """Load mapping from image ID to image file path."""
    coco = COCO(str(coco_ann_path))
    id_to_path = {}
    for img_id in img_ids:
        img_info = coco.loadImgs(img_id)[0]
        file_name = img_info["file_name"]
        id_to_path[img_id] = image_dir / file_name
    return id_to_path


def compute_clip_embeddings(
    image_paths: List[Path],
    model_name: str,
    pretrained: str,
    device: str = "cuda",
    batch_size: int = 32,
) -> np.ndarray:
    """Compute L2-normalized CLIP image embeddings.

    Args:
        image_paths: List of paths to images
        model_name: CLIP model architecture (e.g., "ViT-B-32")
        pretrained: Pretrained weights (e.g., "openai")
        device: Device to run on
        batch_size: Batch size for processing

    Returns:
        Array of shape (N, embed_dim) with L2-normalized embeddings
    """
    if open_clip is None:
        raise ImportError("open_clip not installed")

    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained, device=device
    )
    model.eval()

    embeddings = []

    with torch.no_grad():
        for i in tqdm(range(0, len(image_paths), batch_size), desc="CLIP embeddings"):
            batch_paths = image_paths[i:i + batch_size]
            batch_tensors = []

            for p in batch_paths:
                img = Image.open(p).convert("RGB")
                batch_tensors.append(preprocess(img))

            batch = torch.stack(batch_tensors).to(device)
            emb = model.encode_image(batch)
            emb = emb / emb.norm(dim=-1, keepdim=True)  # L2 normalize
            embeddings.append(emb.cpu().numpy())

    return np.vstack(embeddings).astype(np.float32)


def compute_yolo_scores(
    image_paths: List[Path],
    weights_path: str,
    device: str = "cuda",
    conf_threshold: float = 0.0,
    iou_threshold: float = 0.7,
    batch_size: int = 16,
) -> Tuple[np.ndarray, List[str]]:
    """Compute per-class max detection confidence for each image.

    Args:
        image_paths: List of paths to images
        weights_path: Path to YOLO weights file
        device: Device to run on
        conf_threshold: Confidence threshold for detections
        iou_threshold: IoU threshold for NMS
        batch_size: Batch size for processing

    Returns:
        Tuple of (scores array of shape (N, 80), class_names list of length 80)
    """
    if YOLO is None:
        raise ImportError("ultralytics not installed")

    model = YOLO(weights_path)
    model.to(device)

    # Get class names from model
    class_names = [model.names[i] for i in range(yolo_num_classes)]
    assert len(class_names) == yolo_num_classes, f"Expected {yolo_num_classes} classes, got {len(class_names)}"

    all_scores = []

    with torch.no_grad():
        for i in tqdm(range(0, len(image_paths), batch_size), desc="YOLO detections"):
            batch_paths = [str(p) for p in image_paths[i:i + batch_size]]

            results = model.predict(
                batch_paths,
                conf=conf_threshold,
                iou=iou_threshold,
                device=device,
                verbose=False,
                stream=False,
            )

            for result in results:
                # Initialize scores for all 80 classes to 0
                scores = np.zeros(yolo_num_classes, dtype=np.float32)

                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes
                    confs = boxes.conf.cpu().numpy()
                    clss = boxes.cls.cpu().numpy().astype(int)

                    # Max confidence per class
                    for cls_id, conf in zip(clss, confs):
                        if 0 <= cls_id < yolo_num_classes:
                            if conf > scores[cls_id]:
                                scores[cls_id] = conf

                all_scores.append(scores)

    return np.array(all_scores, dtype=np.float32), class_names


def save_clip_cache(
    embeddings: np.ndarray,
    image_ids: List[int],
    cache_dir: Path,
    cache_name: str,
) -> Path:
    """Save CLIP embeddings cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / cache_name
    np.savez_compressed(
        cache_path,
        embeddings=embeddings,
        image_ids=np.array(image_ids, dtype=np.int64),
    )
    return cache_path


def save_yolo_cache(
    scores: np.ndarray,
    image_ids: List[int],
    class_names: List[str],
    cache_dir: Path,
    cache_name: str,
) -> Path:
    """Save YOLO scores cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / cache_name
    np.savez_compressed(
        cache_path,
        scores=scores,
        image_ids=np.array(image_ids, dtype=np.int64),
        class_names=np.array(class_names, dtype=object),
    )
    return cache_path


def save_metadata(metadata: CacheMetadata, cache_dir: Path, metadata_name: str) -> Path:
    """Save cache metadata."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = cache_dir / metadata_name
    with open(metadata_path, "w") as f:
        json.dump(asdict(metadata), f, indent=2)
    return metadata_path


def load_clip_cache(cache_dir: Path, cache_name: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load CLIP embeddings cache."""
    cache_path = cache_dir / cache_name
    data = np.load(cache_path)
    return data["embeddings"], data["image_ids"]


def load_yolo_cache(cache_dir: Path, cache_name: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load YOLO scores cache."""
    cache_path = cache_dir / cache_name
    data = np.load(cache_path, allow_pickle=True)
    return data["scores"], data["image_ids"], data["class_names"].tolist()


def validate_clip_cache(
    embeddings: np.ndarray,
    image_ids: np.ndarray,
    expected_num_images: int,
    expected_embed_dim: int,
    tolerance: float = 1e-5,
) -> Dict[str, bool]:
    """Validate CLIP cache integrity."""
    results: Dict[str, bool] = {
        "num_images_ok": False,
        "ids_unique": False,
        "ids_sorted": False,
        "shape_ok": False,
        "finite_ok": False,
        "normalized_ok": False,
    }

    # Check number of images
    results["num_images_ok"] = bool(len(image_ids) == expected_num_images)

    # Check IDs unique
    results["ids_unique"] = bool(len(np.unique(image_ids)) == len(image_ids))

    # Check IDs sorted (deterministic ordering)
    results["ids_sorted"] = bool(np.all(image_ids[:-1] <= image_ids[1:]))

    # Check shape
    results["shape_ok"] = bool(embeddings.shape == (expected_num_images, expected_embed_dim))

    # Check all finite
    results["finite_ok"] = bool(np.all(np.isfinite(embeddings)))

    # Check L2 normalization
    norms = np.linalg.norm(embeddings, axis=1)
    results["normalized_ok"] = bool(np.all(np.abs(norms - 1.0) < tolerance))

    results["all_ok"] = all(results.values())
    return results


def validate_yolo_cache(
    scores: np.ndarray,
    image_ids: np.ndarray,
    class_names: List[str],
    expected_num_images: int,
    expected_num_classes: int,
) -> Dict[str, bool]:
    """Validate YOLO cache integrity."""
    results: Dict[str, bool] = {
        "num_images_ok": False,
        "ids_unique": False,
        "ids_sorted": False,
        "shape_ok": False,
        "finite_ok": False,
        "range_ok": False,
        "class_count_ok": False,
    }

    # Check number of images
    results["num_images_ok"] = bool(len(image_ids) == expected_num_images)

    # Check IDs unique
    results["ids_unique"] = bool(len(np.unique(image_ids)) == len(image_ids))

    # Check IDs sorted
    results["ids_sorted"] = bool(np.all(image_ids[:-1] <= image_ids[1:]))

    # Check shape
    results["shape_ok"] = bool(scores.shape == (expected_num_images, expected_num_classes))

    # Check all finite
    results["finite_ok"] = bool(np.all(np.isfinite(scores)))

    # Check scores in [0, 1]
    results["range_ok"] = bool(np.all(scores >= 0.0) and np.all(scores <= 1.0))

    # Check class count
    results["class_count_ok"] = bool(len(class_names) == expected_num_classes)

    results["all_ok"] = all(results.values())
    return results


def validate_cross_cache(
    clip_image_ids: np.ndarray,
    yolo_image_ids: np.ndarray,
) -> Dict[str, any]:
    """Validate that CLIP and YOLO caches have matching image IDs and order."""
    results = {
        "ids_match": False,
        "order_match": False,
    }

    results["ids_match"] = np.array_equal(clip_image_ids, yolo_image_ids)
    results["order_match"] = np.array_equal(clip_image_ids, yolo_image_ids)

    results["all_ok"] = all(results.values())
    return results


def get_git_commit() -> str:
    """Get current git commit hash."""
    try:
        import subprocess
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=str(Path(__file__).resolve().parents[1]),
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return "unknown"


def build_presence_scores(
    force_recompute: bool = False,
    clip_batch_size: int = 32,
    yolo_batch_size: int = 16,
    yolo_conf_threshold: float = 0.0,
    yolo_iou_threshold: float = 0.7,
    device: str = "cuda",
) -> Dict[str, any]:
    """Build or load presence scores for COCO val2017.

    Args:
        force_recompute: If True, recompute even if cache exists
        clip_batch_size: Batch size for CLIP
        yolo_batch_size: Batch size for YOLO
        yolo_conf_threshold: Confidence threshold for YOLO
        yolo_iou_threshold: IoU threshold for YOLO NMS
        device: Device to use

    Returns:
        Dictionary with validation results and cache paths
    """
    from datetime import datetime

    # Ensure cache directory exists
    coco_cache_dir.mkdir(parents=True, exist_ok=True)

    # Check if caches exist
    clip_cache_path = coco_cache_dir / clip_cache_name
    yolo_cache_path = coco_cache_dir / yolo_cache_name
    metadata_path = coco_cache_dir / cache_metadata_name

    if not force_recompute and clip_cache_path.exists() and yolo_cache_path.exists() and metadata_path.exists():
        print("Loading existing caches...")
        clip_embeddings, clip_image_ids = load_clip_cache(coco_cache_dir, clip_cache_name)
        yolo_scores, yolo_image_ids, yolo_class_names = load_yolo_cache(coco_cache_dir, yolo_cache_name)

        with open(metadata_path) as f:
            metadata = json.load(f)

        # Validate
        clip_val = validate_clip_cache(clip_embeddings, clip_image_ids, coco_num_images, clip_embed_dim)
        yolo_val = validate_yolo_cache(yolo_scores, yolo_image_ids, yolo_class_names, coco_num_images, yolo_num_classes)
        cross_val = validate_cross_cache(clip_image_ids, yolo_image_ids)

        return {
            "clip_embeddings": clip_embeddings,
            "clip_image_ids": clip_image_ids,
            "yolo_scores": yolo_scores,
            "yolo_image_ids": yolo_image_ids,
            "yolo_class_names": yolo_class_names,
            "metadata": metadata,
            "clip_validation": clip_val,
            "yolo_validation": yolo_val,
            "cross_validation": cross_val,
            "cache_hit": True,
        }

    print("Building presence scores from scratch...")

    # Get COCO image IDs
    print("Loading COCO annotations...")
    image_ids = get_coco_image_ids(coco_annotations)
    print(f"Found {len(image_ids)} images")

    # Load image paths
    id_to_path = load_coco_image_paths(coco_annotations, coco_image_dir, image_ids)
    image_paths = [id_to_path[img_id] for img_id in image_ids]

    # Verify all images exist
    missing = [p for p in image_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} images, e.g., {missing[0]}")

    # Compute CLIP embeddings
    print(f"Computing CLIP embeddings with {clip_model}/{clip_pretrained} on {device}...")
    clip_embeddings = compute_clip_embeddings(
        image_paths,
        clip_model,
        clip_pretrained,
        device=device,
        batch_size=clip_batch_size,
    )

    # Save CLIP cache
    save_clip_cache(clip_embeddings, image_ids, coco_cache_dir, clip_cache_name)
    print(f"Saved CLIP cache to {clip_cache_path}")

    # Compute YOLO scores
    print(f"Computing YOLO scores with {yolo_weights} on {device}...")
    yolo_scores, yolo_class_names = compute_yolo_scores(
        image_paths,
        yolo_weights,
        device=device,
        conf_threshold=yolo_conf_threshold,
        iou_threshold=yolo_iou_threshold,
        batch_size=yolo_batch_size,
    )

    # Save YOLO cache
    save_yolo_cache(yolo_scores, image_ids, yolo_class_names, coco_cache_dir, yolo_cache_name)
    print(f"Saved YOLO cache to {yolo_cache_path}")

    # Build and save metadata
    metadata = CacheMetadata(
        coco_split="val2017",
        coco_num_images=len(image_ids),
        coco_image_ids=image_ids,
        clip_model=clip_model,
        clip_pretrained=clip_pretrained,
        clip_embed_dim=clip_embed_dim,
        clip_device=device,
        clip_dtype=str(torch.get_default_dtype()),
        clip_normalized=True,
        yolo_weights=yolo_weights,
        yolo_num_classes=yolo_num_classes,
        yolo_class_names=yolo_class_names,
        yolo_confidence_threshold=yolo_conf_threshold,
        yolo_iou_threshold=yolo_iou_threshold,
        yolo_device=device,
        created_at=datetime.utcnow().isoformat() + "Z",
        git_commit=get_git_commit(),
    )
    save_metadata(metadata, coco_cache_dir, cache_metadata_name)
    print(f"Saved metadata to {metadata_path}")

    # Validate
    clip_val = validate_clip_cache(clip_embeddings, np.array(image_ids), coco_num_images, clip_embed_dim)
    yolo_val = validate_yolo_cache(yolo_scores, np.array(image_ids), yolo_class_names, coco_num_images, yolo_num_classes)
    cross_val = validate_cross_cache(np.array(image_ids), np.array(image_ids))

    return {
        "clip_embeddings": clip_embeddings,
        "clip_image_ids": np.array(image_ids),
        "yolo_scores": yolo_scores,
        "yolo_image_ids": np.array(image_ids),
        "yolo_class_names": yolo_class_names,
        "metadata": asdict(metadata),
        "clip_validation": clip_val,
        "yolo_validation": yolo_val,
        "cross_validation": cross_val,
        "cache_hit": False,
    }


def main():
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Build COCO presence scores cache")
    parser.add_argument("--force", action="store_true", help="Force recompute even if cache exists")
    parser.add_argument("--clip-batch-size", type=int, default=32, help="CLIP batch size")
    parser.add_argument("--yolo-batch-size", type=int, default=16, help="YOLO batch size")
    parser.add_argument("--yolo-conf", type=float, default=0.0, help="YOLO confidence threshold")
    parser.add_argument("--yolo-iou", type=float, default=0.7, help="YOLO IoU threshold")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda or cpu)")
    args = parser.parse_args()

    result = build_presence_scores(
        force_recompute=args.force,
        clip_batch_size=args.clip_batch_size,
        yolo_batch_size=args.yolo_batch_size,
        yolo_conf_threshold=args.yolo_conf,
        yolo_iou_threshold=args.yolo_iou,
        device=args.device,
    )

    # Print validation summary
    print("\n=== VALIDATION SUMMARY ===")
    print(f"Cache hit: {result['cache_hit']}")
    print(f"\nCLIP validation:")
    for k, v in result["clip_validation"].items():
        print(f"  {k}: {v}")
    print(f"\nYOLO validation:")
    for k, v in result["yolo_validation"].items():
        print(f"  {k}: {v}")
    print(f"\nCross-cache validation:")
    for k, v in result["cross_validation"].items():
        print(f"  {k}: {v}")

    all_ok = (
        result["clip_validation"]["all_ok"]
        and result["yolo_validation"]["all_ok"]
        and result["cross_validation"]["all_ok"]
    )
    print(f"\nALL VALIDATIONS PASSED: {all_ok}")

    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()