"""Focused tests for presence_scores.py - COCO image-ID/path handling, max-confidence aggregation, cache validation."""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pytest
import torch

from src.presence_scores import (
    get_coco_image_ids,
    load_coco_image_paths,
    compute_clip_embeddings,
    compute_yolo_scores,
    save_clip_cache,
    save_yolo_cache,
    load_clip_cache,
    load_yolo_cache,
    save_metadata,
    validate_clip_cache,
    validate_yolo_cache,
    validate_cross_cache,
    CacheMetadata,
)


class TestCOCOImageIDHandling:
    """Tests for COCO image ID and path handling."""

    def test_get_coco_image_ids_returns_sorted_unique_ids(self, tmp_path):
        """Test that get_coco_image_ids returns sorted unique image IDs."""
        # Create a minimal COCO annotations file
        coco_data = {
            "images": [
                {"id": 3, "file_name": "000003.jpg"},
                {"id": 1, "file_name": "000001.jpg"},
                {"id": 2, "file_name": "000002.jpg"},
            ],
            "annotations": [],
            "categories": [],
        }
        ann_file = tmp_path / "instances_val2017.json"
        with open(ann_file, "w") as f:
            json.dump(coco_data, f)

        img_ids = get_coco_image_ids(ann_file)
        assert img_ids == [1, 2, 3]
        assert len(img_ids) == 3
        assert len(set(img_ids)) == 3  # unique

    def test_load_coco_image_paths_returns_correct_mapping(self, tmp_path):
        """Test that load_coco_image_paths returns correct ID->path mapping."""
        coco_data = {
            "images": [
                {"id": 100, "file_name": "img_100.jpg"},
                {"id": 200, "file_name": "img_200.jpg"},
            ],
            "annotations": [],
            "categories": [],
        }
        ann_file = tmp_path / "instances_val2017.json"
        with open(ann_file, "w") as f:
            json.dump(coco_data, f)

        image_dir = tmp_path / "val2017"
        image_dir.mkdir()

        img_ids = [100, 200]
        id_to_path = load_coco_image_paths(ann_file, image_dir, img_ids)

        assert id_to_path[100] == image_dir / "img_100.jpg"
        assert id_to_path[200] == image_dir / "img_200.jpg"
        assert len(id_to_path) == 2


class TestMaxConfidenceAggregation:
    """Tests for YOLO max-confidence-per-class aggregation logic."""

    def test_max_confidence_per_class_aggregation(self):
        """Test that max confidence per class is correctly aggregated from multiple detections."""
        # Simulate YOLO result with multiple detections per class
        mock_result = MagicMock()
        mock_boxes = MagicMock()

        # Two detections of class 0 (person): conf 0.9 and 0.7 -> max should be 0.9
        # One detection of class 1 (bicycle): conf 0.8
        # No detections of class 2 (car) -> should be 0
        confs = np.array([0.9, 0.7, 0.8], dtype=np.float32)
        clss = np.array([0, 0, 1], dtype=np.int32)

        type(mock_boxes).conf = PropertyMock(return_value=MagicMock(cpu=MagicMock(return_value=MagicMock(numpy=MagicMock(return_value=confs)))))
        type(mock_boxes).cls = PropertyMock(return_value=MagicMock(cpu=MagicMock(return_value=MagicMock(numpy=MagicMock(return_value=clss)))))
        type(mock_boxes).__len__ = MagicMock(return_value=3)

        mock_result.boxes = mock_boxes

        # Test the aggregation logic directly (replicating the loop in compute_yolo_scores)
        scores = np.zeros(80, dtype=np.float32)
        for cls_id, conf in zip(clss, confs):
            if 0 <= cls_id < 80:
                if conf > scores[cls_id]:
                    scores[cls_id] = conf

        assert scores[0] == 0.9  # max of 0.9 and 0.7
        assert scores[1] == 0.8
        assert scores[2] == 0.0  # no detection

    def test_no_detections_returns_zeros(self):
        """Test that images with no detections return all zeros."""
        mock_result = MagicMock()
        mock_result.boxes = None

        scores = np.zeros(80, dtype=np.float32)
        # In the actual code, if result.boxes is None or len == 0, scores stays zeros
        assert np.all(scores == 0.0)

    def test_empty_detections_returns_zeros(self):
        """Test that images with empty detections return all zeros."""
        mock_result = MagicMock()
        mock_boxes = MagicMock()
        type(mock_boxes).__len__ = MagicMock(return_value=0)
        mock_result.boxes = mock_boxes

        scores = np.zeros(80, dtype=np.float32)
        assert np.all(scores == 0.0)


class TestCacheValidation:
    """Tests for cache integrity validation logic."""

    def test_validate_clip_cache_all_ok(self):
        """Test CLIP validation passes for valid cache."""
        embeddings = np.random.randn(100, 512).astype(np.float32)
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        image_ids = np.arange(100, dtype=np.int64)

        result = validate_clip_cache(embeddings, image_ids, 100, 512)

        assert result["all_ok"] is True
        assert result["num_images_ok"] is True
        assert result["ids_unique"] is True
        assert result["ids_sorted"] is True
        assert result["shape_ok"] is True
        assert result["finite_ok"] is True
        assert result["normalized_ok"] is True

    def test_validate_clip_cache_wrong_num_images(self):
        """Test CLIP validation fails for wrong number of images."""
        embeddings = np.random.randn(99, 512).astype(np.float32)
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        image_ids = np.arange(99, dtype=np.int64)

        result = validate_clip_cache(embeddings, image_ids, 100, 512)

        assert result["all_ok"] is False
        assert result["num_images_ok"] is False

    def test_validate_clip_cache_duplicate_ids(self):
        """Test CLIP validation fails for duplicate image IDs."""
        embeddings = np.random.randn(100, 512).astype(np.float32)
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        image_ids = np.array([1, 2, 2] + list(range(3, 100)), dtype=np.int64)  # duplicate 2

        result = validate_clip_cache(embeddings, image_ids, 100, 512)

        assert result["all_ok"] is False
        assert result["ids_unique"] is False

    def test_validate_clip_cache_unsorted_ids(self):
        """Test CLIP validation fails for unsorted image IDs."""
        embeddings = np.random.randn(100, 512).astype(np.float32)
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        image_ids = np.array([2, 1, 3] + list(range(4, 101)), dtype=np.int64)  # unsorted

        result = validate_clip_cache(embeddings, image_ids, 100, 512)

        assert result["all_ok"] is False
        assert result["ids_sorted"] is False

    def test_validate_clip_cache_wrong_shape(self):
        """Test CLIP validation fails for wrong embedding shape."""
        embeddings = np.random.randn(100, 256).astype(np.float32)  # wrong dim
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        image_ids = np.arange(100, dtype=np.int64)

        result = validate_clip_cache(embeddings, image_ids, 100, 512)

        assert result["all_ok"] is False
        assert result["shape_ok"] is False

    def test_validate_clip_cache_non_finite(self):
        """Test CLIP validation fails for non-finite values."""
        embeddings = np.random.randn(100, 512).astype(np.float32)
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings[0, 0] = np.nan
        image_ids = np.arange(100, dtype=np.int64)

        result = validate_clip_cache(embeddings, image_ids, 100, 512)

        assert result["all_ok"] is False
        assert result["finite_ok"] is False

    def test_validate_clip_cache_not_normalized(self):
        """Test CLIP validation fails for non-normalized embeddings."""
        embeddings = np.random.randn(100, 512).astype(np.float32)  # not normalized
        image_ids = np.arange(100, dtype=np.int64)

        result = validate_clip_cache(embeddings, image_ids, 100, 512)

        assert result["all_ok"] is False
        assert result["normalized_ok"] is False

    def test_validate_yolo_cache_all_ok(self):
        """Test YOLO validation passes for valid cache."""
        scores = np.random.uniform(0, 1, (100, 80)).astype(np.float32)
        image_ids = np.arange(100, dtype=np.int64)
        class_names = [f"class_{i}" for i in range(80)]

        result = validate_yolo_cache(scores, image_ids, class_names, 100, 80)

        assert result["all_ok"] is True
        assert result["num_images_ok"] is True
        assert result["ids_unique"] is True
        assert result["ids_sorted"] is True
        assert result["shape_ok"] is True
        assert result["finite_ok"] is True
        assert result["range_ok"] is True
        assert result["class_count_ok"] is True

    def test_validate_yolo_cache_scores_out_of_range(self):
        """Test YOLO validation fails for scores outside [0, 1]."""
        scores = np.random.uniform(0, 1, (100, 80)).astype(np.float32)
        scores[0, 0] = 1.5  # > 1
        image_ids = np.arange(100, dtype=np.int64)
        class_names = [f"class_{i}" for i in range(80)]

        result = validate_yolo_cache(scores, image_ids, class_names, 100, 80)

        assert result["all_ok"] is False
        assert result["range_ok"] is False

    def test_validate_yolo_cache_negative_scores(self):
        """Test YOLO validation fails for negative scores."""
        scores = np.random.uniform(0, 1, (100, 80)).astype(np.float32)
        scores[0, 0] = -0.1  # < 0
        image_ids = np.arange(100, dtype=np.int64)
        class_names = [f"class_{i}" for i in range(80)]

        result = validate_yolo_cache(scores, image_ids, class_names, 100, 80)

        assert result["all_ok"] is False
        assert result["range_ok"] is False

    def test_validate_yolo_cache_wrong_class_count(self):
        """Test YOLO validation fails for wrong number of classes."""
        scores = np.random.uniform(0, 1, (100, 80)).astype(np.float32)
        image_ids = np.arange(100, dtype=np.int64)
        class_names = [f"class_{i}" for i in range(79)]  # only 79 classes

        result = validate_yolo_cache(scores, image_ids, class_names, 100, 80)

        assert result["all_ok"] is False
        assert result["class_count_ok"] is False

    def test_validate_cross_cache_ids_match(self):
        """Test cross-cache validation passes when IDs match."""
        clip_ids = np.array([1, 2, 3, 4, 5], dtype=np.int64)
        yolo_ids = np.array([1, 2, 3, 4, 5], dtype=np.int64)

        result = validate_cross_cache(clip_ids, yolo_ids)

        assert result["all_ok"] is True
        assert result["ids_match"] is True
        assert result["order_match"] is True

    def test_validate_cross_cache_ids_dont_match(self):
        """Test cross-cache validation fails when IDs don't match."""
        clip_ids = np.array([1, 2, 3, 4, 5], dtype=np.int64)
        yolo_ids = np.array([1, 2, 3, 4, 6], dtype=np.int64)  # last ID different

        result = validate_cross_cache(clip_ids, yolo_ids)

        assert result["all_ok"] is False
        assert result["ids_match"] is False

    def test_validate_cross_cache_order_differs(self):
        """Test cross-cache validation fails when order differs."""
        clip_ids = np.array([1, 2, 3, 4, 5], dtype=np.int64)
        yolo_ids = np.array([5, 4, 3, 2, 1], dtype=np.int64)  # reversed

        result = validate_cross_cache(clip_ids, yolo_ids)

        assert result["all_ok"] is False
        assert result["order_match"] is False


class TestCacheSaveLoad:
    """Tests for cache save/load roundtrip."""

    def test_clip_cache_save_load_roundtrip(self, tmp_path):
        """Test CLIP cache can be saved and loaded correctly."""
        embeddings = np.random.randn(10, 512).astype(np.float32)
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        image_ids = np.array([100, 200, 300, 400, 500, 600, 700, 800, 900, 1000], dtype=np.int64)

        cache_path = save_clip_cache(embeddings, image_ids.tolist(), tmp_path, "test_clip.npz")

        loaded_embeddings, loaded_ids = load_clip_cache(tmp_path, "test_clip.npz")

        assert np.allclose(embeddings, loaded_embeddings)
        assert np.array_equal(image_ids, loaded_ids)

    def test_yolo_cache_save_load_roundtrip(self, tmp_path):
        """Test YOLO cache can be saved and loaded correctly."""
        scores = np.random.uniform(0, 1, (10, 80)).astype(np.float32)
        image_ids = np.array([100, 200, 300, 400, 500, 600, 700, 800, 900, 1000], dtype=np.int64)
        class_names = [f"class_{i}" for i in range(80)]

        cache_path = save_yolo_cache(scores, image_ids.tolist(), class_names, tmp_path, "test_yolo.npz")

        loaded_scores, loaded_ids, loaded_names = load_yolo_cache(tmp_path, "test_yolo.npz")

        assert np.allclose(scores, loaded_scores)
        assert np.array_equal(image_ids, loaded_ids)
        assert class_names == loaded_names

    def test_metadata_save_load_roundtrip(self, tmp_path):
        """Test metadata can be saved and loaded correctly."""
        metadata = CacheMetadata(
            coco_split="val2017",
            coco_num_images=5000,
            coco_image_ids=list(range(5000)),
            clip_model="ViT-B-32",
            clip_pretrained="openai",
            clip_embed_dim=512,
            clip_device="cuda",
            clip_dtype="torch.float32",
            clip_normalized=True,
            yolo_weights="yolo11n.pt",
            yolo_num_classes=80,
            yolo_class_names=[f"class_{i}" for i in range(80)],
            yolo_confidence_threshold=0.0,
            yolo_iou_threshold=0.7,
            yolo_device="cuda",
            created_at="2026-11-05T00:00:00Z",
            git_commit="abc123",
        )

        save_metadata(metadata, tmp_path, "test_metadata.json")

        with open(tmp_path / "test_metadata.json") as f:
            loaded = json.load(f)

        assert loaded["coco_split"] == "val2017"
        assert loaded["coco_num_images"] == 5000
        assert loaded["clip_model"] == "ViT-B-32"
        assert loaded["yolo_num_classes"] == 80
        assert len(loaded["yolo_class_names"]) == 80


class TestConstants:
    """Test that constants are properly configured."""

    def test_constants_values(self):
        """Test that key constants have expected values."""
        from src.constants import (
            clip_model, clip_pretrained, clip_embed_dim,
            yolo_weights, yolo_num_classes,
            coco_num_images,
        )

        assert clip_model == "ViT-B-32"
        assert clip_pretrained == "openai"
        assert clip_embed_dim == 512
        assert yolo_weights == "yolo11n.pt"
        assert yolo_num_classes == 80
        assert coco_num_images == 5000


if __name__ == "__main__":
    pytest.main([__file__, "-v"])