"""Med-Negation Retrieval Engine

Unified retrieval engine for COCO exclusion queries with calibrated and conventional retrieval.
"""

import json
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
from PIL import Image

from src.constants import (
    coco_cache_dir,
    clip_cache_name,
    yolo_cache_name,
    clip_model,
    clip_pretrained,
    clip_embed_dim,
    yolo_weights,
    yolo_num_classes,
    FROZEN_CONCEPTS,
)
from src.calibrate import (
    ThresholdGrid,
    run_calibration_single,
    CalibrationResult,
    clopper_pearson_upper_bound,
)
from src.presence_scores import load_clip_cache, load_yolo_cache, validate_cross_cache
from scripts.clip_dev_selection import FROZEN_CONCEPTS as DEV_FROZEN_CONCEPTS, TEMPLATE_A

try:
    import open_clip
except ImportError:
    open_clip = None

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


class QueryType(Enum):
    EXCLUSION = "exclusion"
    POSITIVE = "positive"
    AMBIGUOUS = "ambiguous"
    UNSUPPORTED = "unsupported"


class EvidenceSource(Enum):
    CLIP = "CLIP"
    YOLO = "YOLO"


class RetrievalMode(Enum):
    CONVENTIONAL = "conventional"
    CALIBRATED = "calibrated"


@dataclass
class ParsedQuery:
    """Parsed natural language query."""
    original: str
    query_type: QueryType
    positive_concepts: List[str] = field(default_factory=list)
    excluded_concepts: List[str] = field(default_factory=list)
    is_supported: bool = False
    error_message: Optional[str] = None


@dataclass
class RetrievalResult:
    """Single retrieval result item."""
    image_id: int
    image_path: Path
    scores: Dict[str, float]  # concept -> score
    labels: Dict[str, int]  # concept -> 0/1
    retrieved_conventional: bool = False
    retrieved_calibrated: Dict[str, bool] = field(default_factory=dict)
    rank_conventional: Optional[int] = None
    rank_calibrated: Dict[str, int] = field(default_factory=dict)


@dataclass
class CalibrationInfo:
    """Calibration status for a concept/source/alpha combination."""
    concept: str
    source: str
    alpha: float
    delta: float
    threshold: Optional[float]
    threshold_idx: Optional[int]
    certified: bool
    abstained: bool
    certified_thresholds: List[float]
    failed_thresholds: List[float]
    calibration_n: int
    calibration_positives: int
    yield_at_selected: float
    n_returned_at_selected: int
    n_violations_at_selected: int


@dataclass
class RetrievalSummary:
    """Summary of retrieval run."""
    query: ParsedQuery
    mode: RetrievalMode
    source: EvidenceSource
    alpha: float
    delta: float
    total_images: int
    retrieved_conventional: int
    retrieved_calibrated: Dict[str, int]
    abstained_concepts: List[str]
    calibrated_violations: Dict[str, int]
    calibrated_violation_rates: Dict[str, float]
    calibrated_yields: Dict[str, float]
    calibration_info: Dict[str, CalibrationInfo]


class NegationParser:
    """Rule-based parser for exclusion queries."""

    EXCLUSION_PATTERNS = [
        r"\bno\s+",
        r"\bwithout\s+",
        r"\bexcluding\s+",
        r"\bfree of\s+",
        r"\bfree from\s+",
    ]

    POSITIVE_PATTERNS = [
        r"\bwith\s+",
        r"\bcontaining\s+",
        r"\bshowing\s+",
        r"\bimages? of\s+",
        r"\bphotos? of\s+",
    ]

    def __init__(self, supported_concepts: List[str]):
        self.supported_concepts = set(supported_concepts)
        self.concept_aliases = self._build_aliases()

    def _build_aliases(self) -> Dict[str, str]:
        """Map common aliases to canonical concept names."""
        return {
            "dogs": "dog",
            "buses": "bus",
            "bicycles": "bicycle",
            "horses": "horse",
            "people": "person",
            "persons": "person",
        }

    def parse(self, query: str) -> ParsedQuery:
        """Parse natural language query."""
        query_lower = query.lower().strip()

        # Handle empty query
        if not query_lower:
            return ParsedQuery(
                original=query,
                query_type=QueryType.POSITIVE,
                is_supported=True,
                positive_concepts=[],
                error_message="Empty query - no concepts specified"
            )

        # Check for exclusion patterns
        is_exclusion = False
        excluded_text = ""
        for pattern in self.EXCLUSION_PATTERNS:
            match = re.search(pattern, query_lower)
            if match:
                is_exclusion = True
                excluded_text = query_lower[match.end():].strip()
                break

        # Check for positive patterns
        is_positive = False
        positive_text = ""
        for pattern in self.POSITIVE_PATTERNS:
            match = re.search(pattern, query_lower)
            if match:
                is_positive = True
                positive_text = query_lower[match.end():].strip()
                break

        # Handle ambiguous queries
        if is_exclusion and is_positive:
            return ParsedQuery(
                original=query,
                query_type=QueryType.AMBIGUOUS,
                is_supported=False,
                error_message="Query contains both exclusion and positive patterns"
            )

        if not is_exclusion and not is_positive:
            # Default to positive if no clear pattern
            is_positive = True
            positive_text = query_lower

        # Extract concepts and detect unknown words
        if is_exclusion:
            excluded_concepts, unsupported_excluded = self._extract_concepts_with_unknown(excluded_text)
            supported_excluded = [c for c in excluded_concepts if c in self.supported_concepts]
            unsupported_excluded = [c for c in unsupported_excluded if c not in self.supported_concepts]

            if not supported_excluded:
                return ParsedQuery(
                    original=query,
                    query_type=QueryType.UNSUPPORTED,
                    is_supported=False,
                    error_message=f"No supported concepts found in exclusion. Supported: {', '.join(sorted(self.supported_concepts))}"
                )

            error_msg = f"Unsupported concepts ignored: {', '.join(unsupported_excluded)}" if unsupported_excluded else None
            return ParsedQuery(
                original=query,
                query_type=QueryType.EXCLUSION,
                excluded_concepts=supported_excluded,
                is_supported=True,
                error_message=error_msg
            )

        else:  # positive query
            positive_concepts, unsupported_positive = self._extract_concepts_with_unknown(positive_text)
            supported_positive = [c for c in positive_concepts if c in self.supported_concepts]
            unsupported_positive = [c for c in unsupported_positive if c not in self.supported_concepts]

            if not supported_positive:
                return ParsedQuery(
                    original=query,
                    query_type=QueryType.UNSUPPORTED,
                    is_supported=False,
                    error_message=f"No supported concepts found. Supported: {', '.join(sorted(self.supported_concepts))}"
                )

            return ParsedQuery(
                original=query,
                query_type=QueryType.POSITIVE,
                positive_concepts=supported_positive,
                is_supported=True,
                error_message=f"Unsupported concepts ignored: {', '.join(unsupported_positive)}" if unsupported_positive else None
            )

    def _extract_concepts(self, text: str) -> List[str]:
        """Extract supported concept names from text."""
        concepts, _ = self._extract_concepts_with_unknown(text)
        return concepts

    def _extract_concepts_with_unknown(self, text: str) -> Tuple[List[str], List[str]]:
        """Extract concept names from text, returning both supported and unknown words.

        Returns:
            Tuple of (supported_concepts, unknown_words)
        """
        supported = []
        unknown = []
        text_lower = text.lower()

        # Check for exact matches first
        for concept in self.supported_concepts:
            if re.search(rf"\b{re.escape(concept)}\b", text_lower):
                supported.append(concept)

        # Check aliases
        for alias, canonical in self.concept_aliases.items():
            if re.search(rf"\b{re.escape(alias)}\b", text_lower) and canonical not in supported:
                supported.append(canonical)

        # Extract all words and identify unknown ones
        words = re.findall(r'\b\w+\b', text_lower)
        for word in words:
            if word in self.supported_concepts or word in self.concept_aliases:
                continue
            # Skip common stop words
            if word in {"and", "or", "the", "a", "an", "of", "in", "on", "with", "for", "to", "from", "by", "no", "without", "excluding", "free", "of", "from", "images", "image", "photo", "photos", "picture", "pictures"}:
                continue
            if word not in unknown:
                unknown.append(word)

        return supported, unknown


class RetrievalEngine:
    """Unified retrieval engine for COCO."""

    def __init__(
        self,
        device: str = "cuda",
        calibration_grids_path: Optional[Path] = None,
        calibration_results_path: Optional[Path] = None,
        seed: Optional[int] = 20261107,  # Default to the frozen calibration seed
    ):
        self.device = device
        self.seed = seed
        self.parser = NegationParser(list(FROZEN_CONCEPTS))

        # Load cached scores
        print("Loading cached scores...")
        self.clip_embeddings, self.clip_image_ids = load_clip_cache(
            coco_cache_dir, "clip_image_embeddings.npz"
        )
        self.yolo_scores, self.yolo_image_ids, self.yolo_class_names = load_yolo_cache(
            coco_cache_dir, "yolo_all_class_scores.npz"
        )

        # Validate cross-cache alignment
        cross_val = validate_cross_cache(self.clip_image_ids, self.yolo_image_ids)
        if not cross_val["all_ok"]:
            raise RuntimeError("CLIP and YOLO caches misaligned")

        # Build image_id to index mapping
        self.image_id_to_idx = {img_id: i for i, img_id in enumerate(self.clip_image_ids)}

        # Load COCO annotations for labels
        self._load_labels()

        # Load CLIP model for text embeddings
        if open_clip is None:
            raise ImportError("open_clip not installed")
        self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
            clip_model, pretrained=clip_pretrained, device=device
        )
        self.clip_model.eval()
        self.tokenizer = open_clip.get_tokenizer(clip_model)

        # Precompute CLIP text embeddings for Template A
        self._compute_text_embeddings()

        # Load YOLO model
        if YOLO is None:
            raise ImportError("ultralytics not installed")
        self.yolo_model = YOLO(yolo_weights)
        self.yolo_model.to(device)

        # Load calibration grids if provided
        self.clip_grids = {}
        self.yolo_grids = {}
        if calibration_grids_path and calibration_grids_path.exists():
            self._load_calibration_grids(calibration_grids_path)

        # Load calibration results if provided
        self.calibration_results = {}
        if calibration_results_path and calibration_results_path.exists():
            self._load_calibration_results(calibration_results_path, seed=self.seed)

    def _load_labels(self):
        """Load COCO labels for all images."""
        from pycocotools.coco import COCO
        from src.constants import coco_annotations, coco_image_dir

        coco = COCO(str(coco_annotations))
        cat_ids = coco.getCatIds(catNms=list(FROZEN_CONCEPTS))
        cat_name_to_id = {coco.loadCats(cid)[0]["name"]: cid for cid in cat_ids}

        self.labels = {}
        for concept in FROZEN_CONCEPTS:
            cat_id = cat_name_to_id[concept]
            pos_img_ids = set(coco.getImgIds(catIds=[cat_id]))
            self.labels[concept] = np.array(
                [1 if img_id in pos_img_ids else 0 for img_id in self.clip_image_ids],
                dtype=np.int32
            )

    def _compute_text_embeddings(self):
        """Precompute CLIP text embeddings for Template A."""
        concept_texts_a = [TEMPLATE_A.format(concept=c) for c in FROZEN_CONCEPTS]

        with torch.no_grad():
            tokens = self.tokenizer(concept_texts_a).to(self.device)
            text_emb_a = self.clip_model.encode_text(tokens)
            text_emb_a = text_emb_a / text_emb_a.norm(dim=-1, keepdim=True)
        self.text_emb_a = text_emb_a.cpu().numpy().astype(np.float32)  # (5, 512)

    def _load_calibration_grids(self, path: Path):
        """Load frozen threshold grids."""
        with open(path) as f:
            data = json.load(f)

        for concept, grid_data in data["clip_grids"].items():
            self.clip_grids[concept] = ThresholdGrid(
                values=np.array(grid_data["values"]),
                source=grid_data["source"],
                concept=grid_data["concept"],
                description=grid_data["description"],
            )

        for concept, grid_data in data["yolo_grids"].items():
            self.yolo_grids[concept] = ThresholdGrid(
                values=np.array(grid_data["values"]),
                source=grid_data["source"],
                concept=grid_data["concept"],
                description=grid_data["description"],
            )

    def _load_calibration_results(self, path: Path, seed: Optional[int] = None):
        """Load calibration results.

        If seed is provided, only load results for that seed.
        Keys include seed to distinguish records from different splits.
        """
        with open(path) as f:
            data = json.load(f)

        for item in data["results"]:
            item_seed = item.get("seed")
            if seed is not None and item_seed != seed:
                continue

            key = (item["concept"].lower(), item["source"].upper(), round(float(item["alpha"]), 10), item_seed, round(float(item["calibration"]["delta"]), 10))
            cal = item["calibration"]
            self.calibration_results[key] = CalibrationResult(
                source=cal["source"],
                concept=cal["concept"],
                alpha=cal["alpha"],
                delta=cal["delta"],
                selected_threshold=cal["selected_threshold"],
                selected_threshold_idx=cal["selected_threshold_idx"],
                certified_thresholds=cal["certified_thresholds"],
                failed_thresholds=cal["failed_thresholds"],
                calibration_n=cal["calibration_n"],
                calibration_positives=cal["calibration_positives"],
                yield_at_selected=cal["yield_at_selected"],
                n_returned_at_selected=cal["n_returned_at_selected"],
                n_violations_at_selected=cal["n_violations_at_selected"],
                abstained=cal["abstained"],
            )

    def compute_clip_scores(self, concept: str) -> np.ndarray:
        """Compute CLIP candidate A scores for a concept."""
        return self.clip_embeddings @ self.text_emb_a[list(FROZEN_CONCEPTS).index(concept)]

    def get_yolo_scores(self, concept: str) -> np.ndarray:
        """Get YOLO scores for a concept."""
        try:
            class_idx = self.yolo_class_names.index(concept)
            return self.yolo_scores[:, class_idx]
        except ValueError:
            raise ValueError(f"Concept {concept} not found in YOLO classes")

    def get_scores(self, source: EvidenceSource, concept: str) -> np.ndarray:
        """Get presence scores for a concept from specified source."""
        if source == EvidenceSource.CLIP:
            return self.compute_clip_scores(concept)
        elif source == EvidenceSource.YOLO:
            return self.get_yolo_scores(concept)
        else:
            raise ValueError(f"Unknown source: {source}")

    def get_labels(self, concept: str) -> np.ndarray:
        """Get ground truth labels for a concept."""
        return self.labels[concept]

    def parse_query(self, query: str) -> ParsedQuery:
        """Parse natural language query."""
        return self.parser.parse(query)

    def conventional_retrieval(
        self,
        query: ParsedQuery,
        source: EvidenceSource,
        top_k: int = 50,
    ) -> List[RetrievalResult]:
        """Run conventional retrieval (similarity ranking)."""
        if query.query_type == QueryType.POSITIVE:
            # Positive query: rank by descending similarity to concept
            all_scores = {}
            for concept in query.positive_concepts:
                scores = self.get_scores(source, concept)
                all_scores[concept] = scores

            # Combine scores (max across concepts)
            combined = np.maximum.reduce([all_scores[c] for c in query.positive_concepts])
            ranked_indices = np.argsort(-combined)[:top_k]
        else:  # EXCLUSION
            # Exclusion query: rank by ascending similarity (dissimilar first)
            all_scores = {}
            for concept in query.excluded_concepts:
                scores = self.get_scores(source, concept)
                all_scores[concept] = scores

            # For exclusion, we want LOW scores (dissimilar from excluded concept)
            # Combine by taking max (if any excluded concept is present, penalize)
            combined = np.maximum.reduce([all_scores[c] for c in query.excluded_concepts])
            ranked_indices = np.argsort(combined)[:top_k]

        results = []
        for rank, idx in enumerate(ranked_indices):
            img_id = self.clip_image_ids[idx]
            result = RetrievalResult(
                image_id=img_id,
                image_path=self._get_image_path(img_id),
                scores={c: float(self.get_scores(source, c)[idx]) for c in FROZEN_CONCEPTS},
                labels={c: int(self.labels[c][idx]) for c in FROZEN_CONCEPTS},
                retrieved_conventional=True,
                rank_conventional=rank + 1,
            )
            results.append(result)

        return results

    def _get_frozen_test_indices(self):
        """Reproduce the original COCO calibration/test split."""
        if hasattr(self, "_frozen_test_indices"):
            return self._frozen_test_indices

        from scripts.clip_dev_selection import load_dev_data

        dev_image_ids, _ = load_dev_data()
        dev_set = set(dev_image_ids)

        assert len(dev_set) == 1000
        assert len(self.clip_image_ids) == 5000
        assert len(set(self.clip_image_ids)) == 5000
        assert dev_set.issubset(set(self.clip_image_ids))
        assert np.array_equal(
            self.clip_image_ids, self.yolo_image_ids
        )

        rng = np.random.default_rng(self.seed)
        non_dev_mask = np.array([
            img_id not in dev_set
            for img_id in self.clip_image_ids
        ])
        non_dev_indices = np.where(non_dev_mask)[0]

        assert len(non_dev_indices) == 4000

        rng.shuffle(non_dev_indices)
        cal_indices = non_dev_indices[:2000]
        test_indices = non_dev_indices[2000:]

        assert len(cal_indices) == 2000
        assert len(test_indices) == 2000
        assert not set(cal_indices) & set(test_indices)
        assert not dev_set & set(
            self.clip_image_ids[test_indices]
        )
        assert not dev_set & set(
            self.clip_image_ids[cal_indices]
        )

        self._frozen_cal_indices = cal_indices
        self._frozen_test_indices = test_indices

        return self._frozen_test_indices

    def calibrated_retrieval(
        self,
        query: ParsedQuery,
        source: EvidenceSource,
        alpha: float,
        delta: float,
    ) -> Tuple[List[RetrievalResult], Dict[str, CalibrationInfo]]:
        """Run calibrated retrieval with threshold filtering.

        Uses the frozen seed to select the correct calibration records.
        """
        if query.query_type != QueryType.EXCLUSION:
            raise ValueError("Calibrated retrieval only supported for exclusion queries")

        if (
            len(query.excluded_concepts) != 1
            or getattr(query, "included_concepts", [])
            or getattr(query, "positive_concepts", [])
        ):
            raise ValueError(
                "Calibrated mode supports one exclusion "
                "without additional positive filters."
            )

        source = EvidenceSource(
            getattr(source, "value", source)
        )
        test_indices = self._get_frozen_test_indices()

        calibration_info = {}
        retrieved_per_concept = {}
        concept_results = {}

        # Seed for calibration records - must match the seed used during calibration
        seed = self.seed

        for concept in query.excluded_concepts:
            key = (concept.lower(), source.value.upper(), round(float(alpha), 10), seed, round(float(delta), 10))
            cal_result = self.calibration_results.get(key)

            if cal_result is None:
                raise ValueError(
                    f"Calibration record unavailable: {key!r}. "
                    f"Loaded records: {len(self.calibration_results)}"
                )

            if cal_result.abstained:
                calibration_info[concept] = CalibrationInfo(
                    concept=concept,
                    source=source.value,
                    alpha=alpha,
                    delta=delta,
                    threshold=None,
                    threshold_idx=None,
                    certified=False,
                    abstained=True,
                    certified_thresholds=[],
                    failed_thresholds=[],
                    calibration_n=0,
                    calibration_positives=0,
                    yield_at_selected=0.0,
                    n_returned_at_selected=0,
                    n_violations_at_selected=0,
                )
                continue

            threshold = cal_result.selected_threshold
            scores = self.get_scores(source, concept)
            labels = self.get_labels(concept)

            # Apply threshold: keep images with score <= threshold (dissimilar from excluded concept)
            retrieved_mask = scores[test_indices] <= threshold
            retrieved_indices = test_indices[retrieved_mask]

            n_retrieved = len(retrieved_indices)
            n_violations = int(labels[retrieved_indices].sum()) if n_retrieved > 0 else 0
            violation_rate = n_violations / n_retrieved if n_retrieved > 0 else None
            yield_rate = n_retrieved / len(test_indices)

            calibration_info[concept] = CalibrationInfo(
                concept=concept,
                source=source.value,
                alpha=alpha,
                delta=delta,
                threshold=threshold,
                threshold_idx=cal_result.selected_threshold_idx,
                certified=True,
                abstained=False,
                certified_thresholds=cal_result.certified_thresholds,
                failed_thresholds=cal_result.failed_thresholds,
                calibration_n=cal_result.calibration_n,
                calibration_positives=cal_result.calibration_positives,
                yield_at_selected=cal_result.yield_at_selected,
                n_returned_at_selected=cal_result.n_returned_at_selected,
                n_violations_at_selected=cal_result.n_violations_at_selected,
            )

            # Track retrieved indices per concept
            retrieved_per_concept[concept] = set(retrieved_indices)
            concept_results[concept] = {
                "n_retrieved": n_retrieved,
                "n_violations": n_violations,
                "violation_rate": violation_rate,
                "yield_rate": yield_rate,
            }

        # Build results - one row per retrieved image, with per-concept retrieval status
        # Use union of all retrieved indices for this exclusion query
        all_retrieved = set()
        for indices in retrieved_per_concept.values():
            all_retrieved.update(indices)

        retrieved_indices = sorted(all_retrieved)

        results = []
        for rank, idx in enumerate(retrieved_indices):
            img_id = self.clip_image_ids[idx]
            result = RetrievalResult(
                image_id=img_id,
                image_path=self._get_image_path(img_id),
                scores={c: float(self.get_scores(source, c)[idx]) for c in FROZEN_CONCEPTS},
                labels={c: int(self.labels[c][idx]) for c in FROZEN_CONCEPTS},
                retrieved_calibrated={c: idx in retrieved_per_concept.get(c, set()) for c in FROZEN_CONCEPTS},
                rank_calibrated={c: (list(sorted(retrieved_per_concept.get(c, set()))).index(idx) + 1) if idx in retrieved_per_concept.get(c, set()) else 0 for c in FROZEN_CONCEPTS},
            )
            results.append(result)

        return results, calibration_info

    def _get_image_path(self, image_id: int) -> Path:
        """Get image path from COCO annotations (cached)."""
        if not hasattr(self, '_coco'):
            from pycocotools.coco import COCO
            from src.constants import coco_annotations, coco_image_dir
            self._coco = COCO(str(coco_annotations))
            self._coco_image_dir = coco_image_dir

        img_info = self._coco.loadImgs([int(image_id)])[0]
        return self._coco_image_dir / img_info["file_name"]

    def run_retrieval(
        self,
        query_str: str,
        source: EvidenceSource,
        mode: RetrievalMode,
        alpha: float = 0.10,
        delta: float = 0.10,
        top_k: int = 50,
    ) -> Tuple[ParsedQuery, List[RetrievalResult], Optional[RetrievalSummary]]:
        """Main entry point for retrieval."""
        query = self.parse_query(query_str)

        if not query.is_supported:
            return query, [], None

        mode = RetrievalMode(getattr(mode, "value", mode))
        source = EvidenceSource(getattr(source, "value", source))
        if mode == RetrievalMode.CONVENTIONAL:
            results = self.conventional_retrieval(query, source, top_k)
            summary = RetrievalSummary(
                query=query,
                mode=mode,
                source=source,
                alpha=alpha,
                delta=delta,
                total_images=len(self.clip_image_ids),
                retrieved_conventional=len(results),
                retrieved_calibrated={},
                abstained_concepts=[],
                calibrated_violations={},
                calibrated_violation_rates={},
                calibrated_yields={},
                calibration_info={},
            )
            return query, results, summary

        elif mode == RetrievalMode.CALIBRATED:
            if query.query_type != QueryType.EXCLUSION:
                raise ValueError("Calibrated retrieval only for exclusion queries")

            results, calibration_info = self.calibrated_retrieval(query, source, alpha, delta)

            abstained = [
                c for c, info in calibration_info.items()
                if info.abstained
            ]

            test_n = len(self._get_frozen_test_indices())

            returned_counts = {
                c: sum(
                    bool(r.retrieved_calibrated.get(c, False))
                    for r in results
                )
                for c in calibration_info
            }

            calibrated_violations = {
                c: sum(
                    int(r.labels[c])
                    for r in results
                    if r.retrieved_calibrated.get(c, False)
                )
                for c in calibration_info
            }

            calibrated_violation_rates = {
                c: calibrated_violations[c] / returned_counts[c]
                for c in calibration_info
                if returned_counts[c] > 0
            }

            calibrated_yields = {
                c: returned_counts[c] / test_n
                for c in calibration_info
            }

            summary = RetrievalSummary(
                query=query,
                mode=mode,
                source=source,
                alpha=alpha,
                delta=delta,
                total_images=test_n,
                retrieved_conventional=0,
                retrieved_calibrated=returned_counts,
                abstained_concepts=abstained,
                calibrated_violations=calibrated_violations,
                calibrated_violation_rates=calibrated_violation_rates,
                calibrated_yields=calibrated_yields,
                calibration_info=calibration_info,
            )
            return query, results, summary

        else:
            raise ValueError(f"Unknown mode: {mode}")


def create_engine(
    device: str = "cuda",
    calibration_grids_path: Optional[Path] = None,
    calibration_results_path: Optional[Path] = None,
    seed: Optional[int] = 20261107,
) -> RetrievalEngine:
    """Factory function to create retrieval engine."""
    return RetrievalEngine(
        device=device,
        calibration_grids_path=calibration_grids_path,
        calibration_results_path=calibration_results_path,
        seed=seed,
    )


# Re-export core functions for testing
from src.independent_test_core import apply_label_policy