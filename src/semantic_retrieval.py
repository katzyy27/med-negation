"""Semantic negation retrieval engine for COCO.

Implements three distinct retrieval modes:
- Mode A: Conventional CLIP (encode full query, rank by similarity)
- Mode B: Semantic + Exclusion (encode positive intent, filter by exclusion thresholds)
- Mode C: Calibrated Exclusion (existing verified calibrated workflow)

Preserves backward compatibility with existing RetrievalEngine.
"""

import json
import warnings
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Set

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
    DELTA,
)
from src.calibrate import (
    ThresholdGrid,
    run_calibration_single,
    CalibrationResult,
    clopper_pearson_upper_bound,
)
from src.presence_scores import load_clip_cache, load_yolo_cache, validate_cross_cache
from src.semantic_parser import SemanticQuery, SemanticNegationParser, parse_semantic_query

try:
    import open_clip
except ImportError:
    open_clip = None

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


class RetrievalMode(Enum):
    CONVENTIONAL = "conventional"       # Mode A: full query CLIP similarity
    SEMANTIC_EXCLUSION = "semantic_exclusion"  # Mode B: positive intent + exclusion filters
    CALIBRATED = "calibrated"           # Mode C: existing calibrated workflow


class EvidenceSource(Enum):
    CLIP = "CLIP"
    YOLO = "YOLO"


@dataclass
class SemanticRetrievalResult:
    """Single retrieval result item for semantic retrieval."""
    image_id: int
    image_path: Path
    scores: Dict[str, float]              # concept -> presence score
    labels: Dict[str, int]                # concept -> 0/1 ground truth
    semantic_relevance: float             # CLIP similarity to positive intent
    exclusion_passed: Dict[str, bool]     # concept -> passed exclusion filter
    rank: int                             # 1-indexed rank in final results
    retrieved_conventional: bool = False  # Mode A retrieval flag
    retrieved_semantic: bool = False      # Mode B retrieval flag
    retrieved_calibrated: Dict[str, bool] = field(default_factory=dict)  # Mode C


@dataclass
class SemanticRetrievalSummary:
    """Summary of semantic retrieval run."""
    query: SemanticQuery
    mode: RetrievalMode
    source: EvidenceSource
    alpha: float
    delta: float
    threshold: Optional[float] = None
    top_k: int = 50
    total_images: int = 0
    eligible_images: int = 0              # After exclusion filtering, before top-K
    displayed_images: int = 0             # After top-K truncation
    retrieved_conventional: int = 0
    retrieved_semantic: int = 0
    retrieved_calibrated: Dict[str, int] = field(default_factory=dict)
    abstained_concepts: List[str] = field(default_factory=list)
    violations: Dict[str, int] = field(default_factory=dict)
    violation_rates: Dict[str, float] = field(default_factory=dict)
    yields: Dict[str, float] = field(default_factory=dict)  # eligible_yield = E/N
    semantic_relevance_stats: Dict[str, float] = field(default_factory=dict)
    calibration_info: Dict[str, Any] = field(default_factory=dict)
    # New corrected metric fields
    unique_violating_images: int = 0              # Unique violating image count across all excluded concepts
    per_concept_violation_counts: Dict[str, int] = field(default_factory=dict)  # Per-concept violation counts
    returned_population_fraction: float = 0.0     # R/N = displayed / total
    eligible_yield: float = 0.0                   # E/N


class SemanticRetrievalEngine:
    """Unified semantic retrieval engine for COCO."""

    def __init__(
        self,
        device: str = "cuda",
        calibration_grids_path: Optional[Path] = None,
        calibration_results_path: Optional[Path] = None,
        seed: Optional[int] = 20261107,  # Frozen calibration seed
    ):
        self.device = device
        self.seed = seed
        self.parser = SemanticNegationParser(list(FROZEN_CONCEPTS))

        # Load cached scores
        print("Loading cached scores...")
        self.clip_embeddings, self.clip_image_ids = load_clip_cache(
            coco_cache_dir, clip_cache_name
        )
        self.yolo_scores, self.yolo_image_ids, self.yolo_class_names = load_yolo_cache(
            coco_cache_dir, yolo_cache_name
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

        # Precompute CLIP text embeddings for positive intent and frozen concepts
        self._compute_text_embeddings()

        # Load YOLO model
        if YOLO is None:
            raise ImportError("ultralytics not installed")
        self.yolo_model = YOLO(yolo_weights)
        self.yolo_model.to(device)

        # Load calibration grids if provided
        self.clip_grids = {}
        self.yolo_grids = {}
        if calibration_grids_path and Path(calibration_grids_path).exists():
            self._load_calibration_grids(Path(calibration_grids_path))

        # Load calibration results if provided
        self.calibration_results = {}
        if calibration_results_path and Path(calibration_results_path).exists():
            self._load_calibration_results(Path(calibration_results_path), seed=self.seed)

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
        """Precompute CLIP text embeddings for frozen concepts (Template A)."""
        from scripts.clip_dev_selection import TEMPLATE_A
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
        """Load calibration results with seed-scoped keys."""
        with open(path) as f:
            data = json.load(f)

        for item in data["results"]:
            item_seed = item.get("seed")
            if seed is not None and item_seed != seed:
                continue

            key = (
                item["concept"].lower(),
                item["source"].upper(),
                round(float(item["alpha"]), 10),
                item_seed,
                round(float(item["calibration"]["delta"]), 10)
            )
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

    def encode_text(self, text: str) -> np.ndarray:
        """Encode arbitrary text using CLIP text encoder."""
        with torch.no_grad():
            tokens = self.tokenizer([text]).to(self.device)
            text_emb = self.clip_model.encode_text(tokens)
            text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
        return text_emb.cpu().numpy().astype(np.float32).flatten()  # (512,)

    def compute_clip_scores(self, concept: str) -> np.ndarray:
        """Compute CLIP Candidate A scores for a concept."""
        idx = list(FROZEN_CONCEPTS).index(concept)
        return self.clip_embeddings @ self.text_emb_a[idx]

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

    def _get_frozen_test_indices(self) -> np.ndarray:
        """Reproduce the original COCO calibration/test split (frozen seed)."""
        if hasattr(self, "_frozen_test_indices"):
            return self._frozen_test_indices

        from scripts.clip_dev_selection import load_dev_data

        dev_image_ids, _ = load_dev_data()
        dev_set = set(dev_image_ids)

        assert len(dev_set) == 1000
        assert len(self.clip_image_ids) == 5000
        assert len(set(self.clip_image_ids)) == 5000
        assert dev_set.issubset(set(self.clip_image_ids))
        assert np.array_equal(self.clip_image_ids, self.yolo_image_ids)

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
        assert not dev_set & set(self.clip_image_ids[test_indices])
        assert not dev_set & set(self.clip_image_ids[cal_indices])

        self._frozen_cal_indices = cal_indices
        self._frozen_test_indices = test_indices

        return self._frozen_test_indices

    def _get_image_path(self, image_id: int) -> Path:
        """Get image path from COCO annotations (cached)."""
        if not hasattr(self, '_coco'):
            from pycocotools.coco import COCO
            from src.constants import coco_annotations, coco_image_dir
            self._coco = COCO(str(coco_annotations))
            self._coco_image_dir = coco_image_dir

        img_info = self._coco.loadImgs([int(image_id)])[0]
        return self._coco_image_dir / img_info["file_name"]

    def parse_query(self, query: str) -> SemanticQuery:
        """Parse natural language query using semantic parser."""
        return self.parser.parse(query)

    # =========================================================================
    # MODE A: Conventional CLIP retrieval
    # =========================================================================
    def conventional_retrieval(
        self,
        query: SemanticQuery,
        source: EvidenceSource,
        top_k: int = 50,
        use_heldout: bool = False,
    ) -> Tuple[List[SemanticRetrievalResult], SemanticRetrievalSummary]:
        """Mode A: Encode entire original query, rank by cosine similarity.

        Does NOT perform hidden exclusion filtering - pure semantic similarity.
        """
        # Encode full original query
        query_emb = self.encode_text(query.original)

        # Get image embeddings
        if source == EvidenceSource.CLIP:
            image_embs = self.clip_embeddings
        else:
            # For YOLO in conventional mode, we don't have a direct equivalent
            # Fall back to CLIP embeddings but note the source
            warnings.warn(
                "YOLO not available for conventional mode; using CLIP embeddings",
                UserWarning
            )
            image_embs = self.clip_embeddings

        # Determine population
        if use_heldout:
            test_indices = self._get_frozen_test_indices()
            population_indices = test_indices
        else:
            population_indices = np.arange(len(self.clip_image_ids))

        # Compute cosine similarity for population
        similarities = image_embs[population_indices] @ query_emb

        # Rank by descending similarity
        ranked_local = np.argsort(-similarities)[:top_k]
        ranked_indices = population_indices[ranked_local]

        results = []
        for rank, idx in enumerate(ranked_indices):
            img_id = self.clip_image_ids[idx]
            result = SemanticRetrievalResult(
                image_id=img_id,
                image_path=self._get_image_path(img_id),
                scores={c: float(self.get_scores(source, c)[idx]) for c in FROZEN_CONCEPTS},
                labels={c: int(self.labels[c][idx]) for c in FROZEN_CONCEPTS},
                semantic_relevance=float(similarities[ranked_local[rank]]),
                exclusion_passed={c: True for c in FROZEN_CONCEPTS},  # No filtering in Mode A
                rank=rank + 1,
                retrieved_conventional=True,
            )
            results.append(result)

        total_pop = len(self.clip_image_ids)
        if use_heldout:
            total_pop = len(self._get_frozen_test_indices())

        # Calculate retrospective reference violations for excluded concepts
        violations = {}
        violation_rates = {}
        unique_violating_images = set()
        per_concept_violation_counts = {}

        excluded_concepts = query.excluded_concepts
        if excluded_concepts:
            for concept in excluded_concepts:
                n_viol = sum(int(r.labels[concept]) for r in results)
                n_ret = len(results)
                violations[concept] = n_viol
                violation_rates[concept] = n_viol / n_ret if n_ret > 0 else 0.0
                per_concept_violation_counts[concept] = n_viol
                for r in results:
                    if r.labels.get(concept, 0) == 1:
                        unique_violating_images.add(r.image_id)

        unique_violating_count = len(unique_violating_images)

        # Summary
        summary = SemanticRetrievalSummary(
            query=query,
            mode=RetrievalMode.CONVENTIONAL,
            source=source,
            alpha=0.10,
            delta=0.10,
            top_k=top_k,
            total_images=total_pop,
            eligible_images=total_pop,
            displayed_images=len(results),
            retrieved_conventional=len(results),
            violations=violations,
            violation_rates=violation_rates,
            semantic_relevance_stats={
                "mean": float(np.mean([r.semantic_relevance for r in results])) if results else 0.0,
                "min": float(np.min([r.semantic_relevance for r in results])) if results else 0.0,
                "max": float(np.max([r.semantic_relevance for r in results])) if results else 0.0,
            },
            unique_violating_images=unique_violating_count,
            per_concept_violation_counts=per_concept_violation_counts,
            returned_population_fraction=len(results) / total_pop if total_pop > 0 else 0.0,
            eligible_yield=1.0,  # All images eligible in conventional mode
        )

        return results, summary

    # =========================================================================
    # MODE B: Semantic + Exclusion
    # =========================================================================
    def semantic_exclusion_retrieval(
        self,
        query: SemanticQuery,
        source: EvidenceSource,
        alpha: float = 0.10,
        delta: float = 0.10,
        top_k: int = 50,
        threshold: Optional[float] = None,
        use_heldout: bool = False,
    ) -> Tuple[List[SemanticRetrievalResult], SemanticRetrievalSummary]:
        """Mode B: Semantic ranking + exclusion filtering.

        1. Extract positive intent from query
        2. Encode positive intent using CLIP
        3. Compute semantic similarity to all images
        4. Get exclusion scores from selected evidence source
        5. Apply exclusion thresholds (intersection for multiple exclusions)
        6. Rank eligible images by positive semantic relevance
        7. Return top-K eligible images
        """
        # 1. Encode positive intent
        positive_text = query.positive_intent if query.positive_intent else "a photo"
        query_emb = self.encode_text(positive_text)

        # Determine population
        if use_heldout:
            test_indices = self._get_frozen_test_indices()
            population_indices = test_indices
        else:
            population_indices = np.arange(len(self.clip_image_ids))

        # 2. Compute semantic similarity to population images
        semantic_similarities = self.clip_embeddings[population_indices] @ query_emb

        # 3. Get exclusion scores for each excluded concept
        excluded_concepts = query.excluded_concepts
        if not excluded_concepts:
            # No exclusions - just semantic ranking
            ranked_local = np.argsort(-semantic_similarities)[:top_k]
            ranked_indices = population_indices[ranked_local]
            # Pass full semantic_similarities and the ranked_local for correct indexing
            return self._build_results_from_indices(
                ranked_indices, query, source, semantic_similarities,
                RetrievalMode.SEMANTIC_EXCLUSION, alpha, delta, top_k,
                exclusion_passed_all={c: True for c in FROZEN_CONCEPTS},
                eligible_count=len(population_indices),
                population_indices=population_indices,
            )

        # 4. Get presence scores for excluded concepts
        exclusion_scores = {}
        for concept in excluded_concepts:
            exclusion_scores[concept] = self.get_scores(source, concept)

        # 5. Determine thresholds for each excluded concept
        exclusion_thresholds = {}
        exclusion_cal_info = {}

        if threshold is not None:
            # Use explicit user-provided threshold (exploratory)
            for concept in excluded_concepts:
                exclusion_thresholds[concept] = threshold
                exclusion_cal_info[concept] = {
                    "threshold": threshold,
                    "threshold_idx": None,
                    "certified": False,
                    "abstained": False,
                    "exploratory": True,
                    "label": f"exploratory (threshold={threshold:.4f})",
                }
        else:
            # Try to use historical calibrated thresholds
            for concept in excluded_concepts:
                key = (concept.lower(), source.value.upper(), round(float(alpha), 10), self.seed, round(float(delta), 10))
                cal_result = self.calibration_results.get(key)

                if cal_result is not None and not cal_result.abstained:
                    exclusion_thresholds[concept] = cal_result.selected_threshold
                    exclusion_cal_info[concept] = {
                        "threshold": cal_result.selected_threshold,
                        "threshold_idx": cal_result.selected_threshold_idx,
                        "certified": True,
                        "abstained": False,
                        "exploratory": False,
                        "calibration_n": cal_result.calibration_n,
                        "calibration_positives": cal_result.calibration_positives,
                        "yield_at_selected": cal_result.yield_at_selected,
                        "n_returned_at_selected": cal_result.n_returned_at_selected,
                        "n_violations_at_selected": cal_result.n_violations_at_selected,
                        "label": "historical calibrated",
                    }
                elif cal_result is not None and cal_result.abstained:
                    # Historical calibration abstained
                    exclusion_cal_info[concept] = {
                        "threshold": None,
                        "threshold_idx": None,
                        "certified": False,
                        "abstained": True,
                        "exploratory": False,
                        "label": "historical calibration abstained",
                    }
                else:
                    # No historical calibration available
                    exclusion_cal_info[concept] = {
                        "threshold": None,
                        "threshold_idx": None,
                        "certified": False,
                        "abstained": False,
                        "exploratory": False,
                        "label": "no historical calibration",
                    }

        # 6. Apply exclusion filters (intersection for multiple concepts)
        # An image passes if it passes ALL exclusion filters
        pop_size = len(population_indices)
        pass_mask = np.ones(pop_size, dtype=bool)
        exclusion_passed_per_concept = {}

        for concept in excluded_concepts:
            if concept in exclusion_thresholds:
                thresh = exclusion_thresholds[concept]
                scores = exclusion_scores[concept][population_indices]
                concept_passed = scores <= thresh
                exclusion_passed_per_concept[concept] = concept_passed
                pass_mask = pass_mask & concept_passed
            else:
                # No threshold available - exclude all (conservative)
                exclusion_passed_per_concept[concept] = np.zeros(pop_size, dtype=bool)
                pass_mask = pass_mask & False

        eligible_local = np.where(pass_mask)[0]
        eligible_indices = population_indices[eligible_local]

        # 7. Rank eligible images by semantic relevance
        if len(eligible_indices) > 0:
            eligible_sims = semantic_similarities[eligible_local]
            ranked_local = eligible_local[np.argsort(-eligible_sims)[:top_k]]
            ranked_indices = population_indices[ranked_local]
        else:
            ranked_indices = np.array([], dtype=int)

        return self._build_results_from_indices(
            ranked_indices, query, source, semantic_similarities,
            RetrievalMode.SEMANTIC_EXCLUSION, alpha, delta, top_k,
            exclusion_passed_all=exclusion_passed_per_concept,
            eligible_count=len(eligible_indices),
            exclusion_thresholds=exclusion_thresholds,
            exclusion_cal_info=exclusion_cal_info,
            population_indices=population_indices,
        )

    def _build_results_from_indices(
        self,
        ranked_indices: np.ndarray,
        query: SemanticQuery,
        source: EvidenceSource,
        semantic_similarities: np.ndarray,
        mode: RetrievalMode,
        alpha: float,
        delta: float,
        top_k: int,
        exclusion_passed_all: Dict[str, np.ndarray] = None,
        eligible_count: int = None,
        exclusion_thresholds: Dict[str, float] = None,
        exclusion_cal_info: Dict[str, Dict] = None,
        population_indices: np.ndarray = None,
    ) -> Tuple[List[SemanticRetrievalResult], SemanticRetrievalSummary]:
        """Build result objects from ranked indices."""
        results = []
        for rank, idx in enumerate(ranked_indices):
            img_id = self.clip_image_ids[idx]

            # Determine per-concept exclusion pass status
            exclusion_passed = {}
            for concept in FROZEN_CONCEPTS:
                if exclusion_passed_all and concept in exclusion_passed_all:
                    val = exclusion_passed_all[concept]
                    # Handle both array and scalar boolean values
                    if hasattr(val, '__getitem__') and not isinstance(val, bool):
                        # When using population_indices, we need the local index
                        if population_indices is not None:
                            # Find local index of this global idx in population_indices
                            local_idx = np.where(population_indices == idx)[0]
                            if len(local_idx) > 0:
                                exclusion_passed[concept] = bool(val[local_idx[0]])
                            else:
                                exclusion_passed[concept] = True
                        else:
                            exclusion_passed[concept] = bool(val[idx])
                    else:
                        exclusion_passed[concept] = bool(val)
                else:
                    exclusion_passed[concept] = True

            # Get semantic relevance - use local index if population_indices provided
            if population_indices is not None:
                local_idx = np.where(population_indices == idx)[0]
                sem_relevance = float(semantic_similarities[local_idx[0]]) if len(local_idx) > 0 else 0.0
            else:
                sem_relevance = float(semantic_similarities[idx])

            result = SemanticRetrievalResult(
                image_id=img_id,
                image_path=self._get_image_path(img_id),
                scores={c: float(self.get_scores(source, c)[idx]) for c in FROZEN_CONCEPTS},
                labels={c: int(self.labels[c][idx]) for c in FROZEN_CONCEPTS},
                semantic_relevance=sem_relevance,
                exclusion_passed=exclusion_passed,
                rank=rank + 1,
                retrieved_semantic=(mode == RetrievalMode.SEMANTIC_EXCLUSION),
            )
            results.append(result)

        # Compute violation statistics for excluded concepts
        violations = {}
        violation_rates = {}
        yields = {}
        unique_violating_images = {}  # Track unique violating images per concept
        for concept in query.excluded_concepts:
            if results:
                n_viol = sum(int(r.labels[concept]) for r in results)
                n_ret = len(results)
                violations[concept] = n_viol
                violation_rates[concept] = n_viol / n_ret if n_ret > 0 else 0.0
                total_pop = len(self.clip_image_ids)
                if population_indices is not None:
                    total_pop = len(population_indices)
                # Correct yield: eligible_count / total_pop (not returned / total_pop)
                yields[concept] = eligible_count / total_pop if eligible_count is not None else (n_ret / total_pop)

                # Track unique violating image IDs per concept for multiple exclusion intersection
                unique_violating_images[concept] = set(
                    r.image_id for r in results if r.labels.get(concept, 0) == 1
                )
            else:
                violations[concept] = 0
                violation_rates[concept] = 0.0
                yields[concept] = 0.0
                unique_violating_images[concept] = set()

        # Semantic relevance stats
        if results:
            semantic_vals = [r.semantic_relevance for r in results]
            semantic_stats = {
                "mean": float(np.mean(semantic_vals)),
                "min": float(np.min(semantic_vals)),
                "max": float(np.max(semantic_vals)),
                "median": float(np.median(semantic_vals)),
            }
        else:
            semantic_stats = {"mean": 0.0, "min": 0.0, "max": 0.0, "median": 0.0}

        # Use correct total_images based on population
        if mode == RetrievalMode.CALIBRATED:
            total_images = len(self._get_frozen_test_indices())
        elif population_indices is not None:
            total_images = len(population_indices)
        else:
            total_images = len(self.clip_image_ids)

        # Compute unique violating images across all excluded concepts
        all_violating_images = set()
        for concept in query.excluded_concepts:
            all_violating_images.update(unique_violating_images.get(concept, set()))
        unique_violating_count = len(all_violating_images)

        # Per-concept violation counts for multiple exclusions
        per_concept_violation_counts = {c: violations.get(c, 0) for c in query.excluded_concepts}

        summary = SemanticRetrievalSummary(
            query=query,
            mode=mode,
            source=source,
            alpha=alpha,
            delta=delta,
            threshold=exclusion_thresholds.get(query.excluded_concepts[0]) if exclusion_thresholds and query.excluded_concepts else None,
            top_k=top_k,
            total_images=total_images,
            eligible_images=eligible_count if eligible_count is not None else total_images,
            displayed_images=len(results),
            retrieved_semantic=len(results) if mode == RetrievalMode.SEMANTIC_EXCLUSION else 0,
            retrieved_calibrated={},
            abstained_concepts=[
                c for c, info in (exclusion_cal_info or {}).items()
                if info.get("abstained", False)
            ],
            violations=violations,
            violation_rates=violation_rates,
            yields=yields,
            semantic_relevance_stats=semantic_stats,
            calibration_info=exclusion_cal_info or {},
            unique_violating_images=unique_violating_count,
            per_concept_violation_counts=per_concept_violation_counts,
            returned_population_fraction=len(results) / total_images if total_images > 0 else 0.0,
            eligible_yield=eligible_count / total_images if eligible_count is not None and total_images > 0 else 0.0,
        )

        return results, summary

    # =========================================================================
    # MODE C: Calibrated Exclusion (preserves existing verified workflow)
    # =========================================================================
    def calibrated_retrieval(
        self,
        query: SemanticQuery,
        source: EvidenceSource,
        alpha: float,
        delta: float,
    ) -> Tuple[List[SemanticRetrievalResult], SemanticRetrievalSummary]:
        """Mode C: Preserve existing verified calibrated exclusion workflow.

        Requirements:
        - Single excluded concept
        - No additional positive semantic restrictions
        - Exact original held-out test partition
        - Frozen seed 20261107
        - Confidence fixed at 90% (delta=0.10)
        - Concept-specific supported risk targets only
        - Correct historical threshold lookup
        - Genuine statistical abstention
        - Full eligible retrieval set, with pagination for display
        """
        is_exclusion_only = len(query.excluded_concepts) == 1 and not query.positive_intent
        if not is_exclusion_only:
            raise ValueError(
                "Calibrated mode supports exactly one excluded concept "
                "without additional positive filters."
            )

        source = EvidenceSource(getattr(source, "value", source))
        test_indices = self._get_frozen_test_indices()

        concept = query.excluded_concepts[0]
        key = (concept.lower(), source.value.upper(), round(float(alpha), 10), self.seed, round(float(delta), 10))
        cal_result = self.calibration_results.get(key)

        if cal_result is None:
            raise ValueError(
                f"Calibration record unavailable: {key!r}. "
                f"Loaded records: {len(self.calibration_results)}"
            )

        if cal_result.abstained:
            # Genuine statistical abstention
            summary = SemanticRetrievalSummary(
                query=query,
                mode=RetrievalMode.CALIBRATED,
                source=source,
                alpha=alpha,
                delta=delta,
                total_images=len(test_indices),
                eligible_images=0,
                displayed_images=0,
                retrieved_calibrated={concept: 0},
                abstained_concepts=[concept],
                violations={concept: 0},
                violation_rates={concept: 0.0},
                yields={concept: 0.0},
                calibration_info={
                    concept: {
                        "threshold": None,
                        "threshold_idx": None,
                        "certified": False,
                        "abstained": True,
                        "certified_thresholds": [],
                        "failed_thresholds": [],
                        "calibration_n": 0,
                        "calibration_positives": 0,
                        "yield_at_selected": 0.0,
                        "n_returned_at_selected": 0,
                        "n_violations_at_selected": 0,
                    }
                },
            )
            return [], summary

        threshold = cal_result.selected_threshold
        scores = self.get_scores(source, concept)
        labels = self.get_labels(concept)

        # Apply threshold: keep images with score <= threshold
        retrieved_mask = scores[test_indices] <= threshold
        retrieved_indices = test_indices[retrieved_mask]

        n_retrieved = len(retrieved_indices)
        n_violations = int(labels[retrieved_indices].sum()) if n_retrieved > 0 else 0
        violation_rate = n_violations / n_retrieved if n_retrieved > 0 else 0.0
        yield_rate = n_retrieved / len(test_indices)

        # Build results for ALL retrieved images (not top-K truncated)
        # But we still need to limit for display purposes
        display_limit = 50  # pagination for display

        results = []
        for rank, idx in enumerate(retrieved_indices):
            img_id = self.clip_image_ids[idx]
            result = SemanticRetrievalResult(
                image_id=img_id,
                image_path=self._get_image_path(img_id),
                scores={c: float(self.get_scores(source, c)[idx]) for c in FROZEN_CONCEPTS},
                labels={c: int(self.labels[c][idx]) for c in FROZEN_CONCEPTS},
                semantic_relevance=0.0,  # Not used in calibrated mode
                exclusion_passed={concept: True},
                rank=rank + 1,
                retrieved_calibrated={concept: True},
            )
            results.append(result)

        # For calibrated mode, yield = eligible yield = E/N
        eligible_yield = n_retrieved / len(test_indices) if len(test_indices) > 0 else 0.0
        returned_population_fraction = min(n_retrieved, display_limit) / len(test_indices) if len(test_indices) > 0 else 0.0

        summary = SemanticRetrievalSummary(
            query=query,
            mode=RetrievalMode.CALIBRATED,
            source=source,
            alpha=alpha,
            delta=delta,
            threshold=threshold,
            total_images=len(test_indices),
            eligible_images=n_retrieved,
            displayed_images=min(n_retrieved, display_limit),
            retrieved_calibrated={concept: n_retrieved},
            abstained_concepts=[],
            violations={concept: n_violations},
            violation_rates={concept: violation_rate},
            yields={concept: yield_rate},
            semantic_relevance_stats={},
            calibration_info={
                concept: {
                    "threshold": threshold,
                    "threshold_idx": cal_result.selected_threshold_idx,
                    "certified": True,
                    "abstained": False,
                    "certified_thresholds": cal_result.certified_thresholds,
                    "failed_thresholds": cal_result.failed_thresholds,
                    "calibration_n": cal_result.calibration_n,
                    "calibration_positives": cal_result.calibration_positives,
                    "yield_at_selected": cal_result.yield_at_selected,
                    "n_returned_at_selected": cal_result.n_returned_at_selected,
                    "n_violations_at_selected": cal_result.n_violations_at_selected,
                }
            },
            unique_violating_images=n_violations,
            per_concept_violation_counts={concept: n_violations},
            returned_population_fraction=returned_population_fraction,
            eligible_yield=eligible_yield,
        )

        return results, summary

    # =========================================================================
    # MAIN ENTRY POINT
    # =========================================================================
    def run_retrieval(
        self,
        query_str: str,
        source: EvidenceSource,
        mode: RetrievalMode,
        alpha: float = 0.10,
        delta: float = 0.10,
        top_k: int = 50,
        threshold: Optional[float] = None,
        use_heldout: bool = False,
    ) -> Tuple[SemanticQuery, List[SemanticRetrievalResult], Optional[SemanticRetrievalSummary]]:
        """Main entry point for retrieval."""
        query = self.parse_query(query_str)

        if not query.is_supported:
            return query, [], None

        mode = RetrievalMode(getattr(mode, "value", mode))
        source = EvidenceSource(getattr(source, "value", source))

        if mode == RetrievalMode.CONVENTIONAL:
            results, summary = self.conventional_retrieval(query, source, top_k, use_heldout)
        elif mode == RetrievalMode.SEMANTIC_EXCLUSION:
            results, summary = self.semantic_exclusion_retrieval(query, source, alpha, delta, top_k, threshold, use_heldout)
        elif mode == RetrievalMode.CALIBRATED:
            results, summary = self.calibrated_retrieval(query, source, alpha, delta)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        return query, results, summary


def create_semantic_engine(
    device: str = "cuda",
    calibration_grids_path: Optional[str] = None,
    calibration_results_path: Optional[str] = None,
    seed: Optional[int] = 20261107,
) -> SemanticRetrievalEngine:
    """Factory function to create semantic retrieval engine."""
    return SemanticRetrievalEngine(
        device=device,
        calibration_grids_path=Path(calibration_grids_path) if calibration_grids_path else None,
        calibration_results_path=Path(calibration_results_path) if calibration_results_path else None,
        seed=seed,
    )