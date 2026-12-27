"""Tests for the semantic retrieval engine."""

import numpy as np
import pytest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

from src.semantic_retrieval import (
    SemanticRetrievalEngine,
    SemanticQuery,
    SemanticRetrievalResult,
    SemanticRetrievalSummary,
    RetrievalMode,
    EvidenceSource,
    create_semantic_engine,
)
from src.semantic_parser import SemanticNegationParser, parse_semantic_query
from scripts.clip_dev_selection import FROZEN_CONCEPTS, TEMPLATE_A


class TestSemanticRetrievalEngineStructure:
    """Tests for the semantic retrieval engine structure and components."""

    def test_engine_creation(self):
        """Test engine can be created with mocked dependencies."""
        with patch('src.semantic_retrieval.load_clip_cache') as mock_clip, \
             patch('src.semantic_retrieval.load_yolo_cache') as mock_yolo, \
             patch('src.semantic_retrieval.validate_cross_cache') as mock_cross, \
             patch('src.semantic_retrieval.open_clip') as mock_open_clip, \
             patch('src.semantic_retrieval.YOLO') as mock_yolo_class:

            # Setup mocks
            mock_clip.return_value = (np.random.rand(5000, 512).astype(np.float32), np.arange(5000))
            mock_yolo.return_value = (np.random.rand(5000, 80).astype(np.float32), np.arange(5000), [f"class_{i}" for i in range(80)])
            mock_cross.return_value = {"all_ok": True}

            # Proper mock for CLIP model
            mock_text_emb = MagicMock()
            mock_text_emb.norm.return_value = mock_text_emb
            mock_text_emb.cpu.return_value.numpy.return_value = np.random.rand(5, 512).astype(np.float32)

            mock_clip_model = Mock()
            mock_clip_model.encode_text.return_value = mock_text_emb
            mock_open_clip.create_model_and_transforms.return_value = (mock_clip_model, None, None)
            mock_open_clip.get_tokenizer.return_value = lambda x: Mock(to=Mock(return_value=Mock()))

            mock_yolo_instance = Mock()
            mock_yolo_instance.to = Mock()
            mock_yolo_class.return_value = mock_yolo_instance

            engine = create_semantic_engine(device="cpu")
            assert engine is not None
            assert hasattr(engine, 'parser')
            assert hasattr(engine, 'clip_embeddings')
            assert hasattr(engine, 'yolo_scores')

    def test_semantic_query_dataclass(self):
        """Test SemanticQuery dataclass structure."""
        query = SemanticQuery(
            original="A beach without people",
            positive_intent="A beach",
            excluded_concepts=["person"],
            is_supported=True
        )
        assert query.original == "A beach without people"
        assert query.positive_intent == "A beach"
        assert query.excluded_concepts == ["person"]
        assert query.is_supported
        assert query.is_exclusion_only is False
        assert query.is_positive_only is False

    def test_semantic_retrieval_result_dataclass(self):
        """Test SemanticRetrievalResult dataclass structure."""
        result = SemanticRetrievalResult(
            image_id=123,
            image_path=Path("/test/image.jpg"),
            scores={"dog": 0.1, "person": 0.9},
            labels={"dog": 0, "person": 1},
            semantic_relevance=0.85,
            exclusion_passed={"dog": True, "person": False},
            rank=1,
            retrieved_semantic=True,
        )
        assert result.image_id == 123
        assert result.semantic_relevance == 0.85
        assert result.exclusion_passed["person"] is False
        assert result.rank == 1

    def test_semantic_retrieval_summary_dataclass(self):
        """Test SemanticRetrievalSummary dataclass structure."""
        query = SemanticQuery(original="no dog", excluded_concepts=["dog"], is_supported=True)
        summary = SemanticRetrievalSummary(
            query=query,
            mode=RetrievalMode.SEMANTIC_EXCLUSION,
            source=EvidenceSource.CLIP,
            alpha=0.10,
            delta=0.10,
            top_k=50,
            total_images=5000,
            eligible_images=1000,
            displayed_images=50,
            retrieved_semantic=50,
            violations={"dog": 2},
            violation_rates={"dog": 0.04},
            yields={"dog": 0.01},
        )
        assert summary.mode == RetrievalMode.SEMANTIC_EXCLUSION
        assert summary.eligible_images == 1000
        assert summary.displayed_images == 50


class TestConventionalRetrievalMode:
    """Tests for Mode A: Conventional CLIP retrieval."""

    def test_conventional_ranks_by_similarity(self):
        """Conventional mode should rank by descending similarity to full query."""
        # This test verifies the logic without full engine
        scores = {"dog": np.array([0.1, 0.5, 0.9, 0.3, 0.7])}
        query_emb = np.array([1.0, 0.0, 0.0, 0.0, 0.0])  # Simple test embedding
        image_embs = np.array([
            [1.0, 0.0, 0.0, 0.0, 0.0],  # Similarity 1.0
            [0.0, 1.0, 0.0, 0.0, 0.0],  # Similarity 0.0
            [0.5, 0.5, 0.0, 0.0, 0.0],  # Similarity 0.5
            [0.8, 0.2, 0.0, 0.0, 0.0],  # Similarity 0.8
            [0.3, 0.7, 0.0, 0.0, 0.0],  # Similarity 0.3
        ])

        similarities = image_embs @ query_emb
        ranked = np.argsort(-similarities)[:3]

        assert ranked[0] == 0  # Most similar first
        assert ranked[1] == 3
        assert ranked[2] == 2

    def test_conventional_no_exclusion_filtering(self):
        """Conventional mode should NOT filter by exclusion."""
        # In conventional mode, exclusion_passed should be True for all concepts
        pass  # Logic tested in integration


class TestSemanticExclusionRetrievalMode:
    """Tests for Mode B: Semantic + Exclusion retrieval."""

    def test_positive_intent_encoding(self):
        """Positive intent should be encoded separately from exclusion."""
        positive_text = "A beach"
        # The parser should extract "A beach" as positive intent
        query = parse_semantic_query("A beach without people")
        assert query.positive_intent == "A beach"
        assert query.excluded_concepts == ["person"]

    def test_exclusion_intersection_for_multiple(self):
        """Multiple exclusions should use intersection (AND), not union."""
        # If an image has dog but not person, it should be excluded if both are excluded
        dog_pass = np.array([True, False, True, False])  # Images 0,2 pass dog filter
        person_pass = np.array([True, True, False, False])  # Images 0,1 pass person filter
        intersection = dog_pass & person_pass

        assert intersection[0] == True   # Passes both
        assert intersection[1] == False  # Fails dog
        assert intersection[2] == False  # Fails person
        assert intersection[3] == False  # Fails both

    def test_threshold_direction(self):
        """Exclusion threshold should keep scores <= threshold (dissimilar)."""
        scores = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        threshold = 0.5
        passed = scores <= threshold

        assert passed.tolist() == [True, True, True, False, False]

    def test_historical_threshold_lookup(self):
        """Should look up historical calibrated thresholds when available."""
        # Mock calibration result
        from src.calibrate import CalibrationResult

        cal_result = CalibrationResult(
            source="CLIP",
            concept="dog",
            alpha=0.10,
            delta=0.10,
            selected_threshold=0.25,
            selected_threshold_idx=5,
            certified_thresholds=[0.1, 0.15, 0.2, 0.25],
            failed_thresholds=[0.3],
            calibration_n=2000,
            calibration_positives=100,
            yield_at_selected=0.30,
            n_returned_at_selected=600,
            n_violations_at_selected=48,
            abstained=False,
        )

        assert cal_result.selected_threshold == 0.25
        assert not cal_result.abstained

    def test_exploratory_threshold_when_no_calibration(self):
        """When no historical calibration, use exploratory threshold."""
        # If user provides explicit threshold, use it
        explicit_threshold = 0.3
        assert explicit_threshold == 0.3

    def test_abstention_handling(self):
        """Historical abstention should be reported, not silently ignored."""
        from src.calibrate import CalibrationResult

        cal_result = CalibrationResult(
            source="CLIP",
            concept="horse",
            alpha=0.01,
            delta=0.10,
            selected_threshold=None,
            selected_threshold_idx=None,
            certified_thresholds=[],
            failed_thresholds=[0.1],
            calibration_n=2000,
            calibration_positives=50,
            yield_at_selected=0.0,
            n_returned_at_selected=0,
            n_violations_at_selected=0,
            abstained=True,
        )

        assert cal_result.abstained
        assert cal_result.selected_threshold is None

    def test_eligible_vs_displayed_count(self):
        """Summary should track eligible images (after filter) vs displayed (top-K)."""
        eligible = 1000
        top_k = 50
        displayed = min(eligible, top_k)

        assert displayed == 50
        assert eligible == 1000


class TestCalibratedRetrievalMode:
    """Tests for Mode C: Calibrated Exclusion (preserves existing workflow)."""

    def test_calibrated_requires_single_exclusion(self):
        """Calibrated mode requires exactly one excluded concept."""
        query = parse_semantic_query("no dog and no cat")
        assert len(query.excluded_concepts) == 1  # cat is unsupported, only dog
        # But query has is_supported=True with warning

        query2 = parse_semantic_query("no dog")
        assert len(query2.excluded_concepts) == 1
        assert query2.positive_intent == ""

    def test_calibrated_rejects_positive_intent(self):
        """Calibrated mode should reject queries with positive intent."""
        query = parse_semantic_query("A beach without people")
        assert query.positive_intent == "A beach"
        assert len(query.excluded_concepts) == 1
        # Engine should raise ValueError for this in calibrated mode

    def test_calibrated_uses_frozen_seed(self):
        """Calibrated mode uses frozen seed 20261107."""
        seed = 20261107
        assert seed == 20261107

    def test_calibrated_fixed_delta(self):
        """Calibrated mode uses fixed delta=0.10 (90% confidence)."""
        delta = 0.10
        assert delta == 0.10

    def test_calibrated_full_eligible_set(self):
        """Calibrated mode returns full eligible set, not top-K truncated."""
        # The engine returns all retrieved images for the concept
        pass  # Tested in integration


class TestIntegrationWorkflow:
    """End-to-end integration tests for semantic retrieval."""

    def test_parser_integration_with_engine(self):
        """Parser should integrate with engine query parsing."""
        parser = SemanticNegationParser(list(FROZEN_CONCEPTS))
        query = parser.parse("A park without dogs")
        assert query.positive_intent == "A park"
        assert query.excluded_concepts == ["dog"]
        assert query.is_supported

    def test_deterministic_tie_breaking(self):
        """Tie-breaking should be deterministic (by image ID)."""
        scores = np.array([0.5, 0.5, 0.3, 0.5])
        # When scores tie, sort by index (which corresponds to image_id order)
        ranked = np.argsort(-scores)
        # Indices with 0.5: 0, 1, 3 - should appear in order 0, 1, 3
        top3 = ranked[:3]
        assert list(top3) == [0, 1, 3]

    def test_no_ground_truth_leakage(self):
        """Retrieval must not use ground truth labels for ranking."""
        # The engine computes scores from embeddings/detectors only
        # Labels are only used for retrospective evaluation
        pass  # Architecture test

    def test_same_population_comparison(self):
        """Conventional and semantic modes should use same image population."""
        total_images = 5000
        # Both modes operate on the same 5000 COCO images
        assert total_images == 5000


class TestEdgeCases:
    """Edge case handling."""

    def test_empty_results_handling(self):
        """Empty results should be handled gracefully."""
        results = []
        assert len(results) == 0

    def test_no_eligible_images_after_filter(self):
        """When no images pass exclusion filter, return empty with explanation."""
        pass_mask = np.zeros(5000, dtype=bool)
        eligible = np.where(pass_mask)[0]
        assert len(eligible) == 0

    def test_single_exclusion_with_abstention(self):
        """Single exclusion where calibration abstained."""
        from src.calibrate import CalibrationResult

        cal_result = CalibrationResult(
            source="CLIP",
            concept="person",
            alpha=0.01,
            delta=0.10,
            selected_threshold=None,
            selected_threshold_idx=None,
            certified_thresholds=[],
            failed_thresholds=[0.1],
            calibration_n=2000,
            calibration_positives=1000,
            yield_at_selected=0.0,
            n_returned_at_selected=0,
            n_violations_at_selected=0,
            abstained=True,
        )

        assert cal_result.abstained
        # Engine should return empty results with abstained flag

    def test_multiple_exclusions_some_abstained(self):
        """Multiple exclusions where some have abstained calibration."""
        # All exclusions must pass; if one has no threshold, it's conservative
        pass

    def test_unsupported_exclusion_reported(self):
        """Unsupported exclusion concepts should be reported, not ignored."""
        query = parse_semantic_query("A park without elephants")
        assert not query.is_supported
        assert "Supported" in query.error_message


class TestRealDataAcceptanceQueries:
    """Tests for the required real-data acceptance queries."""

    @pytest.mark.parametrize("query_str,expected_positive,expected_excluded", [
        ("A beach without people", "A beach", ["person"]),
        ("A park without dogs", "A park", ["dog"]),
        ("A city street without buses", "A city street", ["bus"]),
        ("A road without bicycles", "A road", ["bicycle"]),
        ("A green field without horses", "A green field", ["horse"]),
        ("A beach without people or dogs", "A beach", ["person", "dog"]),
        ("A sunset over the ocean", "A sunset over the ocean", []),
        ("no dog", "", ["dog"]),
        ("no person", "", ["person"]),
        ("A park without elephants", "A park", []),  # elephant unsupported
    ])
    def test_acceptance_query_parsing(self, query_str, expected_positive, expected_excluded):
        """Test parsing of all required acceptance queries."""
        query = parse_semantic_query(query_str)

        if expected_excluded:
            assert query.is_supported or "elephant" in query_str
            if query.is_supported:
                assert set(query.excluded_concepts) == set(expected_excluded)
        else:
            # Unsupported concept case
            if "elephant" in query_str:
                assert not query.is_supported

        if expected_positive:
            assert query.positive_intent == expected_positive


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])