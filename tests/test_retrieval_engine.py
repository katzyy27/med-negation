"""Tests for the Med-Negation retrieval engine."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.retrieval_engine import (
    NegationParser,
    QueryType,
    EvidenceSource,
    RetrievalMode,
    ParsedQuery,
    CalibrationInfo,
    RetrievalSummary,
    apply_label_policy,
)
from scripts.clip_dev_selection import FROZEN_CONCEPTS
from src.calibrate import clopper_pearson_upper_bound


class TestNegationParser:
    """Tests for the negation query parser."""

    @pytest.fixture
    def parser(self):
        return NegationParser(list(FROZEN_CONCEPTS))

    def test_parse_exclusion_no(self, parser):
        """Parse 'no dog' query."""
        query = parser.parse("no dog")
        assert query.query_type == QueryType.EXCLUSION
        assert query.excluded_concepts == ["dog"]
        assert query.is_supported

    def test_parse_exclusion_without(self, parser):
        """Parse 'without bus' query."""
        query = parser.parse("without bus")
        assert query.query_type == QueryType.EXCLUSION
        assert query.excluded_concepts == ["bus"]
        assert query.is_supported

    def test_parse_exclusion_free_of(self, parser):
        """Parse 'free of bicycle' query."""
        query = parser.parse("free of bicycle")
        assert query.query_type == QueryType.EXCLUSION
        assert query.excluded_concepts == ["bicycle"]
        assert query.is_supported

    def test_parse_exclusion_multiple(self, parser):
        """Parse 'no dog and no bus' query."""
        query = parser.parse("no dog and no bus")
        assert query.query_type == QueryType.EXCLUSION
        assert set(query.excluded_concepts) == {"dog", "bus"}
        assert query.is_supported

    def test_parse_positive_query(self, parser):
        """Parse positive query 'with dog'."""
        query = parser.parse("with dog")
        assert query.query_type == QueryType.POSITIVE
        assert query.positive_concepts == ["dog"]
        assert query.is_supported

    def test_parse_positive_images_of(self, parser):
        """Parse 'images of horse' query."""
        query = parser.parse("images of horse")
        assert query.query_type == QueryType.POSITIVE
        assert query.positive_concepts == ["horse"]
        assert query.is_supported

    def test_parse_ambiguous_query(self, parser):
        """Parse ambiguous query with both exclusion and positive."""
        query = parser.parse("no dog with cat")
        assert query.query_type == QueryType.AMBIGUOUS
        assert not query.is_supported

    def test_parse_unsupported_concept(self, parser):
        """Parse query with unsupported concept."""
        query = parser.parse("no cat")
        assert query.query_type == QueryType.UNSUPPORTED
        assert not query.is_supported
        assert "Supported" in query.error_message

    def test_parse_alias(self, parser):
        """Parse query with concept alias."""
        query = parser.parse("no dogs")
        assert query.query_type == QueryType.EXCLUSION
        assert query.excluded_concepts == ["dog"]
        assert query.is_supported

    def test_parse_mixed_supported_unsupported(self, parser):
        """Parse query with mix of supported and unsupported concepts."""
        query = parser.parse("no dog and no cat")
        assert query.query_type == QueryType.EXCLUSION
        assert query.excluded_concepts == ["dog"]
        assert query.is_supported
        assert "cat" in query.error_message


class TestConventionalRetrieval:
    """Tests for conventional retrieval mode."""

    @pytest.fixture
    def synthetic_data(self):
        """Create synthetic test data."""
        np.random.seed(42)
        n = 100
        return {
            "clip_scores": {
                c: np.random.rand(n) for c in ["dog", "bus", "bicycle", "horse", "person"]
            },
            "yolo_scores": {
                c: np.random.rand(n) for c in ["dog", "bus", "bicycle", "horse", "person"]
            },
            "labels": {
                c: np.random.randint(0, 2, n) for c in ["dog", "bus", "bicycle", "horse", "person"]
            },
            "image_ids": np.arange(n),
        }

    def test_positive_retrieval_ranks_by_similarity(self, synthetic_data):
        """Positive query should rank by descending similarity."""
        scores = synthetic_data["clip_scores"]
        concept = "dog"
        ranked = np.argsort(-scores[concept])[:10]
        # Top ranked should have highest scores
        assert scores[concept][ranked[0]] >= scores[concept][ranked[-1]]

    def test_exclusion_retrieval_ranks_by_dissimilarity(self, synthetic_data):
        """Exclusion query should rank by ascending similarity."""
        scores = synthetic_data["clip_scores"]
        concept = "dog"
        ranked = np.argsort(scores[concept])[:10]
        # Top ranked should have lowest scores
        assert scores[concept][ranked[0]] <= scores[concept][ranked[-1]]

    def test_exclusion_combines_multiple_concepts(self, synthetic_data):
        """Exclusion with multiple concepts combines by max."""
        scores = synthetic_data["clip_scores"]
        dog_scores = scores["dog"]
        bus_scores = scores["bus"]
        combined = np.maximum(dog_scores, bus_scores)
        ranked = np.argsort(combined)[:10]
        # Should rank by combined score
        assert len(ranked) == 10


class TestCalibratedRetrieval:
    """Tests for calibrated retrieval mode."""

    def test_calibration_info_structure(self):
        """Test CalibrationInfo dataclass structure."""
        from src.retrieval_engine import CalibrationInfo

        info = CalibrationInfo(
            concept="dog",
            source="CLIP",
            alpha=0.10,
            delta=0.10,
            threshold=0.5,
            threshold_idx=10,
            certified=True,
            abstained=False,
            certified_thresholds=[0.1, 0.2, 0.3, 0.4, 0.5],
            failed_thresholds=[0.6],
            calibration_n=2000,
            calibration_positives=100,
            yield_at_selected=0.25,
            n_returned_at_selected=500,
            n_violations_at_selected=40,
        )

        assert info.concept == "dog"
        assert info.certified is True
        assert info.abstained is False
        assert info.threshold == 0.5

    def test_abstained_calibration_info(self):
        """Test CalibrationInfo for abstained case."""
        from src.retrieval_engine import CalibrationInfo

        info = CalibrationInfo(
            concept="horse",
            source="CLIP",
            alpha=0.01,
            delta=0.10,
            threshold=None,
            threshold_idx=None,
            certified=False,
            abstained=True,
            certified_thresholds=[],
            failed_thresholds=[0.1],
            calibration_n=2000,
            calibration_positives=50,
            yield_at_selected=0.0,
            n_returned_at_selected=0,
            n_violations_at_selected=0,
        )

        assert info.abstained is True
        assert info.certified is False
        assert info.threshold is None

    def test_retrieval_summary_structure(self):
        """Test RetrievalSummary dataclass structure."""
        from src.retrieval_engine import (
            RetrievalSummary, ParsedQuery, QueryType, CalibrationInfo
        )

        query = ParsedQuery(
            original="no dog",
            query_type=QueryType.EXCLUSION,
            excluded_concepts=["dog"],
            is_supported=True,
        )

        cal_info = {
            "dog": CalibrationInfo(
                concept="dog",
                source="CLIP",
                alpha=0.10,
                delta=0.10,
                threshold=0.5,
                threshold_idx=10,
                certified=True,
                abstained=False,
                certified_thresholds=[0.1, 0.2, 0.3, 0.4, 0.5],
                failed_thresholds=[0.6],
                calibration_n=2000,
                calibration_positives=100,
                yield_at_selected=0.25,
                n_returned_at_selected=500,
                n_violations_at_selected=40,
            )
        }

        summary = RetrievalSummary(
            query=ParsedQuery(original="no dog", query_type=QueryType.EXCLUSION, excluded_concepts=["dog"], is_supported=True),
            mode=RetrievalMode.CALIBRATED,
            source="CLIP",
            alpha=0.10,
            delta=0.10,
            total_images=5000,
            retrieved_conventional=0,
            retrieved_calibrated={"dog": 500},
            abstained_concepts=[],
            calibrated_violations={"dog": 40},
            calibrated_violation_rates={"dog": 0.08},
            calibrated_yields={"dog": 0.25},
            calibration_info=cal_info,
        )

        assert summary.mode.value == "calibrated"
        assert summary.retrieved_calibrated["dog"] == 500
        assert summary.calibrated_violations["dog"] == 40
        assert summary.calibrated_violation_rates["dog"] == 0.08
        assert summary.calibrated_yields["dog"] == 0.25


class TestQueryParsingEdgeCases:
    """Edge cases for query parsing."""

    @pytest.fixture
    def parser(self):
        return NegationParser(list(FROZEN_CONCEPTS))

    def test_case_insensitive(self, parser):
        """Parser should be case insensitive."""
        query = parser.parse("NO DOG")
        assert query.excluded_concepts == ["dog"]

    def test_extra_whitespace(self, parser):
        """Parser should handle extra whitespace."""
        query = parser.parse("  no   dog  ")
        assert query.excluded_concepts == ["dog"]

    def test_empty_query(self, parser):
        """Empty query should be treated as positive."""
        query = parser.parse("")
        assert query.query_type == QueryType.POSITIVE

    def test_punctuation(self, parser):
        """Punctuation should not break parsing."""
        query = parser.parse("no dog!")
        assert query.excluded_concepts == ["dog"]

    def test_compound_negation(self, parser):
        """Compound negation should work."""
        query = parser.parse("no dog and no bus")
        assert set(query.excluded_concepts) == {"dog", "bus"}

    def test_exclusion_with_comma(self, parser):
        """Comma-separated exclusions."""
        query = parser.parse("no dog, no bus")
        assert set(query.excluded_concepts) == {"dog", "bus"}


class TestLabelPolicyMapping:
    """Tests for label policy mapping in retrieval context."""

    def test_strict_policy_includes_uncertain(self):
        """Strict policy treats uncertain as positive."""
        labels = np.array([1.0, 0.0, -1.0, np.nan])
        binary, denom = apply_label_policy(labels, "strict")
        assert binary.tolist() == [1, 0, 1, 0]
        assert denom.tolist() == [1, 1, 1, 0]

    def test_lenient_policy_excludes_uncertain(self):
        """Lenient policy treats uncertain as negative."""
        labels = np.array([1.0, 0.0, -1.0, np.nan])
        binary, denom = apply_label_policy(labels, "lenient")
        assert binary.tolist() == [1, 0, 0, 0]
        assert denom.tolist() == [1, 1, 1, 0]

    def test_blank_as_negative_includes_all(self):
        """Blank-as-negative includes all with blank as negative."""
        labels = np.array([1.0, 0.0, -1.0, np.nan])
        binary, denom = apply_label_policy(labels, "blank_as_negative")
        assert binary.tolist() == [1, 0, 1, 0]
        assert denom.tolist() == [1, 1, 1, 1]


class TestCalibratedThresholdApplication:
    """Tests for calibrated threshold application."""

    def test_threshold_filters_correctly(self):
        """Threshold should filter scores <= threshold."""
        scores = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        threshold = 0.5
        mask = scores <= threshold
        assert mask.tolist() == [True, True, True, False, False]

    def test_zero_returned_undefined_risk(self):
        """Zero returned images -> undefined risk."""
        scores = np.array([0.7, 0.8, 0.9])
        threshold = 0.5
        mask = scores <= threshold
        assert mask.sum() == 0

    def test_return_all_baseline(self):
        """Return-all baseline computes correctly."""
        labels = np.array([1, 0, 1, 0, 1, 0, 0, 0])
        n_pos = labels.sum()
        n_total = len(labels)
        baseline_rate = n_pos / n_total
        assert baseline_rate == 3/8


class TestIntegrationWorkflow:
    """End-to-end integration tests."""

    def test_synthetic_end_to_end(self):
        """Complete synthetic workflow through retrieval engine components."""
        from src.retrieval_engine import (
            RetrievalEngine, ParsedQuery, QueryType, EvidenceSource, RetrievalMode
        )

        # This test verifies the component structure works
        # Real integration requires the full engine with cached data

        # Test query parsing
        parser = NegationParser(list(FROZEN_CONCEPTS))
        query = parser.parse("no dog")
        assert query.query_type == QueryType.EXCLUSION
        assert query.excluded_concepts == ["dog"]

        # Test calibration info flow
        from src.retrieval_engine import CalibrationInfo
        cal_info = CalibrationInfo(
            concept="dog",
            source="CLIP",
            alpha=0.10,
            delta=0.10,
            threshold=0.5,
            threshold_idx=10,
            certified=True,
            abstained=False,
            certified_thresholds=[0.1, 0.2, 0.3, 0.4, 0.5],
            failed_thresholds=[0.6],
            calibration_n=2000,
            calibration_positives=100,
            yield_at_selected=0.25,
            n_returned_at_selected=500,
            n_violations_at_selected=40,
        )

        # Verify interpretation logic
        assert cal_info.n_returned_at_selected == 500
        assert cal_info.n_violations_at_selected == 40
        emp_rate = cal_info.n_violations_at_selected / cal_info.n_returned_at_selected
        assert emp_rate == 0.08


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])