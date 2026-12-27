"""Tests for the semantic negation parser."""

import pytest
from src.semantic_parser import (
    SemanticNegationParser,
    SemanticQuery,
    parse_semantic_query,
)
from scripts.clip_dev_selection import FROZEN_CONCEPTS


class TestSemanticNegationParser:
    """Tests for the SemanticNegationParser class."""

    @pytest.fixture
    def parser(self):
        return SemanticNegationParser(list(FROZEN_CONCEPTS))

    # --- Basic Exclusion Queries ---

    def test_parse_no_dog(self, parser):
        """Parse 'no dog' query."""
        query = parser.parse("no dog")
        assert query.is_supported
        assert query.excluded_concepts == ["dog"]
        assert query.positive_intent == ""

    def test_parse_without_bus(self, parser):
        """Parse 'without bus' query."""
        query = parser.parse("without bus")
        assert query.is_supported
        assert query.excluded_concepts == ["bus"]
        assert query.positive_intent == ""

    def test_parse_free_of_bicycle(self, parser):
        """Parse 'free of bicycle' query."""
        query = parser.parse("free of bicycle")
        assert query.is_supported
        assert query.excluded_concepts == ["bicycle"]

    def test_parse_excluding_horse(self, parser):
        """Parse 'excluding horse' query."""
        query = parser.parse("excluding horse")
        assert query.is_supported
        assert query.excluded_concepts == ["horse"]

    def test_parse_free_from_person(self, parser):
        """Parse 'free from person' query."""
        query = parser.parse("free from person")
        assert query.is_supported
        assert query.excluded_concepts == ["person"]

    def test_parse_not_containing_dog(self, parser):
        """Parse 'not containing dog' query."""
        query = parser.parse("not containing dog")
        assert query.is_supported
        assert query.excluded_concepts == ["dog"]

    # --- Positive Intent + Exclusion Queries ---

    def test_parse_beach_without_people(self, parser):
        """Parse 'A beach without people' query."""
        query = parser.parse("A beach without people")
        assert query.is_supported
        assert query.positive_intent == "A beach"
        assert query.excluded_concepts == ["person"]

    def test_parse_park_without_dogs(self, parser):
        """Parse 'A park without dogs' query."""
        query = parser.parse("A park without dogs")
        assert query.is_supported
        assert query.positive_intent == "A park"
        assert query.excluded_concepts == ["dog"]

    def test_parse_city_street_without_buses(self, parser):
        """Parse 'A city street without buses' query."""
        query = parser.parse("A city street without buses")
        assert query.is_supported
        assert query.positive_intent == "A city street"
        assert query.excluded_concepts == ["bus"]

    def test_parse_road_without_bicycles(self, parser):
        """Parse 'A road without bicycles' query."""
        query = parser.parse("A road without bicycles")
        assert query.is_supported
        assert query.positive_intent == "A road"
        assert query.excluded_concepts == ["bicycle"]

    def test_parse_green_field_without_horses(self, parser):
        """Parse 'A green field without horses' query."""
        query = parser.parse("A green field without horses")
        assert query.is_supported
        assert query.positive_intent == "A green field"
        assert query.excluded_concepts == ["horse"]

    # --- Multiple Exclusions ---

    def test_parse_beach_without_people_or_dogs(self, parser):
        """Parse 'A beach without people or dogs' query."""
        query = parser.parse("A beach without people or dogs")
        assert query.is_supported
        assert query.positive_intent == "A beach"
        assert set(query.excluded_concepts) == {"person", "dog"}

    def test_parse_park_without_dogs_and_buses(self, parser):
        """Parse 'A park without dogs and buses' query."""
        query = parser.parse("A park without dogs and buses")
        assert query.is_supported
        assert query.positive_intent == "A park"
        assert set(query.excluded_concepts) == {"dog", "bus"}

    def test_parse_street_with_cars_but_no_buses(self, parser):
        """Parse 'A street with cars but no buses' query."""
        query = parser.parse("A street with cars but no buses")
        assert query.is_supported
        assert query.positive_intent == "A street with cars"
        assert query.excluded_concepts == ["bus"]

    # --- Positive Only Queries ---

    def test_parse_positive_query(self, parser):
        """Parse positive query 'with dog'."""
        query = parser.parse("with dog")
        assert query.is_supported
        assert query.positive_intent != ""
        assert query.excluded_concepts == []
        assert query.is_positive_only

    def test_parse_images_of_horse(self, parser):
        """Parse 'images of horse' query."""
        query = parser.parse("images of horse")
        assert query.is_supported
        assert query.positive_intent == "horse"

    def test_parse_sunset_over_ocean(self, parser):
        """Parse 'A sunset over the ocean' query."""
        query = parser.parse("A sunset over the ocean")
        assert query.is_supported
        assert query.positive_intent == "A sunset over the ocean"
        assert query.excluded_concepts == []

    # --- Singular/Plural Normalization ---

    def test_parse_dogs_plural(self, parser):
        """Parse 'no dogs' (plural)."""
        query = parser.parse("no dogs")
        assert query.is_supported
        assert query.excluded_concepts == ["dog"]

    def test_parse_buses_plural(self, parser):
        """Parse 'no buses' (plural)."""
        query = parser.parse("no buses")
        assert query.is_supported
        assert query.excluded_concepts == ["bus"]

    def test_parse_bicycles_plural(self, parser):
        """Parse 'no bicycles' (plural)."""
        query = parser.parse("no bicycles")
        assert query.is_supported
        assert query.excluded_concepts == ["bicycle"]

    def test_parse_horses_plural(self, parser):
        """Parse 'no horses' (plural)."""
        query = parser.parse("no horses")
        assert query.is_supported
        assert query.excluded_concepts == ["horse"]

    def test_parse_people_plural(self, parser):
        """Parse 'no people' (plural)."""
        query = parser.parse("no people")
        assert query.is_supported
        assert query.excluded_concepts == ["person"]

    def test_parse_persons_plural(self, parser):
        """Parse 'no persons' (plural)."""
        query = parser.parse("no persons")
        assert query.is_supported
        assert query.excluded_concepts == ["person"]

    # --- Unsupported Concepts ---

    def test_parse_unsupported_concept(self, parser):
        """Parse query with unsupported concept 'cat'."""
        query = parser.parse("no cat")
        assert not query.is_supported
        assert "Supported" in query.error_message

    def test_parse_mixed_supported_unsupported(self, parser):
        """Parse query with mix of supported and unsupported concepts."""
        query = parser.parse("no dog and no cat")
        assert query.is_supported
        assert query.excluded_concepts == ["dog"]
        assert query.warning_message is not None
        assert "cat" in query.warning_message

    def test_parse_park_without_elephants(self, parser):
        """Parse 'A park without elephants' - unsupported exclusion."""
        query = parser.parse("A park without elephants")
        assert not query.is_supported
        assert "Supported" in query.error_message

    # --- Edge Cases ---

    def test_case_insensitive(self, parser):
        """Parser should be case insensitive."""
        query = parser.parse("NO DOG")
        assert query.excluded_concepts == ["dog"]

    def test_extra_whitespace(self, parser):
        """Parser should handle extra whitespace."""
        query = parser.parse("  no   dog  ")
        assert query.excluded_concepts == ["dog"]

    def test_empty_query(self, parser):
        """Empty query should be handled."""
        query = parser.parse("")
        assert query.is_supported
        assert query.warning_message is not None
        assert "Empty query" in query.warning_message

    def test_punctuation(self, parser):
        """Punctuation should not break parsing."""
        query = parser.parse("no dog!")
        assert query.excluded_concepts == ["dog"]

    def test_query_with_comma(self, parser):
        """Comma-separated exclusions."""
        query = parser.parse("no dog, no bus")
        assert set(query.excluded_concepts) == {"dog", "bus"}

    def test_whitespace_only_query(self, parser):
        """Whitespace-only query."""
        query = parser.parse("   ")
        assert query.is_supported
        assert query.warning_message is not None

    # --- Deduplication ---

    def test_deduplicate_exclusions(self, parser):
        """Duplicate exclusions should be deduplicated."""
        query = parser.parse("no dog and no dog")
        assert query.excluded_concepts == ["dog"]

    def test_deduplicate_mixed(self, parser):
        """Deduplication across singular/plural."""
        query = parser.parse("no dog and no dogs")
        assert query.excluded_concepts == ["dog"]

    # --- Ambiguous/Contradictory Queries ---

    def test_contradictory_query(self, parser):
        """Contradictory query: exclusion before positive."""
        query = parser.parse("No dogs with cats")
        # The parser may treat this as ambiguous or unsupported
        assert not query.is_supported or query.error_message is not None

    # --- Properties ---

    def test_is_exclusion_only_property(self, parser):
        """Test is_exclusion_only property."""
        query = parser.parse("no dog")
        assert query.is_exclusion_only

        query2 = parser.parse("A beach without people")
        assert not query2.is_exclusion_only

    def test_is_positive_only_property(self, parser):
        """Test is_positive_only property."""
        query = parser.parse("A sunset over the ocean")
        assert query.is_positive_only

        query2 = parser.parse("no dog")
        assert not query2.is_positive_only

    def test_has_multiple_exclusions_property(self, parser):
        """Test has_multiple_exclusions property."""
        query = parser.parse("no dog and no bus")
        assert query.has_multiple_exclusions

        query2 = parser.parse("no dog")
        assert not query2.has_multiple_exclusions


class TestParseSemanticQueryFunction:
    """Tests for the convenience parse_semantic_query function."""

    def test_convenience_function(self):
        """Test convenience function works."""
        query = parse_semantic_query("no dog")
        assert query.is_supported
        assert query.excluded_concepts == ["dog"]

    def test_custom_supported_concepts(self):
        """Test with custom supported concepts."""
        query = parse_semantic_query("no apple", supported_concepts=["apple", "banana"])
        assert query.is_supported
        assert query.excluded_concepts == ["apple"]


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])