"""Semantic negation parser for natural-language COCO queries.

Deterministic, transparent parser that extracts positive intent and
excluded concepts from user queries. Supports the five frozen COCO
concepts: dog, bus, bicycle, horse, person.
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Set

from src.constants import FROZEN_CONCEPTS


@dataclass
class SemanticQuery:
    """Parsed semantic query with positive intent and exclusions."""
    original: str
    positive_intent: str = ""           # e.g., "A beach", "A city street"
    excluded_concepts: List[str] = field(default_factory=list)  # e.g., ["person", "dog"]
    is_supported: bool = True
    error_message: Optional[str] = None
    warning_message: Optional[str] = None

    @property
    def is_exclusion_only(self) -> bool:
        """True if query only has exclusions, no positive intent."""
        return bool(self.excluded_concepts) and not self.positive_intent

    @property
    def is_positive_only(self) -> bool:
        """True if query only has positive intent, no exclusions."""
        return bool(self.positive_intent) and not self.excluded_concepts

    @property
    def has_multiple_exclusions(self) -> bool:
        """True if multiple excluded concepts."""
        return len(self.excluded_concepts) > 1


class SemanticNegationParser:
    """Rule-based parser for semantic negation queries.

    Supports negation expressions:
    - no
    - without
    - excluding
    - free of
    - free from
    - not containing

    Handles singular/plural forms and defined synonyms for:
    - dog / dogs
    - bus / buses
    - bicycle / bicycles
    - horse / horses
    - person / people / persons

    Preserves arbitrary positive semantic descriptions.
    """

    # Negation trigger patterns (ordered by specificity - longest first)
    NEGATION_PATTERNS = [
        (r"\bnot\s+containing\s+", "not containing"),
        (r"\bfree\s+from\s+", "free from"),
        (r"\bfree\s+of\s+", "free of"),
        (r"\bexcluding\s+", "excluding"),
        (r"\bwithout\s+", "without"),
        (r"\bno\s+", "no"),
    ]

    # Positive intent patterns (ordered by specificity - longest first)
    # "with" must come after "without" and "with" not in "without"
    POSITIVE_PATTERNS = [
        (r"\bimages?\s+of\s+", "images of"),
        (r"\bphotos?\s+of\s+", "photos of"),
        (r"\bpictures?\s+of\s+", "pictures of"),
        (r"\bshowing\s+", "showing"),
        (r"\bcontaining\s+", "containing"),
        (r"\bwith\s+", "with"),
    ]

    # Conjunctions within exclusion clauses
    CONJUNCTION_PATTERNS = [
        r"\s+and\s+",
        r"\s+or\s+",
        r",\s*",
    ]

    # Concept synonyms (plural -> canonical)
    CONCEPT_ALIASES = {
        "dogs": "dog",
        "buses": "bus",
        "bicycles": "bicycle",
        "horses": "horse",
        "people": "person",
        "persons": "person",
    }

    # Stop words to ignore when extracting unknown concepts
    STOP_WORDS = {
        "and", "or", "the", "a", "an", "of", "in", "on", "with",
        "for", "to", "from", "by", "no", "without", "excluding",
        "free", "images", "image", "photo", "photos", "picture",
        "pictures", "containing", "showing", "not", "but",
    }

    def __init__(self, supported_concepts: List[str] = None):
        self.supported_concepts = set(supported_concepts or FROZEN_CONCEPTS)
        self.canonical_concepts = {c: c for c in self.supported_concepts}
        self.canonical_concepts.update(self.CONCEPT_ALIASES)

    def parse(self, query: str) -> SemanticQuery:
        """Parse natural language query into structured semantic query.

        Args:
            query: Raw user query string

        Returns:
            SemanticQuery with positive_intent, excluded_concepts,
            and validation status
        """
        if not query or not query.strip():
            return SemanticQuery(
                original=query,
                is_supported=True,
                warning_message="Empty query - no concepts specified"
            )

        original = query.strip()
        query_lower = original.lower()

        # Find the first negation trigger
        negation_match = None
        negation_end = 0
        negation_trigger = None

        for pattern, trigger_name in self.NEGATION_PATTERNS:
            match = re.search(pattern, query_lower)
            if match:
                negation_match = match
                negation_end = match.end()
                negation_trigger = trigger_name
                break

        # Find the first positive trigger (excluding regions matched by negation)
        positive_match = None
        positive_end = 0
        positive_trigger = None

        if negation_match:
            # Mask out the negation trigger region to avoid matching "containing" in "not containing"
            masked_query = (
                query_lower[:negation_match.start()] +
                " " * (negation_match.end() - negation_match.start()) +
                query_lower[negation_match.end():]
            )
        else:
            masked_query = query_lower

        for pattern, trigger_name in self.POSITIVE_PATTERNS:
            match = re.search(pattern, masked_query)
            if match:
                positive_match = match
                positive_end = match.end()
                positive_trigger = trigger_name
                break

        # Determine query structure
        has_negation = negation_match is not None
        has_positive = positive_match is not None

        # Handle queries with negation triggers
        if has_negation:
            if has_positive:
                # Both triggers present - check for contradictory order
                if negation_end <= positive_match.start():
                    # Negative comes before positive: "No dogs with cats" - ambiguous
                    return SemanticQuery(
                        original=original,
                        is_supported=False,
                        error_message="Contradictory query: exclusion before positive intent not supported"
                    )
                # Positive trigger is before negation trigger or overlapping
                # Use text before negation as positive intent (handles "A beach without people",
                # "A street with cars but no buses", etc.)
                # We don't use positive_end as the boundary because "with cars" should be included
            # Extract positive intent as text BEFORE the negation trigger
            positive_text = original[:negation_match.start()].strip()
            # Strip trailing conjunction words like "but"
            positive_text = re.sub(r"\s+(but|and|or)\s*$", "", positive_text, flags=re.IGNORECASE).strip()
            excluded_text = original[negation_end:].strip()
        elif has_positive:
            # Only positive trigger found
            positive_text = original[positive_end:].strip()
            excluded_text = ""
        else:
            # No explicit trigger - treat as positive intent
            positive_text = original
            excluded_text = ""

        # Extract positive intent (preserve as-is, just clean up)
        positive_intent = self._clean_positive_intent(positive_text)

        # Extract excluded concepts
        excluded_concepts, unsupported_excluded = self._extract_excluded_concepts(excluded_text)

        # Deduplicate excluded concepts
        excluded_concepts = list(dict.fromkeys(excluded_concepts))  # preserves order

        # Validate supported concepts
        supported_excluded = [c for c in excluded_concepts if c in self.supported_concepts]
        unsupported_excluded = [c for c in unsupported_excluded if c not in self.supported_concepts]

        # Build result
        result = SemanticQuery(
            original=original,
            positive_intent=positive_intent,
            excluded_concepts=supported_excluded,
        )

        # Handle cases
        if has_negation and not supported_excluded:
            result.is_supported = False
            result.error_message = (
                f"No supported concepts found in exclusion. "
                f"Supported: {', '.join(sorted(self.supported_concepts))}"
            )
        elif unsupported_excluded:
            result.warning_message = f"Unsupported concepts ignored: {', '.join(unsupported_excluded)}"

        return result

    def _clean_positive_intent(self, text: str) -> str:
        """Clean and normalize positive intent text."""
        if not text:
            return ""
        # Remove trailing punctuation and extra whitespace
        text = text.strip().rstrip(".,;!?")
        # Note: we preserve leading articles ("A beach", "The park") as they are part of the semantic description
        return text.strip()

    def _extract_excluded_concepts(self, text: str) -> Tuple[List[str], List[str]]:
        """Extract concept names from exclusion text.

        Returns:
            Tuple of (supported_concepts, unsupported_words)
        """
        supported = []
        unknown = []
        text_lower = text.lower()

        # Check for exact matches of supported concepts and aliases
        for concept in self.supported_concepts:
            if re.search(rf"\b{re.escape(concept)}\b", text_lower):
                supported.append(concept)

        for alias, canonical in self.CONCEPT_ALIASES.items():
            if re.search(rf"\b{re.escape(alias)}\b", text_lower) and canonical not in supported:
                supported.append(canonical)

        # Extract all words and identify unknown ones
        words = re.findall(r'\b\w+\b', text_lower)
        for word in words:
            if word in self.supported_concepts or word in self.CONCEPT_ALIASES:
                continue
            if word in self.STOP_WORDS:
                continue
            if word not in unknown:
                unknown.append(word)

        return supported, unknown


def parse_semantic_query(query: str, supported_concepts: List[str] = None) -> SemanticQuery:
    """Convenience function to parse a semantic query."""
    parser = SemanticNegationParser(supported_concepts)
    return parser.parse(query)