"""Medical query parser for Phase 5 synthetic development.

Supports exactly three pathology concepts with appropriate synonyms.
Parses positive intent, explicit negative constraints, multiple exclusions.
Rejects unsupported exclusions rather than silently ignoring them.
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple
from enum import Enum

from src.medical_constants import (
    MEDICAL_FINDINGS,
    SYNONYM_TO_CANONICAL,
    MedicalLabelPolicy,
)


class MedicalQueryError(Enum):
    """Structured error codes for medical query parsing."""
    UNSUPPORTED_CONCEPT = "unsupported_concept"
    CONTRADICTORY_QUERY = "contradictory_query"
    AMBIGUOUS_QUERY = "ambiguous_query"
    EMPTY_QUERY = "empty_query"
    NO_EXCLUSION_SPECIFIED = "no_exclusion_specified"


@dataclass
class MedicalParsedQuery:
    """Parsed medical query with positive intent and exclusions."""
    original: str
    positive_intent: str = ""
    excluded_findings: List[str] = field(default_factory=list)  # Canonical finding names
    unsupported_exclusions: List[str] = field(default_factory=list)
    is_supported: bool = True
    error: Optional[MedicalQueryError] = None
    error_message: Optional[str] = None
    warning_message: Optional[str] = None

    @property
    def is_exclusion_only(self) -> bool:
        return bool(self.excluded_findings) and not self.positive_intent

    @property
    def is_positive_only(self) -> bool:
        return bool(self.positive_intent) and not self.excluded_findings

    @property
    def has_multiple_exclusions(self) -> bool:
        return len(self.excluded_findings) > 1


class MedicalNegationParser:
    """Rule-based parser for medical semantic negation queries.

    Supported concepts (exactly three):
    - Pleural Effusion (synonyms: effusion, pleural effusion)
    - Cardiomegaly (synonyms: enlarged cardiac silhouette, cardiomegaly, enlarged heart)
    - Edema (synonyms: pulmonary edema, pulmonary oedema, edema)

    Negation triggers:
    - no
    - without
    - excluding
    - free of
    - free from
    - not containing

    Positive intent triggers:
    - images of / photos of / pictures of
    - showing
    - containing
    - with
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

    # Positive intent patterns (ordered by specificity)
    POSITIVE_PATTERNS = [
        (r"\bimages?\s+of\s+", "images of"),
        (r"\bphotos?\s+of\s+", "photos of"),
        (r"\bpictures?\s+of\s+", "pictures of"),
        (r"\bshowing\s+", "showing"),
        (r"\bcontaining\s+", "containing"),
        (r"\bwith\s+", "with"),
    ]

    # Conjunctions within exclusion clauses (ordered by length - longest first for proper splitting)
    CONJUNCTION_PATTERNS = [
        r"\s*,\s*",
        r"\s+or\s+",
        r"\s+and\s+",
    ]

    # Stop words to ignore when extracting unknown concepts
    STOP_WORDS = {
        "and", "or", "the", "a", "an", "of", "in", "on", "with",
        "for", "to", "from", "by", "no", "without", "excluding",
        "free", "images", "image", "photo", "photos", "picture",
        "pictures", "containing", "showing", "not", "but",
        "chest", "xray", "x-ray", "radiograph", "scan",
    }

    def __init__(self):
        self.supported_findings = set(MEDICAL_FINDINGS)
        self.synonym_map = SYNONYM_TO_CANONICAL.copy()

    def parse(self, query: str) -> MedicalParsedQuery:
        """Parse natural language medical query into structured semantic query."""
        if not query or not query.strip():
            return MedicalParsedQuery(
                original=query,
                is_supported=True,
                error=MedicalQueryError.EMPTY_QUERY,
                error_message="Empty query - no concepts specified",
                warning_message="Empty query - no concepts specified",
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

        # Find the first positive trigger (masking negation region)
        positive_match = None
        positive_end = 0
        positive_trigger = None

        if negation_match:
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
                    return MedicalParsedQuery(
                        original=original,
                        is_supported=False,
                        error=MedicalQueryError.CONTRADICTORY_QUERY,
                        error_message="Contradictory query: exclusion before positive intent not supported",
                    )
                # Positive trigger is before or overlapping negation trigger
            # Extract positive intent as text BEFORE the negation trigger
            positive_text = original[:negation_match.start()].strip()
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

        # Extract excluded findings
        excluded_findings, unsupported_excluded = self._extract_excluded_findings(excluded_text)

        # Deduplicate while preserving order
        excluded_findings = list(dict.fromkeys(excluded_findings))
        unsupported_excluded = list(dict.fromkeys(unsupported_excluded))

        # Build result
        result = MedicalParsedQuery(
            original=original,
            positive_intent=positive_intent,
            excluded_findings=excluded_findings,
            unsupported_exclusions=unsupported_excluded,
        )

        # Handle validation
        if has_negation and not excluded_findings:
            result.is_supported = False
            result.error = MedicalQueryError.UNSUPPORTED_CONCEPT
            result.error_message = (
                f"No supported findings found in exclusion. "
                f"Supported: {', '.join(sorted(self.supported_findings))}"
            )
        elif unsupported_excluded:
            result.warning_message = f"Unsupported findings ignored: {', '.join(unsupported_excluded)}"

        return result

    def _clean_positive_intent(self, text: str) -> str:
        """Clean and normalize positive intent text."""
        if not text:
            return ""
        text = text.strip().rstrip(".,;!?")
        return text.strip()

    def _extract_excluded_findings(self, text: str) -> Tuple[List[str], List[str]]:
        """Extract finding names from exclusion text.

        Returns:
            Tuple of (supported_findings, unsupported_words)
        """
        supported = []
        unknown = []
        text_lower = text.lower()

        # Check for exact matches of supported findings and synonyms
        for finding in self.supported_findings:
            if re.search(rf"\b{re.escape(finding.lower())}\b", text_lower):
                supported.append(finding)

        for synonym, canonical in self.synonym_map.items():
            if re.search(rf"\b{re.escape(synonym)}\b", text_lower) and canonical not in supported:
                supported.append(canonical)

        # Split on conjunctions to extract individual concept phrases
        segments = [text_lower]
        for pattern in self.CONJUNCTION_PATTERNS:
            new_segments = []
            for seg in segments:
                new_segments.extend(re.split(pattern, seg))
            segments = new_segments

        # Now check each split segment for unknown concepts
        for segment in segments:
            segment = segment.strip().rstrip(".,;!?")
            if not segment:
                continue
            # Check if segment matches any supported finding or synonym
            matched = False
            for finding in self.supported_findings:
                if re.search(rf"\b{re.escape(finding.lower())}\b", segment):
                    matched = True
                    break
            if not matched:
                for synonym in self.synonym_map:
                    if re.search(rf"\b{re.escape(synonym)}\b", segment):
                        matched = True
                        break
            if not matched:
                # Check if segment contains only stop words
                segment_words = segment.split()
                if all(w in self.STOP_WORDS for w in segment_words):
                    continue
                if segment not in unknown:
                    unknown.append(segment)

        return supported, unknown


def parse_medical_query(query: str) -> MedicalParsedQuery:
    """Convenience function to parse a medical semantic query."""
    parser = MedicalNegationParser()
    return parser.parse(query)