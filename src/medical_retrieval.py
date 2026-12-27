"""Medical semantic retrieval engine for Phase 5 synthetic development.

Implements three medical research workflows:
A. Conventional medical semantic retrieval
B. Semantic + Exclusion
C. Calibrated Exclusion

Uses synthetic fixtures during Phase 5. Real-data mode disabled by default.
"""

import warnings
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Set

import numpy as np

from src.medical_constants import (
    MEDICAL_FINDINGS,
    MEDICAL_ALPHA,
    MEDICAL_DELTA,
    MEDICAL_MIN_YIELD,
    MIN_RETURNED_FOR_SUPPORTED,
    SYNTHETIC_DEV_SEED,
    SYNTHETIC_MODE_LABEL,
    REAL_DATA_ACCESS_ENABLED,
    MedicalLabelPolicy,
)
from src.medical_query_parser import (
    MedicalParsedQuery,
    MedicalNegationParser,
    parse_medical_query,
    MedicalQueryError,
)
from src.medical_evidence import (
    MedicalEvidenceAdapter,
    MedicalEvidenceConfig,
    EvidenceSourceType,
    TrainedHeadArtifact,
    CalibrationThreshold,
    create_medical_evidence_adapter,
    RealDataAccessError,
    ArtifactValidationError,
)


class MedicalRetrievalMode(Enum):
    """Three distinct medical retrieval modes."""
    CONVENTIONAL = "conventional"              # Mode A: Full query biomedical similarity
    SEMANTIC_EXCLUSION = "semantic_exclusion"  # Mode B: Positive intent + exclusion filters
    CALIBRATED = "calibrated"                  # Mode C: Calibrated exclusion workflow


class MedicalEvidenceSource(Enum):
    """Evidence source for medical retrieval."""
    BIOMEDCLIP_TRAINED_HEAD = "biomedclip_trained_head"  # Trained linear head probability
    BIOMEDCLIP_ZERO_SHOT = "biomedclip_zero_shot"        # Zero-shot cosine similarity


@dataclass
class MedicalRetrievalResult:
    """Single medical retrieval result item."""
    image_id: str
    patient_id: str
    study_id: str
    view_position: str
    scores: Dict[str, float]                    # finding -> presence score (probability or cosine)
    labels: Dict[str, Optional[int]]            # finding -> 1/0/-1/None (reference label)
    semantic_relevance: float                   # Similarity to positive intent (Mode A/B)
    exclusion_passed: Dict[str, bool]           # finding -> passed exclusion filter
    rank: int                                   # 1-indexed rank in final results
    retrieved_conventional: bool = False
    retrieved_semantic: bool = False
    retrieved_calibrated: Dict[str, bool] = field(default_factory=dict)


@dataclass
class MedicalRetrievalSummary:
    """Summary of medical retrieval run."""
    query: MedicalParsedQuery
    mode: MedicalRetrievalMode
    source: MedicalEvidenceSource
    alpha: float
    delta: float
    threshold: Optional[float] = None
    top_k: int = 50
    total_patients: int = 0
    eligible_patients: int = 0              # After exclusion filtering, before top-K
    displayed_patients: int = 0             # After top-K truncation
    retrieved_conventional: int = 0
    retrieved_semantic: int = 0
    retrieved_calibrated: Dict[str, int] = field(default_factory=dict)
    abstained_findings: List[str] = field(default_factory=list)
    violations: Dict[str, int] = field(default_factory=dict)
    violation_rates: Dict[str, Optional[float]] = field(default_factory=dict)
    yields: Dict[str, float] = field(default_factory=dict)  # Eligible yield = E/N
    semantic_relevance_stats: Dict[str, float] = field(default_factory=dict)
    calibration_info: Dict[str, Any] = field(default_factory=dict)
    # Corrected metric fields
    unique_violating_patients: int = 0                    # Unique violating patients across all excluded findings
    per_finding_violation_counts: Dict[str, int] = field(default_factory=dict)
    returned_population_fraction: float = 0.0             # R/N = displayed / total
    eligible_yield: float = 0.0                           # E/N


class MedicalRetrievalEngine:
    """Unified medical retrieval engine for synthetic development."""

    def __init__(
        self,
        evidence_adapter: Optional[MedicalEvidenceAdapter] = None,
        evidence_source: MedicalEvidenceSource = MedicalEvidenceSource.BIOMEDCLIP_TRAINED_HEAD,
        seed: int = SYNTHETIC_DEV_SEED,
        synthetic_cohort_size: int = 1000,
    ):
        """Initialize medical retrieval engine.

        Args:
            evidence_adapter: Pre-configured evidence adapter (creates default if None)
            evidence_source: Evidence source to use
            seed: Random seed for reproducibility
            synthetic_cohort_size: Number of synthetic patients to generate
        """
        self.seed = seed
        self.evidence_source = evidence_source
        self.parser = MedicalNegationParser()

        # Create or use evidence adapter
        if evidence_adapter is None:
            self.evidence_adapter = create_medical_evidence_adapter(
                synthetic_mode=True,
                seed=seed,
            )
        else:
            self.evidence_adapter = evidence_adapter

        # Generate synthetic cohort
        self.image_ids, self.embeddings = self.evidence_adapter.generate_synthetic_cohort(
            n_patients=synthetic_cohort_size,
            n_images_per_patient=1,  # One frontal image per patient
        )

        # Generate synthetic scores and labels
        self.scores = self.evidence_adapter.generate_synthetic_scores(self.image_ids)
        self.labels = self.evidence_adapter.generate_synthetic_labels(self.image_ids, self.scores)

        # Patient-level grouping: map patient_id to list of image indices
        self.patient_to_indices: Dict[str, List[int]] = {}
        for idx, img_id in enumerate(self.image_ids):
            if img_id.patient_id not in self.patient_to_indices:
                self.patient_to_indices[img_id.patient_id] = []
            self.patient_to_indices[img_id.patient_id].append(idx)

        # Unique patient list
        self.unique_patients = list(self.patient_to_indices.keys())
        self.n_patients = len(self.unique_patients)

        # For calibrated mode: use frozen thresholds from calibration
        self.calibration_thresholds = {}
        for finding in MEDICAL_FINDINGS:
            cal_threshold = self.evidence_adapter.get_calibration_threshold(finding)
            self.calibration_thresholds[finding] = cal_threshold

    def parse_query(self, query: str) -> MedicalParsedQuery:
        """Parse natural language medical query."""
        return self.parser.parse(query)

    # =========================================================================
    # MODE A: Conventional Medical Semantic Retrieval
    # =========================================================================
    def conventional_retrieval(
        self,
        query: MedicalParsedQuery,
        top_k: int = 50,
        label_policy: str = MedicalLabelPolicy.BLANK_AS_NEGATIVE,
    ) -> Tuple[List[MedicalRetrievalResult], MedicalRetrievalSummary]:
        """Mode A: Encode entire original query, rank by biomedical similarity.

        Does NOT perform hidden exclusion filtering - pure semantic similarity.
        """
        # For conventional mode, encode full query using biomedical text encoder
        # In synthetic mode, we simulate by using a composite of finding scores
        # For a real implementation, this would use BiomedCLIP text encoder

        # Build composite score from all mentioned concepts
        # Positive intent concepts increase relevance, exclusion concepts decrease it
        composite_scores = np.zeros(self.n_patients)

        # For each patient, use the first image (one image per patient in synthetic)
        patient_indices = [indices[0] for indices in self.patient_to_indices.values()]

        # Extract scores for all findings for these patient-level images
        all_finding_scores = {}
        for finding in MEDICAL_FINDINGS:
            all_finding_scores[finding] = self.scores[finding][patient_indices]

        # Positive intent: if query has positive concepts, boost similarity
        # For simplicity, we use a weighted combination
        # NOTE: This is a SYNTHETIC RANKING HEURISTIC, not conventional BiomedCLIP semantic retrieval.
        # Real conventional mode would encode the full query (including exclusions) with BiomedCLIP text encoder
        # and rank by cosine similarity to image embeddings.
        if query.positive_intent:
            # Simulate: positive intent adds relevance
            # For synthetic: use average of all finding scores as "semantic relevance" proxy
            # This is NOT actual BiomedCLIP text encoding - it's a synthetic heuristic.
            semantic_relevance = np.mean([all_finding_scores[f] for f in MEDICAL_FINDINGS], axis=0)
        else:
            # No positive intent: baseline relevance
            semantic_relevance = np.ones(self.n_patients) * 0.5

        # Exclusion concepts: if query excludes findings, penalize those
        if query.excluded_findings:
            exclusion_penalty = np.zeros(self.n_patients)
            for finding in query.excluded_findings:
                if finding in all_finding_scores:
                    # High score for excluded finding = penalty (more likely to contain it)
                    exclusion_penalty += all_finding_scores[finding]
            # Combine: high semantic relevance, low exclusion penalty
            composite_scores = semantic_relevance - 0.5 * exclusion_penalty
        else:
            composite_scores = semantic_relevance

        # Rank by descending composite score
        ranked_patient_indices = np.argsort(-composite_scores)[:top_k]

        # Build results
        results = []
        for rank, patient_idx in enumerate(ranked_patient_indices):
            patient_id = self.unique_patients[patient_idx]
            image_idx = self.patient_to_indices[patient_id][0]
            img_id = self.image_ids[image_idx]

            result = MedicalRetrievalResult(
                image_id=img_id.image_id,
                patient_id=img_id.patient_id,
                study_id=img_id.study_id,
                view_position=img_id.view_position,
                scores={f: float(self.scores[f][image_idx]) for f in MEDICAL_FINDINGS},
                labels={f: self.labels[f][image_idx] for f in MEDICAL_FINDINGS},
                semantic_relevance=float(composite_scores[patient_idx]),
                exclusion_passed={f: True for f in MEDICAL_FINDINGS},  # No filtering in Mode A
                rank=rank + 1,
                retrieved_conventional=True,
            )
            results.append(result)

        # Calculate retrospective reference violations for excluded findings
        # Apply label policy for violation counting
        violations = {}
        violation_rates = {}
        yields = {}
        unique_violating_patients = set()
        per_finding_violation_counts = {}

        for finding in query.excluded_findings:
            if results:
                n_viol = 0
                for r in results:
                    raw_label = r.labels.get(finding)
                    mapped = MedicalLabelPolicy.map_label(
                        type('obj', (object,), {'value': raw_label})(),
                        label_policy
                    )
                    if mapped == 1:
                        n_viol += 1

                n_ret = len(results)
                n_evaluable = sum(
                    MedicalLabelPolicy.map_label(
                        type('obj', (object,), {
                            'value': r.labels.get(finding)
                        })(),
                        label_policy
                    ) is not None
                    for r in results
                )
                violations[finding] = n_viol
                violation_rates[finding] = (
                    n_viol / n_evaluable
                    if n_evaluable > 0 else None
                )
                yields[finding] = 1.0  # All eligible in conventional mode
                per_finding_violation_counts[finding] = n_viol
                for r in results:
                    raw_label = r.labels.get(finding)
                    mapped = MedicalLabelPolicy.map_label(
                        type('obj', (object,), {'value': raw_label})(),
                        label_policy
                    )
                    if mapped == 1:
                        unique_violating_patients.add(r.patient_id)
            else:
                violations[finding] = 0
                violation_rates[finding] = None
                yields[finding] = 0.0
                per_finding_violation_counts[finding] = 0

        unique_violating_count = len(unique_violating_patients)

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

        summary = MedicalRetrievalSummary(
            query=query,
            mode=MedicalRetrievalMode.CONVENTIONAL,
            source=self.evidence_source,
            alpha=MEDICAL_ALPHA,
            delta=MEDICAL_DELTA,
            top_k=top_k,
            total_patients=self.n_patients,
            eligible_patients=self.n_patients,
            displayed_patients=len(results),
            retrieved_conventional=len(results),
            violations=violations,
            violation_rates=violation_rates,
            yields=yields,
            semantic_relevance_stats=semantic_stats,
            unique_violating_patients=unique_violating_count,
            per_finding_violation_counts=per_finding_violation_counts,
            returned_population_fraction=len(results) / self.n_patients if self.n_patients > 0 else 0.0,
            eligible_yield=1.0,
        )

        return results, summary

    # =========================================================================
    # MODE B: Semantic + Exclusion
    # =========================================================================
    def semantic_exclusion_retrieval(
        self,
        query: MedicalParsedQuery,
        top_k: int = 50,
        use_exploratory_threshold: bool = False,
        exploratory_threshold: Optional[float] = None,
        label_policy: str = MedicalLabelPolicy.BLANK_AS_NEGATIVE,
    ) -> Tuple[List[MedicalRetrievalResult], MedicalRetrievalSummary]:
        """Mode B: Semantic ranking + exclusion filtering.

        1. Extract positive intent from query
        2. Encode positive intent using biomedical text encoder
        3. Compute semantic similarity to all patient images
        4. Get exclusion scores from trained heads
        5. Apply exclusion thresholds (intersection for multiple exclusions)
        6. Rank eligible patients by positive semantic relevance
        7. Return top-K eligible patients
        """
        # 1. Encode positive intent
        # In synthetic mode: simulate semantic relevance
        if query.positive_intent:
            # Use average of finding scores as proxy for semantic relevance
            patient_indices = [indices[0] for indices in self.patient_to_indices.values()]
            semantic_relevance = np.mean([self.scores[f][patient_indices] for f in MEDICAL_FINDINGS], axis=0)
        else:
            # No positive intent: uniform relevance
            semantic_relevance = np.ones(self.n_patients) * 0.5

        # 2. Determine thresholds for each excluded finding
        excluded_findings = query.excluded_findings
        exclusion_thresholds = {}
        exclusion_cal_info = {}

        if not excluded_findings:
            # No exclusions - just semantic ranking
            ranked_patient_indices = np.argsort(-semantic_relevance)[:top_k]
            return self._build_results_from_patient_indices(
                ranked_patient_indices, query, semantic_relevance,
                MedicalRetrievalMode.SEMANTIC_EXCLUSION,
                top_k, eligible_count=self.n_patients,
                exclusion_thresholds={},
                exclusion_cal_info={},
            )

        for finding in excluded_findings:
            if use_exploratory_threshold and exploratory_threshold is not None:
                # Use explicit user-provided threshold (exploratory)
                exclusion_thresholds[finding] = exploratory_threshold
                exclusion_cal_info[finding] = {
                    "threshold": exploratory_threshold,
                    "threshold_idx": None,
                    "certified": False,
                    "abstained": False,
                    "exploratory": True,
                    "label": f"exploratory (threshold={exploratory_threshold:.4f})",
                }
            else:
                # Use frozen calibrated threshold (blank-as-negative policy)
                cal_threshold = self.calibration_thresholds.get(finding)
                if cal_threshold:
                    exclusion_thresholds[finding] = cal_threshold.threshold
                    exclusion_cal_info[finding] = {
                        "threshold": cal_threshold.threshold,
                        "threshold_idx": cal_threshold.threshold_index,
                        "certified_on_calibration_population": True,
                        "certified_on_evaluation_population": False,
                        "abstained": False,
                        "exploratory": False,
                        "mode": "threshold_simulation_synthetic",
                        "note": "Frozen blank-as-negative calibration threshold applied to synthetic data. "
                               "This is a threshold SIMULATION, not statistical calibration on the evaluation population.",
                        "calibration_n": cal_threshold.calibration_metadata.get("n_eligible_cal", 0),
                        "calibration_positives": cal_threshold.calibration_metadata.get("n_pos_cal", 0),
                        "yield_at_selected": cal_threshold.calibration_metadata.get("yield_cal", 0),
                        "n_returned_at_selected": cal_threshold.calibration_metadata.get("n_returned_cal", 0),
                        "n_violations_at_selected": cal_threshold.calibration_metadata.get("n_violations_cal", 0),
                        "label": "frozen blank-as-negative calibration (threshold simulation on synthetic data)",
                    }
                else:
                    # No calibration available - conservative: exclude all (abstention)
                    exclusion_cal_info[finding] = {
                        "threshold": None,
                        "threshold_idx": None,
                        "certified_on_calibration_population": False,
                        "certified_on_evaluation_population": False,
                        "abstained": True,
                        "exploratory": False,
                        "mode": "abstention",
                        "note": "No frozen calibration available for this finding. Conservative abstention - no patients returned.",
                        "label": "no frozen calibration available - abstained",
                    }

        # 3. Apply exclusion filters (intersection for multiple findings)
        # For each patient, check if their score <= threshold for ALL excluded findings
        patient_indices = [indices[0] for indices in self.patient_to_indices.values()]
        pass_mask = np.ones(self.n_patients, dtype=bool)
        exclusion_passed_per_finding = {}

        for finding in excluded_findings:
            if finding in exclusion_thresholds:
                thresh = exclusion_thresholds[finding]
                scores = self.scores[finding][patient_indices]
                concept_passed = scores <= thresh  # Score <= threshold = "no finding"
                exclusion_passed_per_finding[finding] = concept_passed
                pass_mask = pass_mask & concept_passed
            else:
                # No threshold available - exclude all (conservative)
                exclusion_passed_per_finding[finding] = np.zeros(self.n_patients, dtype=bool)
                pass_mask = pass_mask & False

        eligible_patient_indices = np.where(pass_mask)[0]
        eligible_count = len(eligible_patient_indices)

        # 4. Rank eligible patients by semantic relevance
        if eligible_count > 0:
            eligible_relevance = semantic_relevance[eligible_patient_indices]
            ranked_local = np.argsort(-eligible_relevance)[:top_k]
            ranked_patient_indices = eligible_patient_indices[ranked_local]
        else:
            ranked_patient_indices = np.array([], dtype=int)

        return self._build_results_from_patient_indices(
            ranked_patient_indices, query, semantic_relevance,
            MedicalRetrievalMode.SEMANTIC_EXCLUSION,
            top_k, eligible_count=eligible_count,
            exclusion_thresholds=exclusion_thresholds,
            exclusion_cal_info=exclusion_cal_info,
            exclusion_passed_per_finding=exclusion_passed_per_finding,
            label_policy=label_policy,
        )

    def _build_results_from_patient_indices(
        self,
        ranked_patient_indices: np.ndarray,
        query: MedicalParsedQuery,
        semantic_relevance: np.ndarray,
        mode: MedicalRetrievalMode,
        top_k: int,
        eligible_count: int,
        exclusion_thresholds: Dict[str, float],
        exclusion_cal_info: Dict[str, Dict],
        exclusion_passed_per_finding: Optional[Dict[str, np.ndarray]] = None,
        label_policy: str = MedicalLabelPolicy.BLANK_AS_NEGATIVE,
    ) -> Tuple[List[MedicalRetrievalResult], MedicalRetrievalSummary]:
        """Build result objects from ranked patient indices."""
        results = []
        for rank, patient_idx in enumerate(ranked_patient_indices):
            patient_id = self.unique_patients[patient_idx]
            image_idx = self.patient_to_indices[patient_id][0]
            img_id = self.image_ids[image_idx]

            # Determine per-finding exclusion pass status
            exclusion_passed = {}
            for finding in MEDICAL_FINDINGS:
                if exclusion_passed_per_finding and finding in exclusion_passed_per_finding:
                    val = exclusion_passed_per_finding[finding]
                    exclusion_passed[finding] = bool(val[patient_idx])
                else:
                    exclusion_passed[finding] = True

            sem_relevance = float(semantic_relevance[patient_idx])

            result = MedicalRetrievalResult(
                image_id=img_id.image_id,
                patient_id=img_id.patient_id,
                study_id=img_id.study_id,
                view_position=img_id.view_position,
                scores={f: float(self.scores[f][image_idx]) for f in MEDICAL_FINDINGS},
                labels={f: self.labels[f][image_idx] for f in MEDICAL_FINDINGS},
                semantic_relevance=sem_relevance,
                exclusion_passed=exclusion_passed,
                rank=rank + 1,
                retrieved_semantic=(mode == MedicalRetrievalMode.SEMANTIC_EXCLUSION),
            )
            results.append(result)

        # Compute violation statistics for excluded findings
        # Apply label policy for violation counting (DEF-008 fix)
        violations = {}
        violation_rates = {}
        yields = {}
        unique_violating_patients = {}  # Track unique violating patients per finding

        for finding in query.excluded_findings:
            if results:
                # Apply label policy to determine violations
                n_viol = 0
                for r in results:
                    raw_label = r.labels.get(finding)
                    mapped = MedicalLabelPolicy.map_label(
                        type('obj', (object,), {'value': raw_label})(),
                        label_policy
                    )
                    if mapped == 1:
                        n_viol += 1

                n_ret = len(results)
                n_evaluable = sum(
                    MedicalLabelPolicy.map_label(
                        type('obj', (object,), {
                            'value': r.labels.get(finding)
                        })(),
                        label_policy
                    ) is not None
                    for r in results
                )
                violations[finding] = n_viol
                violation_rates[finding] = (
                    n_viol / n_evaluable
                    if n_evaluable > 0 else None
                )
                yields[finding] = eligible_count / self.n_patients if self.n_patients > 0 else 0.0

                unique_violating_patients[finding] = set(
                    r.patient_id for r in results
                    if MedicalLabelPolicy.map_label(
                        type('obj', (object,), {'value': r.labels.get(finding)})(),
                        label_policy
                    ) == 1
                )
            else:
                violations[finding] = 0
                violation_rates[finding] = None
                yields[finding] = 0.0
                unique_violating_patients[finding] = set()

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

        # Compute unique violating patients across all excluded findings
        all_violating_patients = set()
        for finding in query.excluded_findings:
            all_violating_patients.update(unique_violating_patients.get(finding, set()))
        unique_violating_count = len(all_violating_patients)

        # Per-finding violation counts
        per_finding_violation_counts = {f: violations.get(f, 0) for f in query.excluded_findings}

        # Identify abstained findings
        abstained_findings = [
            f for f, info in exclusion_cal_info.items()
            if info.get("abstained", False)
        ]

        summary = MedicalRetrievalSummary(
            query=query,
            mode=mode,
            source=self.evidence_source,
            alpha=MEDICAL_ALPHA,
            delta=MEDICAL_DELTA,
            threshold=exclusion_thresholds.get(query.excluded_findings[0]) if exclusion_thresholds and query.excluded_findings else None,
            top_k=top_k,
            total_patients=self.n_patients,
            eligible_patients=eligible_count,
            displayed_patients=len(results),
            retrieved_semantic=len(results) if mode == MedicalRetrievalMode.SEMANTIC_EXCLUSION else 0,
            retrieved_calibrated={},
            abstained_findings=abstained_findings,
            violations=violations,
            violation_rates=violation_rates,
            yields=yields,
            semantic_relevance_stats=semantic_stats,
            calibration_info=exclusion_cal_info,
            unique_violating_patients=unique_violating_count,
            per_finding_violation_counts=per_finding_violation_counts,
            returned_population_fraction=len(results) / self.n_patients if self.n_patients > 0 else 0.0,
            eligible_yield=eligible_count / self.n_patients if self.n_patients > 0 else 0.0,
        )

        return results, summary

    # =========================================================================
    # MODE C: Calibrated Exclusion
    # =========================================================================
    def calibrated_retrieval(
        self,
        query: MedicalParsedQuery,
        label_policy: str = MedicalLabelPolicy.BLANK_AS_NEGATIVE,
    ) -> Tuple[List[MedicalRetrievalResult], MedicalRetrievalSummary]:
        """Mode C: Calibrated exclusion with statistical abstention.

        Requirements:
        - Single excluded finding only
        - No additional positive semantic restrictions
        - Uses frozen blank-as-negative calibration thresholds
        - Genuine statistical abstention (returns 0 patients if no threshold certifies)
        - Full eligible retrieval set (pagination only for display)
        - Explicit label policy for evaluation (not for retrieval)
        """
        # Validate: single exclusion, no positive intent
        if query.positive_intent:
            raise ValueError(
                "Calibrated mode does not support positive intent. "
                "Use 'Semantic + Exclusion' mode."
            )
        if len(query.excluded_findings) != 1:
            raise ValueError(
                "Calibrated mode requires exactly one excluded finding."
            )

        finding = query.excluded_findings[0]
        cal_threshold = self.calibration_thresholds.get(finding)

        if cal_threshold is None:
            # No frozen calibration - genuine abstention
            summary = MedicalRetrievalSummary(
                query=query,
                mode=MedicalRetrievalMode.CALIBRATED,
                source=self.evidence_source,
                alpha=MEDICAL_ALPHA,
                delta=MEDICAL_DELTA,
                total_patients=self.n_patients,
                eligible_patients=0,
                displayed_patients=0,
                retrieved_calibrated={finding: 0},
                abstained_findings=[finding],
                violations={finding: 0},
                violation_rates={finding: None},
                yields={finding: 0.0},
                calibration_info={
                    finding: {
                        "threshold": None,
                        "threshold_idx": None,
                        "certified": False,
                        "abstained": True,
                        "label": "no frozen calibration available",
                    }
                },
                unique_violating_patients=0,
                per_finding_violation_counts={finding: 0},
                returned_population_fraction=0.0,
                eligible_yield=0.0,
            )
            return [], summary

        threshold = cal_threshold.threshold
        scores = self.scores[finding]
        patient_indices = [indices[0] for indices in self.patient_to_indices.values()]
        patient_scores = scores[patient_indices]
        patient_labels = [self.labels[finding][idx] for idx in patient_indices]

        # Apply threshold: keep patients with score <= threshold
        retrieved_mask = patient_scores <= threshold
        retrieved_patient_indices = np.where(retrieved_mask)[0]
        n_retrieved = len(retrieved_patient_indices)

        # Count violations using specified label policy
        n_violations = 0
        for idx in retrieved_patient_indices:
            raw_label = patient_labels[idx]
            mapped = MedicalLabelPolicy.map_label(
                type('obj', (object,), {'value': raw_label})(),
                label_policy
            )
            if mapped == 1:
                n_violations += 1

        n_evaluable = sum(
            MedicalLabelPolicy.map_label(
                type('obj', (object,), {
                    'value': patient_labels[idx]
                })(),
                label_policy
            ) is not None
            for idx in retrieved_patient_indices
        )
        violation_rate = (
            n_violations / n_evaluable
            if n_evaluable > 0 else None
        )
        yield_rate = n_retrieved / self.n_patients if self.n_patients > 0 else 0.0

        # Build results for ALL retrieved patients (not top-K truncated)
        # No display limit - statistics and results use the same full retrieval set

        results = []
        for rank, patient_idx in enumerate(retrieved_patient_indices):
            patient_id = self.unique_patients[patient_idx]
            image_idx = self.patient_to_indices[patient_id][0]
            img_id = self.image_ids[image_idx]

            result = MedicalRetrievalResult(
                image_id=img_id.image_id,
                patient_id=img_id.patient_id,
                study_id=img_id.study_id,
                view_position=img_id.view_position,
                scores={f: float(self.scores[f][image_idx]) for f in MEDICAL_FINDINGS},
                labels={f: self.labels[f][image_idx] for f in MEDICAL_FINDINGS},
                semantic_relevance=0.0,  # Not used in calibrated mode
                exclusion_passed={finding: True},
                rank=rank + 1,
                retrieved_calibrated={finding: True},
            )
            results.append(result)

        eligible_yield = n_retrieved / self.n_patients if self.n_patients > 0 else 0.0
        returned_population_fraction = n_retrieved / self.n_patients if self.n_patients > 0 else 0.0

        # FIX: violation_rates = V/R (violations/displayed), not V/E
        # In calibrated mode, displayed_patients = eligible_patients = n_retrieved
        # Preserve policy-aware violation rate computed above.

        summary = MedicalRetrievalSummary(
            query=query,
            mode=MedicalRetrievalMode.CALIBRATED,
            source=self.evidence_source,
            alpha=MEDICAL_ALPHA,
            delta=MEDICAL_DELTA,
            threshold=threshold,
            total_patients=self.n_patients,
            eligible_patients=n_retrieved,
            displayed_patients=n_retrieved,
            retrieved_calibrated={finding: n_retrieved},
            abstained_findings=[],
            violations={finding: n_violations},
            violation_rates={finding: violation_rate},
            yields={finding: yield_rate},
            semantic_relevance_stats={},
            calibration_info={
                finding: {
                    "threshold": threshold,
                    "threshold_idx": cal_threshold.threshold_index,
                    "certified_on_calibration_population": True,
                    "certified_on_evaluation_population": False,
                    "abstained": False,
                    "mode": "threshold_simulation_synthetic",
                    "note": "Frozen blank-as-negative calibration thresholds applied to synthetic data. "
                           "This is a threshold SIMULATION, not statistical calibration on the evaluation population. "
                           "Certification claims apply only to the original calibration population.",
                    "calibration_n": cal_threshold.calibration_metadata.get("n_eligible_cal", 0),
                    "calibration_positives": cal_threshold.calibration_metadata.get("n_pos_cal", 0),
                    "yield_at_selected": cal_threshold.calibration_metadata.get("yield_cal", 0),
                    "n_returned_at_selected": cal_threshold.calibration_metadata.get("n_returned_cal", 0),
                    "n_violations_at_selected": cal_threshold.calibration_metadata.get("n_violations_cal", 0),
                    "label": "frozen blank-as-negative calibration (threshold simulation on synthetic data)",
                }
            },
            unique_violating_patients=n_violations,
            per_finding_violation_counts={finding: n_violations},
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
        mode: MedicalRetrievalMode,
        evidence_source: MedicalEvidenceSource = MedicalEvidenceSource.BIOMEDCLIP_TRAINED_HEAD,
        top_k: int = 50,
        label_policy: str = MedicalLabelPolicy.BLANK_AS_NEGATIVE,
        use_exploratory_threshold: bool = False,
        exploratory_threshold: Optional[float] = None,
    ) -> Tuple[MedicalParsedQuery, List[MedicalRetrievalResult], Optional[MedicalRetrievalSummary]]:
        """Main entry point for medical retrieval."""
        query = self.parse_query(query_str)

        if not query.is_supported:
            return query, [], None

        mode = MedicalRetrievalMode(getattr(mode, "value", mode))
        evidence_source = MedicalEvidenceSource(getattr(evidence_source, "value", evidence_source))

        # Update evidence source if changed
        if evidence_source != self.evidence_source:
            self.evidence_source = evidence_source
            # Regenerate scores if source changed (in real implementation)
            # For synthetic, scores are the same

        if mode == MedicalRetrievalMode.CONVENTIONAL:
            results, summary = self.conventional_retrieval(query, top_k, label_policy)
        elif mode == MedicalRetrievalMode.SEMANTIC_EXCLUSION:
            results, summary = self.semantic_exclusion_retrieval(
                query, top_k, use_exploratory_threshold, exploratory_threshold, label_policy
            )
        elif mode == MedicalRetrievalMode.CALIBRATED:
            results, summary = self.calibrated_retrieval(query, label_policy)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        return query, results, summary


def create_medical_engine(
    evidence_adapter: Optional[MedicalEvidenceAdapter] = None,
    evidence_source: MedicalEvidenceSource = MedicalEvidenceSource.BIOMEDCLIP_TRAINED_HEAD,
    seed: int = SYNTHETIC_DEV_SEED,
    synthetic_cohort_size: int = 1000,
) -> MedicalRetrievalEngine:
    """Factory function to create medical retrieval engine."""
    return MedicalRetrievalEngine(
        evidence_adapter=evidence_adapter,
        evidence_source=evidence_source,
        seed=seed,
        synthetic_cohort_size=synthetic_cohort_size,
    )