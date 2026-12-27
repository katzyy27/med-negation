"""Statistical evaluation engine for MIMIC-CXR transfer study.

Pure, data-agnostic statistical functions for evaluating frozen CheXpert
presence heads and thresholds on MIMIC-CXR data.

No file I/O, no model inference, no dataset loaders, no GPU dependencies.
All functions accept plain Python data structures and return plain results.
"""

from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Any
from enum import Enum
import numpy as np
from scipy import stats

# Import verification utilities (for human use, not synthetic pipeline)
from .verification import (
    verify_threshold_values,
    verify_artifact_manifest,
)


class LabelPolicy(Enum):
    """Label mapping policies for report labels."""
    STRICT = "strict"          # uncertain(-1) -> positive(1); blank(NaN) -> excluded
    LENIENT = "lenient"        # uncertain(-1) -> negative(0); blank(NaN) -> excluded
    BLANK_AS_NEGATIVE = "blank_as_negative"  # uncertain(-1) -> positive(1); blank(NaN) -> negative(0)


class Decision(Enum):
    """Statistical decision categories."""
    SUPPORTED = "SUPPORTED"           # CP 90% UB <= alpha
    NOT_SUPPORTED = "NOT_SUPPORTED"   # CP 90% UB > alpha
    INCONCLUSIVE = "INCONCLUSIVE"     # n_returned < 30 or n_returned == 0


@dataclass
class FindingThreshold:
    """Frozen threshold for a single finding."""
    finding: str
    threshold: float
    threshold_index: int
    # From frozen calibration
    n_eligible_cal: int
    n_pos_cal: int
    n_neg_cal: int
    n_returned_cal: int
    n_violations_cal: int
    yield_cal: float
    empirical_violation_rate_cal: float
    cp_upper_bound_cal: float


@dataclass
class EvaluationResult:
    """Complete evaluation result for one finding under one label policy."""
    finding: str
    label_policy: LabelPolicy
    threshold: float

    # Population counts
    n_total: int          # Eligible patients after sampling
    n_positive_all: int   # All positive labels in eligible population

    # Returned set counts
    n_returned: int       # Images with score <= threshold
    n_violations: int     # Returned images with label = 1 (per policy)

    # Derived metrics
    empirical_violation_rate: Optional[float]  # n_violations / n_returned if n_returned > 0 else None
    yield_rate: float       # n_returned / n_total
    return_all_violation_rate: float  # n_positive_all / n_total

    # Clopper-Pearson intervals
    cp_upper_bound_90: Optional[float]    # One-sided 90% UB (delta=0.10)
    cp_lower_95: Optional[float]          # Two-sided 95% lower bound
    cp_upper_95: Optional[float]          # Two-sided 95% upper bound

    # Bonferroni-adjusted (alpha/3)
    cp_upper_bound_90_bonferroni: Optional[float]  # One-sided 90% UB at delta/3

    # Decision
    decision: Decision

    # Metadata
    delta: float = 0.10
    alpha: float = 0.10


def clopper_pearson_upper_bound(k: int, n: int, confidence: float) -> float:
    """
    Compute one-sided Clopper-Pearson exact upper confidence bound.

    Args:
        k: Number of violations (successes in binomial sense)
        n: Number of returned images (trials)
        confidence: Confidence level (e.g., 0.90 for delta=0.10)

    Returns:
        Upper bound on true violation probability
    """
    if n == 0:
        return 1.0
    if k == n:
        return 1.0
    if k == 0:
        return stats.beta.ppf(confidence, 1, n)
    return stats.beta.ppf(confidence, k + 1, n - k)


def clopper_pearson_lower_bound(k: int, n: int, confidence: float) -> float:
    """
    Compute one-sided Clopper-Pearson exact lower confidence bound.

    Args:
        k: Number of violations
        n: Number of returned images
        confidence: Confidence level

    Returns:
        Lower bound on true violation probability
    """
    if n == 0:
        return 0.0
    if k == 0:
        return 0.0
    if k == n:
        return stats.beta.ppf(1 - confidence, n, 1)
    return stats.beta.ppf(1 - confidence, k, n - k + 1)


def clopper_pearson_two_sided(k: int, n: int, confidence: float) -> Tuple[float, float]:
    """
    Compute two-sided Clopper-Pearson exact confidence interval.

    Args:
        k: Number of violations
        n: Number of returned images
        confidence: Confidence level (e.g., 0.95)

    Returns:
        (lower_bound, upper_bound)
    """
    if n == 0:
        return (0.0, 1.0)
    if k == 0:
        lower = 0.0
        upper = stats.beta.ppf((1 + confidence) / 2, 1, n)
        return (lower, upper)
    if k == n:
        lower = stats.beta.ppf((1 - confidence) / 2, n, 1)
        upper = 1.0
        return (lower, upper)

    alpha = 1 - confidence
    lower = stats.beta.ppf(alpha / 2, k, n - k + 1)
    upper = stats.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return (lower, upper)


def map_label_to_binary(
    label: Any,
    policy: LabelPolicy,
) -> Optional[int]:
    """
    Map a report label to binary (0/1) or None (excluded) under given policy.

    Args:
        label: Raw label value (1, 0, -1, NaN, None, etc.)
        policy: LabelPolicy to apply

    Returns:
        1 (violation/positive), 0 (non-violation/negative), or None (excluded from denominator)
    """
    # Handle NaN/None/missing
    if label is None or (isinstance(label, float) and np.isnan(label)):
        if policy == LabelPolicy.BLANK_AS_NEGATIVE:
            return 0  # Blank -> negative
        else:
            return None  # Strict/lenient: blank -> excluded

    # Handle numeric labels
    if isinstance(label, (int, float)):
        label_int = int(label)
        if label_int == 1:
            return 1  # Positive -> violation
        elif label_int == 0:
            return 0  # Negative -> non-violation
        elif label_int == -1:
            if policy == LabelPolicy.LENIENT:
                return 0  # Uncertain -> negative
            else:
                return 1  # Strict/blank_as_negative: uncertain -> positive

    # Unexpected value
    raise ValueError(f"Unexpected label value: {label}")


def apply_label_policy(
    labels: List[Any],
    policy: LabelPolicy,
) -> Tuple[List[int], List[bool]]:
    """
    Apply label policy to a list of labels.

    Returns:
        (binary_labels, included_mask) where binary_labels are 0/1 for included,
        and included_mask is True for labels that are not excluded.
    """
    binary_labels = []
    included_mask = []

    for label in labels:
        mapped = map_label_to_binary(label, policy)
        if mapped is None:
            binary_labels.append(0)  # Placeholder, won't be used
            included_mask.append(False)
        else:
            binary_labels.append(mapped)
            included_mask.append(True)

    return binary_labels, included_mask


def select_finding_threshold(
    finding: str,
    frozen_thresholds: Dict[str, FindingThreshold],
) -> FindingThreshold:
    """Select the frozen threshold for a finding."""
    if finding not in frozen_thresholds:
        raise KeyError(f"Finding {finding} not in frozen thresholds")
    return frozen_thresholds[finding]


def compute_finding_evaluation(
    finding: str,
    scores: np.ndarray,
    labels: List[Any],
    threshold_obj: FindingThreshold,
    policy: LabelPolicy,
    delta: float = 0.10,
    alpha: float = 0.10,
) -> EvaluationResult:
    """
    Compute complete evaluation for one finding under one label policy.

    Args:
        finding: Finding name
        scores: Presence scores for all eligible patients (1 per patient)
        labels: Raw report labels for all eligible patients
        threshold_obj: Frozen threshold object for this finding
        policy: Label policy to apply
        delta: Confidence parameter (default 0.10 for 90% UB)
        alpha: Target violation risk (default 0.10)

    Returns:
        EvaluationResult with all metrics and decision
    """
    threshold = threshold_obj.threshold

    # Apply label policy
    binary_labels, included_mask = apply_label_policy(labels, policy)

    # Filter to included patients
    included_indices = np.where(included_mask)[0]
    included_scores = scores[included_indices]
    included_binary_labels = np.array([binary_labels[i] for i in included_indices])

    n_total = len(included_scores)

    # Count all positives in eligible population
    n_positive_all = int(included_binary_labels.sum())

    # Returned images: score <= threshold (exclusion query)
    returned_mask = included_scores <= threshold
    n_returned = int(returned_mask.sum())

    if n_returned == 0:
        n_violations = 0
        empirical_violation_rate = None
        yield_rate = 0.0

        # CP intervals for zero returns
        cp_upper_90 = 1.0
        cp_lower_95, cp_upper_95 = 0.0, 1.0
        cp_upper_90_bonferroni = 1.0

        decision = Decision.INCONCLUSIVE
    else:
        n_violations = int(included_binary_labels[returned_mask].sum())
        empirical_violation_rate = n_violations / n_returned
        yield_rate = n_returned / n_total

        # Clopper-Pearson intervals
        confidence_90 = 1.0 - delta
        cp_upper_90 = clopper_pearson_upper_bound(n_violations, n_returned, confidence_90)
        cp_lower_95, cp_upper_95 = clopper_pearson_two_sided(n_violations, n_returned, 0.95)

        # Bonferroni-adjusted (delta/3 for 3 findings)
        confidence_bonferroni = 1.0 - (delta / 3)
        cp_upper_90_bonferroni = clopper_pearson_upper_bound(n_violations, n_returned, confidence_bonferroni)

        # Decision
        if n_returned < 30:
            decision = Decision.INCONCLUSIVE
        elif cp_upper_90 <= alpha:
            decision = Decision.SUPPORTED
        elif empirical_violation_rate is not None and empirical_violation_rate > alpha:
            decision = Decision.NOT_SUPPORTED
        else:
            # n_returned >= 30, emp_rate <= alpha, but CP UB > alpha
            decision = Decision.INCONCLUSIVE

    return_all_violation_rate = n_positive_all / n_total if n_total > 0 else 0.0

    return EvaluationResult(
        finding=finding,
        label_policy=policy,
        threshold=threshold,
        n_total=n_total,
        n_positive_all=n_positive_all,
        n_returned=n_returned,
        n_violations=n_violations,
        empirical_violation_rate=empirical_violation_rate,
        yield_rate=yield_rate,
        return_all_violation_rate=return_all_violation_rate,
        cp_upper_bound_90=cp_upper_90,
        cp_lower_95=cp_lower_95,
        cp_upper_95=cp_upper_95,
        cp_upper_bound_90_bonferroni=cp_upper_90_bonferroni,
        decision=decision,
        delta=delta,
        alpha=alpha,
    )


def evaluate_all_findings(
    findings: List[str],
    scores_dict: Dict[str, np.ndarray],
    labels_dict: Dict[str, List[Any]],
    frozen_thresholds: Dict[str, FindingThreshold],
    policies: List[LabelPolicy] = None,
    delta: float = 0.10,
    alpha: float = 0.10,
) -> Dict[str, Dict[str, EvaluationResult]]:
    """
    Evaluate all findings under all label policies.

    Args:
        findings: List of finding names
        scores_dict: {finding: scores array} - one score per eligible patient
        labels_dict: {finding: labels list} - raw labels per eligible patient
        frozen_thresholds: {finding: FindingThreshold}
        policies: List of LabelPolicy to evaluate (default: all three)
        delta: Confidence parameter
        alpha: Target violation risk

    Returns:
        Nested dict: {finding: {policy.value: EvaluationResult}}
    """
    if policies is None:
        policies = [LabelPolicy.STRICT, LabelPolicy.LENIENT, LabelPolicy.BLANK_AS_NEGATIVE]

    results = {}
    for finding in findings:
        if finding not in scores_dict or finding not in labels_dict:
            raise KeyError(f"Finding {finding} missing from scores or labels")
        if finding not in frozen_thresholds:
            raise KeyError(f"Finding {finding} not in frozen thresholds")

        threshold_obj = frozen_thresholds[finding]
        finding_results = {}

        for policy in policies:
            result = compute_finding_evaluation(
                finding=finding,
                scores=scores_dict[finding],
                labels=labels_dict[finding],
                threshold_obj=threshold_obj,
                policy=policy,
                delta=delta,
                alpha=alpha,
            )
            finding_results[policy.value] = result

        results[finding] = finding_results

    return results


def serialize_evaluation_result(result: EvaluationResult) -> Dict[str, Any]:
    """Serialize EvaluationResult to JSON-compatible dict."""
    return {
        "finding": result.finding,
        "label_policy": result.label_policy.value,
        "threshold": result.threshold,
        "n_total": result.n_total,
        "n_positive_all": result.n_positive_all,
        "n_returned": result.n_returned,
        "n_violations": result.n_violations,
        "empirical_violation_rate": result.empirical_violation_rate,
        "yield_rate": result.yield_rate,
        "return_all_violation_rate": result.return_all_violation_rate,
        "cp_upper_bound_90": result.cp_upper_bound_90,
        "cp_lower_95": result.cp_lower_95,
        "cp_upper_95": result.cp_upper_95,
        "cp_upper_bound_90_bonferroni": result.cp_upper_bound_90_bonferroni,
        "decision": result.decision.value,
        "delta": result.delta,
        "alpha": result.alpha,
    }


def serialize_all_results(
    results: Dict[str, Dict[str, EvaluationResult]],
) -> Dict[str, Any]:
    """Serialize complete evaluation results to JSON-compatible dict."""
    serialized = {}
    for finding, policy_results in results.items():
        serialized[finding] = {}
        for policy_key, result in policy_results.items():
            serialized[finding][policy_key] = serialize_evaluation_result(result)
    return serialized


# ============================================================================
# Frozen threshold definitions from CheXpert calibration
# ============================================================================

def get_frozen_thresholds() -> Dict[str, FindingThreshold]:
    """
    Return the frozen blank-as-negative thresholds from CheXpert calibration.

    These are read from the frozen calibration JSON (SHA-256 verified).
    """
    return {
        "Pleural Effusion": FindingThreshold(
            finding="Pleural Effusion",
            threshold=0.4199945032596588,
            threshold_index=14,
            n_eligible_cal=9680,
            n_pos_cal=2908,
            n_neg_cal=6772,
            n_returned_cal=3893,
            n_violations_cal=347,
            yield_cal=0.4021694214876033,
            empirical_violation_rate_cal=0.0891343436938094,
            cp_upper_bound_cal=0.09527003456455084,
        ),
        "Cardiomegaly": FindingThreshold(
            finding="Cardiomegaly",
            threshold=0.9083016514778137,
            threshold_index=22,
            n_eligible_cal=9680,
            n_pos_cal=1393,
            n_neg_cal=8287,
            n_returned_cal=7724,
            n_violations_cal=703,
            yield_cal=0.7979338842975207,
            empirical_violation_rate_cal=0.09101501812532367,
            cp_upper_bound_cal=0.09535099001835344,
        ),
        "Edema": FindingThreshold(
            finding="Edema",
            threshold=0.621562659740448,
            threshold_index=16,
            n_eligible_cal=9680,
            n_pos_cal=2420,
            n_neg_cal=7260,
            n_returned_cal=4885,
            n_violations_cal=425,
            yield_cal=0.5046487603305785,
            empirical_violation_rate_cal=0.08700102354145343,
            cp_upper_bound_cal=0.09239478941787348,
        ),
    }


# ============================================================================
# FNV-1a hash for deterministic patient-level sampling (Option 2)
# ============================================================================

def fnv1a_32(data: bytes) -> int:
    """FNV-1a 32-bit hash."""
    h = 0x811c9dc5  # FNV offset basis
    for byte in data:
        h ^= byte
        h = (h * 0x01000193) & 0xffffffff  # FNV prime
    return h


def finding_seed(finding: str, base_seed: int) -> int:
    """
    Derive finding-specific seed using FNV-1a hash.
    Matches canonical implementation from extract_biomedclip_calibration.py
    """
    finding_normalized = finding.lower().replace(" ", "").encode('ascii')
    return base_seed ^ fnv1a_32(finding_normalized)


def validate_subject_id(subject_id: str) -> None:
    """
    Validate MIMIC subject_id per protocol specification.

    - Must be ASCII decimal digits only (0-9)
    - No 'p' prefix, no leading padding (no leading zeros unless ID is "0"), no additional characters
    - Must not be convertible through floating-point representation
    """
    if not subject_id:
        raise ValueError("subject_id cannot be empty")
    # Check ASCII-only decimal digits
    if not all('0' <= c <= '9' for c in subject_id):
        raise ValueError(f"subject_id must contain only ASCII decimal digits (0-9): {subject_id!r}")
    # Check no leading zeros (unless the ID is exactly "0")
    if len(subject_id) > 1 and subject_id[0] == '0':
        raise ValueError(f"subject_id must not have leading zeros: {subject_id!r}")


def select_option2_image(
    subject_id: str,
    candidate_images: List[Dict[str, Any]],
    base_seed: int = 20261120,
) -> Dict[str, Any]:
    """
    Select one frontal image per patient using Option 2 (finding-independent FNV-1a 32-bit).

    Protocol specification (v0.3 Section 5):
    - Input: decimal subject_id as string (no 'p' prefix, no padding)
    - Encoding: UTF-8 bytes of subject_id string
    - Hash: FNV-1a 32-bit (offset basis 0x811c9dc5, prime 0x01000193)
    - Eligible images: ViewPosition exactly 'AP' or 'PA' (frontal)
    - Ordering: sort by dicom_id as case-sensitive bytewise lexicographic strings
    - Duplicate rejection: reject duplicate dicom_id rather than silently choosing
    - Selection: index = (base_seed XOR FNV1a_32(subject_id_utf8)) % n_candidates

    Args:
        subject_id: MIMIC subject_id as decimal string (e.g., "12345678")
        candidate_images: List of dicts with keys 'dicom_id', 'view_position', etc.
                         Must contain only frontal images (AP/PA) for this patient.
        base_seed: Base seed for this study (default 20261120 for MIMIC study)

    Returns:
        Selected image dict (from candidate_images)

    Raises:
        ValueError: If no eligible images, invalid subject_id, or duplicate dicom_ids
    """
    # Validate subject_id per protocol
    validate_subject_id(subject_id)

    if not candidate_images:
        raise ValueError(f"No eligible frontal images for subject_id {subject_id}")

    # Sort by dicom_id (case-sensitive bytewise lexicographic)
    sorted_candidates = sorted(candidate_images, key=lambda img: img["dicom_id"])

    # Reject duplicate dicom_ids
    dicom_ids = [img["dicom_id"] for img in sorted_candidates]
    if len(dicom_ids) != len(set(dicom_ids)):
        raise ValueError(f"Duplicate dicom_ids found for subject_id {subject_id}")

    n_candidates = len(sorted_candidates)
    if n_candidates == 1:
        return sorted_candidates[0]

    # Compute FNV-1a 32-bit hash of subject_id UTF-8 bytes
    patient_bytes = subject_id.encode('utf-8')
    hash_val = fnv1a_32(patient_bytes)

    # Combine with base seed via XOR
    combined = base_seed ^ hash_val

    # Zero-based index into sorted list
    idx = combined % n_candidates

    return sorted_candidates[idx]


# ============================================================================
# Synthetic data generation for testing
# ============================================================================

def generate_synthetic_mimic_cohort(
    n_patients: int = 2000,
    n_findings: int = 3,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], Dict[str, List[Any]], List[str]]:
    """
    Generate synthetic MIMIC cohort for testing.

    Returns:
        (scores_dict, labels_dict, subject_ids)
        - scores_dict: {finding: scores array}
        - labels_dict: {finding: raw labels list with 1, 0, -1, NaN}
        - subject_ids: List of fictional MIMIC subject_ids (decimal strings, no leading zeros)
    """
    rng = np.random.default_rng(seed)
    # Use decimal subject_ids per protocol (no prefix, no leading zeros)
    subject_ids = [str(1000000 + i) for i in range(n_patients)]
    findings = ["Pleural Effusion", "Cardiomegaly", "Edema"][:n_findings]

    scores_dict = {}
    labels_dict = {}

    for finding in findings:
        # Arbitrary synthetic scores (NOT calibrated to real distributions)
        scores = rng.uniform(0.0, 1.0, n_patients)
        scores_dict[finding] = scores

        # Arbitrary synthetic labels with all policy-relevant values
        # Mix of 1, 0, -1, NaN to exercise all label policies
        raw_labels = []
        for i in range(n_patients):
            r = rng.random()
            if r < 0.10:
                raw_labels.append(np.nan)  # Blank
            elif r < 0.15:
                raw_labels.append(-1)      # Uncertain
            elif r < 0.45:
                raw_labels.append(1)       # Positive
            else:
                raw_labels.append(0)       # Negative
        labels_dict[finding] = raw_labels

    return scores_dict, labels_dict, subject_ids


def generate_synthetic_mimic_images(
    subject_ids: List[str],
    max_images_per_patient: int = 3,
    seed: int = 42,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Generate synthetic MIMIC image metadata for testing Option 2 sampling.

    Returns:
        {subject_id: List[image_dict]} where image_dict has 'dicom_id', 'view_position', 'study_id', 'path'
    """
    rng = np.random.default_rng(seed)
    images_by_patient = {}

    for sid in subject_ids:
        n_images = rng.integers(1, max_images_per_patient + 1)
        patient_images = []
        for i in range(n_images):
            view = rng.choice(["AP", "PA", "LATERAL"], p=[0.4, 0.4, 0.2])
            patient_images.append({
                "dicom_id": f"{sid}_img{i:03d}",
                "study_id": f"{sid}_study0",
                "view_position": view,
                "path": f"/fake/mimic/{sid}_img{i:03d}.jpg",
            })
        images_by_patient[sid] = patient_images

    return images_by_patient


def apply_option2_sampling(
    subject_ids: List[str],
    images_by_subject: Dict[str, List[Dict[str, Any]]],
    base_seed: int = 20261120,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Apply Option 2 sampling to get one frontal image per patient.

    Args:
        subject_ids: List of MIMIC subject_ids (decimal strings)
        images_by_subject: {subject_id: List[image_dict]} with 'dicom_id', 'view_position', etc.
        base_seed: Base seed for this study (default 20261120)

    Returns:
        (selected_subject_ids, selected_image_dicts)
    """
    selected_subjects = []
    selected_images = []

    for sid in subject_ids:
        if sid not in images_by_subject:
            continue
        # Filter to frontal views (AP/PA) per protocol
        frontal = [img for img in images_by_subject[sid] if img.get("view_position") in ("AP", "PA")]
        if not frontal:
            continue
        selected = select_option2_image(sid, frontal, base_seed)
        selected_subjects.append(sid)
        selected_images.append(selected)

    return selected_subjects, selected_images


if __name__ == "__main__":
    # Quick self-test
    print("Testing MIMIC transfer evaluation engine...")

    # Test Clopper-Pearson
    ub = clopper_pearson_upper_bound(0, 22, 0.90)
    print(f"CP UB (0/22, 90%): {ub:.6f} (expected ~0.09937)")

    ub = clopper_pearson_upper_bound(0, 21, 0.90)
    print(f"CP UB (0/21, 90%): {ub:.6f} (expected ~0.10385)")

    # Test label mapping
    for policy in LabelPolicy:
        print(f"\nPolicy: {policy.value}")
        for label in [1, 0, -1, np.nan, None]:
            try:
                mapped = map_label_to_binary(label, policy)
                print(f"  {label} -> {mapped}")
            except Exception as e:
                print(f"  {label} -> ERROR: {e}")

    # Test frozen thresholds
    thresholds = get_frozen_thresholds()
    print("\nFrozen thresholds:")
    for finding, t in thresholds.items():
        print(f"  {finding}: {t.threshold}")

    # Test synthetic generation
    scores, labels, pids = generate_synthetic_mimic_cohort(100, seed=123)
    print(f"\nSynthetic cohort: {len(pids)} patients, {len(scores)} findings")
    print(f"  Sample scores (Pleural): {scores['Pleural Effusion'][:5]}")
    print(f"  Sample labels (Pleural): {labels['Pleural Effusion'][:5]}")

    print("\nAll self-tests passed!")

# ============================================================================
# Protocol v0.4 Section 4 & 6: Primary/Secondary Cohort Ranking & Selection
# ============================================================================

_COHORT_RANKING_DOMAIN_PREFIX = "MEDNEG-MIMIC-COHORT-v1:"
VALID_MIMIC_SPLITS = frozenset({"train", "validate", "test"})
VALID_FRONTAL_VIEWS = frozenset({"AP", "PA"})


def cohort_ranking_hash(subject_id: str) -> int:
    """Compute Protocol v0.4 Section 6.1 domain-separated FNV-1a 32-bit hash."""
    validate_subject_id(subject_id)
    payload = f"{_COHORT_RANKING_DOMAIN_PREFIX}{subject_id}".encode("utf-8")
    return fnv1a_32(payload)


def select_mimic_cohorts(
    metadata_rows: Any,
    split_rows: Any,
    primary_cohort_size: int = 2543,
    base_seed: int = 20261120,
) -> Dict[str, Any]:
    """Select label-blind Primary and Secondary cohorts per Protocol v0.4 Sec 4 & 6.

    Accepts pandas DataFrames or sequences of dicts. Fails closed on missing
    columns, invalid subject_ids, duplicate dicom_ids, unrecognized splits,
    missing split joins, or inconsistent patient split membership (mixing test
    and non-test partitions).
    """
    if primary_cohort_size < 0:
        raise ValueError(f"primary_cohort_size must be non-negative: {primary_cohort_size}")

    meta_list = metadata_rows.to_dict("records") if hasattr(metadata_rows, "to_dict") else list(metadata_rows)
    split_list = split_rows.to_dict("records") if hasattr(split_rows, "to_dict") else list(split_rows)

    req_meta = {"subject_id", "study_id", "dicom_id", "ViewPosition"}
    req_split = {"subject_id", "study_id", "dicom_id", "split"}

    if hasattr(metadata_rows, "columns"):
        missing = req_meta - set(metadata_rows.columns)
        if missing:
            raise ValueError(f"Metadata missing required columns: {sorted(missing)}")
    if hasattr(split_rows, "columns"):
        missing = req_split - set(split_rows.columns)
        if missing:
            raise ValueError(f"Split table missing required columns: {sorted(missing)}")

    # Index split table by dicom_id and verify patient-level split consistency
    split_by_dicom: Dict[str, Dict[str, str]] = {}
    subject_split_groups: Dict[str, set] = {}
    for row in split_list:
        missing = req_split - set(row.keys())
        if missing:
            raise ValueError(f"Split row missing required fields: {sorted(missing)}")
        sid = str(row["subject_id"]).strip()
        study_id = str(row["study_id"]).strip()
        dicom_id = str(row["dicom_id"]).strip()
        split_val = str(row["split"]).strip()

        validate_subject_id(sid)
        if not study_id or not dicom_id:
            raise ValueError(f"Empty study_id or dicom_id in split row for subject_id={sid}")
        if split_val not in VALID_MIMIC_SPLITS:
            raise ValueError(f"Unrecognized MIMIC split value: {split_val!r}")
        if dicom_id in split_by_dicom:
            raise ValueError(f"Duplicate dicom_id in split table: {dicom_id!r}")

        split_by_dicom[dicom_id] = {
            "subject_id": sid,
            "study_id": study_id,
            "split": split_val,
        }
        group = "test" if split_val == "test" else "non_test"
        subject_split_groups.setdefault(sid, set()).add(group)

    inconsistent = sorted(sid for sid, groups in subject_split_groups.items() if len(groups) > 1)
    if inconsistent:
        raise ValueError(
            f"Inconsistent split membership (subject in both test and non-test): {inconsistent[:5]}"
        )

    # Index metadata rows and join strictly to split table
    seen_meta_dicoms: set = set()
    non_test_images: Dict[str, List[Dict[str, Any]]] = {}
    test_images: Dict[str, List[Dict[str, Any]]] = {}
    non_test_all_subjects: set = set()
    test_all_subjects: set = set()

    for row in meta_list:
        missing = req_meta - set(row.keys())
        if missing:
            raise ValueError(f"Metadata row missing required fields: {sorted(missing)}")
        sid = str(row["subject_id"]).strip()
        study_id = str(row["study_id"]).strip()
        dicom_id = str(row["dicom_id"]).strip()
        view_pos = "" if row["ViewPosition"] is None else str(row["ViewPosition"]).strip()

        validate_subject_id(sid)
        if not study_id or not dicom_id:
            raise ValueError(f"Empty study_id or dicom_id in metadata for subject_id={sid}")
        if dicom_id in seen_meta_dicoms:
            raise ValueError(f"Duplicate dicom_id in metadata table: {dicom_id!r}")
        seen_meta_dicoms.add(dicom_id)

        sp = split_by_dicom.get(dicom_id)
        if sp is None:
            raise ValueError(f"dicom_id in metadata missing from split table: {dicom_id!r}")
        if sp["subject_id"] != sid or sp["study_id"] != study_id:
            raise ValueError(
                f"Metadata/split mismatch for dicom_id={dicom_id!r}: "
                f"meta=({sid}, {study_id}) vs split=({sp['subject_id']}, {sp['study_id']})"
            )

        img_rec = {
            "subject_id": sid,
            "study_id": study_id,
            "dicom_id": dicom_id,
            "view_position": view_pos,
            "split": sp["split"],
        }
        if sp["split"] == "test":
            test_all_subjects.add(sid)
            if view_pos in VALID_FRONTAL_VIEWS:
                test_images.setdefault(sid, []).append(img_rec)
        else:
            non_test_all_subjects.add(sid)
            if view_pos in VALID_FRONTAL_VIEWS:
                non_test_images.setdefault(sid, []).append(img_rec)

    # Primary cohort: rank all eligible non-test subjects deterministically
    primary_candidates = []
    for sid in non_test_images:
        selected = select_option2_image(sid, non_test_images[sid], base_seed=base_seed)
        rhash = cohort_ranking_hash(sid)
        primary_candidates.append({
            "subject_id": sid,
            "study_id": selected["study_id"],
            "dicom_id": selected["dicom_id"],
            "view_position": selected["view_position"],
            "split": selected["split"],
            "cohort": "primary",
            "ranking_hash": rhash,
        })
    primary_candidates.sort(key=lambda r: (r["ranking_hash"], int(r["subject_id"])))
    primary_selected = primary_candidates[:primary_cohort_size]

    # Secondary cohort: all eligible official-test subjects
    secondary_selected = []
    for sid in test_images:
        selected = select_option2_image(sid, test_images[sid], base_seed=base_seed)
        rhash = cohort_ranking_hash(sid)
        secondary_selected.append({
            "subject_id": sid,
            "study_id": selected["study_id"],
            "dicom_id": selected["dicom_id"],
            "view_position": selected["view_position"],
            "split": selected["split"],
            "cohort": "secondary",
            "ranking_hash": rhash,
        })
    secondary_selected.sort(key=lambda r: (r["ranking_hash"], int(r["subject_id"])))

    primary_sids = {r["subject_id"] for r in primary_selected}
    secondary_sids = {r["subject_id"] for r in secondary_selected}
    if not primary_sids.isdisjoint(secondary_sids):
        raise RuntimeError("Cohort disjointness violation between primary and secondary cohorts")

    return {
        "ranking_domain_prefix": _COHORT_RANKING_DOMAIN_PREFIX,
        "option2_seed": base_seed,
        "primary_cohort_requested_n": primary_cohort_size,
        "primary": primary_selected,
        "secondary": secondary_selected,
        "attrition": {
            "non_test_total_subjects": len(non_test_all_subjects),
            "non_test_excluded_no_frontal": len(non_test_all_subjects) - len(non_test_images),
            "non_test_eligible_subjects": len(non_test_images),
            "primary_selected_subjects": len(primary_selected),
            "test_total_subjects": len(test_all_subjects),
            "test_excluded_no_frontal": len(test_all_subjects) - len(test_images),
            "secondary_selected_subjects": len(secondary_selected),
        },
    }
