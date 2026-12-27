"""Medical domain constants for Phase 5 synthetic development.

These are engineering constants for synthetic development only.
No real medical data paths or patient identifiers are defined here.
Real-data access requires separate governance authorization.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np


# =============================================================================
# MEDICAL PATHOLOGY CONCEPTS (FROZEN FOR PHASE 5)
# =============================================================================

# Three pathology concepts supported in Phase 5 (from CheXpert Priority 4B)
MEDICAL_FINDINGS = [
    "Pleural Effusion",
    "Cardiomegaly",
    "Edema",  # Pulmonary edema
]

# Synonyms for query parsing (unambiguous only)
MEDICAL_SYNONYMS = {
    "Pleural Effusion": ["effusion", "pleural effusion"],
    "Cardiomegaly": ["enlarged cardiac silhouette", "cardiomegaly", "enlarged heart"],
    "Edema": ["pulmonary edema", "pulmonary oedema", "edema"],
}

# Canonical mapping (synonym -> canonical finding)
SYNONYM_TO_CANONICAL = {}
for canonical, synonyms in MEDICAL_SYNONYMS.items():
    for syn in synonyms:
        SYNONYM_TO_CANONICAL[syn.lower()] = canonical
    SYNONYM_TO_CANONICAL[canonical.lower()] = canonical


# =============================================================================
# BIOMEDCLIP EVIDENCE SPECIFICATIONS (FROZEN FROM CHEXPERT PHASE 3)
# =============================================================================

# BiomedCLIP model identity (must match exactly for validation)
BIOMEDCLIP_MODEL_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
BIOMEDCLIP_REVISION = "9f341de24bfb00180f1b847274256e9b65a3a32e"
BIOMEDCLIP_EMBED_DIM = 512
BIOMEDCLIP_TOKENIZER_REVISION = "d673b8835373c6fa116d6d8006b33d48734e305d"

# Frozen trained-head specifications (from Priority 4B artifact freeze)
# These are liblinear L2-regularized logistic regression (C=10.0) on StandardScaler-transformed embeddings
TRAINED_HEAD_SPECS = {
    "Pleural Effusion": {
        "head_sha256": "21e4ca6e514d968cfd25c87cdc63f93de96632c69ec698753bce089629d975e9",
        "scaler_sha256": "65d35ccf7e348ce01d7674be030c5ebfb6b93960c12d5dffadd12d1f495e7e75",
        "grid_sha256": "376ba4d930a9c597f15052dc844e9ed197adbae2466c300f53942a62f86d9fe4",
        "model_type": "liblinear_logistic",
        "C": 10.0,
        "scaler_type": "StandardScaler",
        "quantile_levels": 29,
        "development_auroc": 0.906,  # Observed, not independently validated
    },
    "Cardiomegaly": {
        "head_sha256": "5910472bdee14d4863cf3b03ddfab5d47fd247ef87a91564cc5fdda4a343352f",
        "scaler_sha256": "9edb94baae9536378e44679272dcc4cf6a5150ef0083d4c36cf540de5a1ff708",
        "grid_sha256": "e175775ebef0074e0b4a9d50336d5e04f1a50251278aa433eb2ccef224e58687",
        "model_type": "liblinear_logistic",
        "C": 10.0,
        "scaler_type": "StandardScaler",
        "quantile_levels": 29,
        "development_auroc": 0.881,  # Observed, not independently validated
    },
    "Edema": {
        "head_sha256": "bbf62e578680c1a59dd166e2df0128e783b10cf118b92c3dc81afd4a9fc500c2",
        "scaler_sha256": "a3738e190e0e090341e798b3ddb8ce4dc79f513912e1898b6e3f4fb05e76dc41",
        "grid_sha256": "808d49db50eb27b186d2f0bbe66be254bc638b88bbed1a80470aea0d1fa0bf6e",
        "model_type": "liblinear_logistic",
        "C": 10.0,
        "scaler_type": "StandardScaler",
        "quantile_levels": 29,
        "development_auroc": 0.852,  # Observed, not independently validated
    },
}

# Frozen blank-as-negative calibration thresholds (from Priority 5A sensitivity)
# These are probability thresholds: score <= threshold -> returned for "no {finding}" query
CALIBRATION_THRESHOLDS_BLANK_AS_NEGATIVE = {
    "Pleural Effusion": {
        "threshold": 0.4199945032596588,
        "threshold_index": 14,
        "n_eligible_cal": 9680,
        "n_pos_cal": 2908,
        "n_neg_cal": 6772,
        "n_returned_cal": 3893,
        "n_violations_cal": 347,
        "yield_cal": 0.4021694214876033,
        "empirical_violation_rate_cal": 0.0891343436938094,
        "cp_upper_bound_cal": 0.09527003456455084,
    },
    "Cardiomegaly": {
        "threshold": 0.9083016514778137,
        "threshold_index": 22,
        "n_eligible_cal": 9680,
        "n_pos_cal": 1393,
        "n_neg_cal": 8287,
        "n_returned_cal": 7724,
        "n_violations_cal": 703,
        "yield_cal": 0.7979338842975207,
        "empirical_violation_rate_cal": 0.09101501812532367,
        "cp_upper_bound_cal": 0.09535099001835344,
    },
    "Edema": {
        "threshold": 0.621562659740448,
        "threshold_index": 16,
        "n_eligible_cal": 9680,
        "n_pos_cal": 2420,
        "n_neg_cal": 7260,
        "n_returned_cal": 4885,
        "n_violations_cal": 425,
        "yield_cal": 0.5046487603305785,
        "empirical_violation_rate_cal": 0.08700102354145343,
        "cp_upper_bound_cal": 0.09239478941787348,
    },
}

# Frozen artifact manifest SHA-256 (Priority 4B freeze)
FROZEN_ARTIFACT_MANIFEST_SHA256 = "97b980bad69053ff8307e6e1f46dd0522225b825e0036e4140b0884f00d17836"

# Frozen blank-as-negative calibration SHA-256
FROZEN_CALIBRATION_SHA256 = "c97418b56e9619a04dc6aad1de07d76984051184bbd70fc602509cd5d56285f6"


# =============================================================================
# MEDICAL METADATA STRUCTURES (SYNTHETIC DEVELOPMENT)
# =============================================================================

@dataclass(frozen=True)
class MedicalImageIdentifier:
    """Synthetic medical image identifier for development."""
    patient_id: str      # Synthetic patient identifier (e.g., "SYNTH_0001")
    study_id: str        # Synthetic study identifier (e.g., "SYNTH_0001_STUDY_01")
    image_id: str        # Synthetic image identifier (e.g., "SYNTH_0001_STUDY_01_IMG_01")
    view_position: str   # "AP" or "PA" (frontal only in Phase 5)

    def __post_init__(self):
        valid_views = {"AP", "PA"}
        if self.view_position not in valid_views:
            raise ValueError(f"view_position must be AP or PA, got {self.view_position}")


@dataclass(frozen=True)
class MedicalEmbeddingSpec:
    """Specification for medical embeddings (must match frozen BiomedCLIP)."""
    model_id: str = BIOMEDCLIP_MODEL_ID
    revision: str = BIOMEDCLIP_REVISION
    embed_dim: int = BIOMEDCLIP_EMBED_DIM
    dtype: str = "float32"
    normalized: bool = True  # L2-normalized

    def validate(self, embedding: np.ndarray) -> bool:
        """Validate embedding matches specification."""
        if embedding.shape[-1] != self.embed_dim:
            return False
        if embedding.dtype != np.float32:
            return False
        if self.normalized:
            norms = np.linalg.norm(embedding, axis=-1)
            if not np.allclose(norms, 1.0, atol=1e-5):
                return False
        return True


@dataclass(frozen=True)
class MedicalReferenceLabel:
    """Reference label with explicit state (never implicitly negative)."""
    finding: str
    # Explicit states: 1=positive, 0=negative, -1=uncertain, None=missing/blank
    value: Optional[int]

    def __post_init__(self):
        if self.value is not None and self.value not in {1, 0, -1}:
            raise ValueError(f"Label value must be 1, 0, -1, or None, got {self.value}")
        if self.finding not in MEDICAL_FINDINGS:
            raise ValueError(f"Finding {self.finding} not in supported findings")


# =============================================================================
# LABEL POLICIES (EXPLICIT, NEVER IMPLICIT)
# =============================================================================

class MedicalLabelPolicy:
    """Label mapping policies - explicit about what each policy does."""

    STRICT = "strict"
    LENIENT = "lenient"
    BLANK_AS_NEGATIVE = "blank_as_negative"

    ALL = [STRICT, LENIENT, BLANK_AS_NEGATIVE]

    # Policy descriptions for UI
    DESCRIPTIONS = {
        STRICT: "Uncertain (-1) → Positive (1); Blank/Missing → Excluded from denominator",
        LENIENT: "Uncertain (-1) → Negative (0); Blank/Missing → Excluded from denominator",
        BLANK_AS_NEGATIVE: "Uncertain (-1) → Positive (1); Blank/Missing → Negative (0)",
    }

    @classmethod
    def map_label(cls, label: MedicalReferenceLabel, policy: str) -> Optional[int]:
        """Map a reference label to binary (0/1) or None (excluded) under policy."""
        if label.value is None:
            # Blank/missing
            if policy == cls.BLANK_AS_NEGATIVE:
                return 0
            else:
                return None  # Excluded from denominator
        elif label.value == -1:
            # Uncertain
            if policy == cls.LENIENT:
                return 0
            else:
                return 1  # STRICT and BLANK_AS_NEGATIVE: uncertain -> positive
        elif label.value in {0, 1}:
            return label.value
        else:
            raise ValueError(f"Invalid label value: {label.value}")

    @classmethod
    def get_target_population_description(cls, policy: str) -> str:
        """Describe the target population for a policy."""
        if policy == cls.BLANK_AS_NEGATIVE:
            return "Full eligible population (all frontal images)"
        else:
            return "Non-blank, report-mentioned population (explicitly addressed findings)"


# =============================================================================
# CALIBRATION AND RETRIEVAL PARAMETERS
# =============================================================================

# Risk parameters (frozen from CheXpert)
MEDICAL_ALPHA = 0.10
MEDICAL_DELTA = 0.10  # 90% confidence
MEDICAL_MIN_YIELD = 0.05

# Minimum returned count for SUPPORTED decision
MIN_RETURNED_FOR_SUPPORTED = 30

# Synthetic development seed
SYNTHETIC_DEV_SEED = 20261204


# =============================================================================
# GOVERNANCE FLAGS
# =============================================================================

# Real-data access disabled by default - must be explicitly enabled
REAL_DATA_ACCESS_ENABLED = False

# Synthetic mode label
SYNTHETIC_MODE_LABEL = "SYNTHETIC DEVELOPMENT DATA — NOT FOR CLINICAL USE"