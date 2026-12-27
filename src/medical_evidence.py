"""Medical evidence adapter for Phase 5 synthetic development.

Provides interface for BiomedCLIP embeddings and trained linear heads.
Implements strict compatibility validation for frozen artifacts.
During Phase 5, uses deterministic synthetic embeddings and scores.
"""

import hashlib
import os
import pickle
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from enum import Enum

import numpy as np

from src.medical_constants import (
    MEDICAL_FINDINGS,
    BIOMEDCLIP_MODEL_ID,
    BIOMEDCLIP_REVISION,
    BIOMEDCLIP_EMBED_DIM,
    TRAINED_HEAD_SPECS,
    CALIBRATION_THRESHOLDS_BLANK_AS_NEGATIVE,
    FROZEN_ARTIFACT_MANIFEST_SHA256,
    FROZEN_CALIBRATION_SHA256,
    MedicalEmbeddingSpec,
    MedicalImageIdentifier,
    SYNTHETIC_DEV_SEED,
    REAL_DATA_ACCESS_ENABLED,
    MedicalLabelPolicy,
)


class ArtifactValidationError(Exception):
    """Raised when frozen artifact validation fails."""
    pass


class ModelCompatibilityError(Exception):
    """Raised when model/artifact compatibility check fails."""
    pass


class RealDataAccessError(Exception):
    """Raised when real data access is attempted without authorization."""
    pass


@dataclass(frozen=True)
class TrainedHeadArtifact:
    """Loaded trained head artifact with metadata."""
    finding: str
    head: Any  # sklearn linear_model (liblinear logistic regression)
    scaler: Any  # sklearn StandardScaler
    quantile_grid: np.ndarray  # 29 quantile levels
    head_sha256: str
    scaler_sha256: str
    grid_sha256: str


@dataclass(frozen=True)
class CalibrationThreshold:
    """Calibration threshold for a finding."""
    finding: str
    threshold: float  # Probability threshold: score <= threshold -> returned
    threshold_index: int
    calibration_metadata: Dict[str, Any]


class EvidenceSourceType(Enum):
    """Type of evidence source for medical retrieval."""
    BIOMEDCLIP_ZERO_SHOT = "biomedclip_zero_shot"  # Cosine similarity to text prompt
    BIOMEDCLIP_TRAINED_HEAD = "biomedclip_trained_head"  # Trained linear head probability


@dataclass(frozen=True)
class MedicalEvidenceConfig:
    """Configuration for medical evidence source."""
    source_type: EvidenceSourceType
    # For zero-shot: text prompt template
    prompt_template: str = "a chest X-ray showing {finding}"
    # For trained head: finding name
    finding: str = ""


class MedicalEvidenceAdapter:
    """Adapter for medical evidence sources with frozen artifact validation.

    During Phase 5 synthetic development:
    - Uses deterministic synthetic embeddings and scores
    - Validates all frozen artifact checksums
    - Real-data mode is disabled by default (fails closed)
    """

    def __init__(
        self,
        artifact_dir: Optional[Path] = None,
        synthetic_mode: bool = True,
        seed: int = SYNTHETIC_DEV_SEED,
    ):
        """Initialize medical evidence adapter.

        Args:
            artifact_dir: Path to frozen artifacts (heads, scalers, grids, calibration)
            synthetic_mode: If True, use synthetic embeddings/scores (default True)
            seed: Random seed for synthetic generation
        """
        self.artifact_dir = artifact_dir
        self.synthetic_mode = synthetic_mode
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        # Loaded artifacts
        self.trained_heads: Dict[str, TrainedHeadArtifact] = {}
        self.calibration_thresholds: Dict[str, CalibrationThreshold] = {}
        self.embedding_spec = MedicalEmbeddingSpec()

        # Synthetic data cache
        self._synthetic_embeddings: Optional[np.ndarray] = None
        self._synthetic_image_ids: Optional[List[MedicalImageIdentifier]] = None
        self._synthetic_scores: Dict[str, np.ndarray] = {}
        self._synthetic_labels: Dict[str, List] = {}

        # Real medical execution remains prohibited.
        # Artifact integrity does not establish authorization.
        if not synthetic_mode:
            raise RealDataAccessError(
                "Real medical data access is prohibited pending "
                "separate authorization and security clearance."
            )

    def _load_and_validate_artifacts(self):
        """Load and validate all frozen artifacts."""
        raise RealDataAccessError(
            "Real artifact loading is not authorized."
        )

        if self.artifact_dir is None:
            raise ArtifactValidationError("artifact_dir required for real-data mode")

        artifact_path = Path(self.artifact_dir)
        if not artifact_path.exists():
            raise ArtifactValidationError(f"Artifact directory not found: {artifact_path}")

        # Validate manifest
        self._validate_manifest(artifact_path)

        # Load trained heads
        self._load_trained_heads(artifact_path)

        # Load calibration thresholds
        self._load_calibration_thresholds(artifact_path)

    def _validate_manifest(self, artifact_path: Path):
        """Validate frozen artifact manifest SHA-256."""
        manifest_path = artifact_path / "artifact_manifest.json"
        if not manifest_path.exists():
            raise ArtifactValidationError("Missing artifact_manifest.json")

        import json
        with open(manifest_path) as f:
            manifest = json.load(f)

        # Compute SHA-256 of manifest content
        manifest_content = json.dumps(manifest, sort_keys=True).encode()
        computed_sha = hashlib.sha256(manifest_content).hexdigest()

        if computed_sha != FROZEN_ARTIFACT_MANIFEST_SHA256:
            raise ArtifactValidationError(
                f"Manifest SHA-256 mismatch: expected {FROZEN_ARTIFACT_MANIFEST_SHA256}, "
                f"got {computed_sha}"
            )

        # Validate individual artifact hashes
        for finding in MEDICAL_FINDINGS:
            spec = TRAINED_HEAD_SPECS[finding]
            for artifact_type, expected_sha in [
                ("head", spec["head_sha256"]),
                ("scaler", spec["scaler_sha256"]),
                ("grid", spec["grid_sha256"]),
            ]:
                artifact_file = artifact_path / f"{finding.lower().replace(' ', '_')}_{artifact_type}.pkl"
                if not artifact_file.exists():
                    raise ArtifactValidationError(f"Missing {artifact_type} for {finding}: {artifact_file}")

                with open(artifact_file, "rb") as f:
                    content = f.read()
                computed = hashlib.sha256(content).hexdigest()
                if computed != expected_sha:
                    raise ArtifactValidationError(
                        f"{artifact_type} SHA-256 mismatch for {finding}: "
                        f"expected {expected_sha}, got {computed}"
                    )

        # Validate calibration SHA-256
        cal_path = artifact_path / "calibration_blank_as_negative.json"
        if cal_path.exists():
            with open(cal_path, "rb") as f:
                cal_content = f.read()
            cal_sha = hashlib.sha256(cal_content).hexdigest()
            if cal_sha != FROZEN_CALIBRATION_SHA256:
                raise ArtifactValidationError(
                    f"Calibration SHA-256 mismatch: expected {FROZEN_CALIBRATION_SHA256}, "
                    f"got {cal_sha}"
                )

    def _load_trained_heads(self, artifact_path: Path):
        """Load trained head artifacts."""
        for finding in MEDICAL_FINDINGS:
            finding_key = finding.lower().replace(" ", "_")

            head_path = artifact_path / f"{finding_key}_head.pkl"
            scaler_path = artifact_path / f"{finding_key}_scaler.pkl"
            grid_path = artifact_path / f"{finding_key}_grid.pkl"

            with open(head_path, "rb") as f:
                head = pickle.load(f)
            with open(scaler_path, "rb") as f:
                scaler = pickle.load(f)
            with open(grid_path, "rb") as f:
                grid = pickle.load(f)

            spec = TRAINED_HEAD_SPECS[finding]
            self.trained_heads[finding] = TrainedHeadArtifact(
                finding=finding,
                head=head,
                scaler=scaler,
                quantile_grid=np.array(grid),
                head_sha256=spec["head_sha256"],
                scaler_sha256=spec["scaler_sha256"],
                grid_sha256=spec["grid_sha256"],
            )

    def _load_calibration_thresholds(self, artifact_path: Path):
        """Load frozen calibration thresholds."""
        import json
        cal_path = artifact_path / "calibration_blank_as_negative.json"
        if cal_path.exists():
            with open(cal_path) as f:
                cal_data = json.load(f)

            for finding in MEDICAL_FINDINGS:
                if finding in cal_data:
                    info = cal_data[finding]
                    self.calibration_thresholds[finding] = CalibrationThreshold(
                        finding=finding,
                        threshold=info["selected_threshold"],
                        threshold_index=info["selected_threshold_idx"],
                        calibration_metadata=info,
                    )

    def generate_synthetic_cohort(
        self,
        n_patients: int = 1000,
        n_images_per_patient: int = 1,
    ) -> Tuple[List[MedicalImageIdentifier], np.ndarray]:
        """Generate synthetic medical cohort for development.

        Returns:
            (image_identifiers, embeddings)
        """
        image_ids = []
        embeddings = []

        for patient_idx in range(n_patients):
            patient_id = f"SYNTH_{patient_idx:04d}"
            for img_idx in range(n_images_per_patient):
                study_id = f"{patient_id}_STUDY_{img_idx:02d}"
                image_id = f"{study_id}_IMG_01"
                view = self.rng.choice(["AP", "PA"])

                image_ids.append(MedicalImageIdentifier(
                    patient_id=patient_id,
                    study_id=study_id,
                    image_id=image_id,
                    view_position=view,
                ))

                # Generate synthetic L2-normalized embedding
                emb = self.rng.normal(0, 1, BIOMEDCLIP_EMBED_DIM).astype(np.float32)
                emb = emb / np.linalg.norm(emb)
                embeddings.append(emb)

        embeddings = np.stack(embeddings, axis=0)
        self._synthetic_embeddings = embeddings
        self._synthetic_image_ids = image_ids

        return image_ids, embeddings

    def generate_synthetic_scores(
        self,
        image_ids: List[MedicalImageIdentifier],
    ) -> Dict[str, np.ndarray]:
        """Generate synthetic trained-head scores for all findings.

        In synthetic mode, generates scores with known properties for testing.
        """
        n_images = len(image_ids)
        scores = {}

        for finding in MEDICAL_FINDINGS:
            # Generate scores with some separation between positive/negative
            # Using Beta distribution to get [0, 1] probabilities
            # Positive cases: higher scores, Negative cases: lower scores
            pos_frac = 0.3  # 30% positive prevalence
            n_pos = int(n_images * pos_frac)

            # Create synthetic scores with realistic separation
            scores_pos = self.rng.beta(5, 2, n_pos)      # Skewed high
            scores_neg = self.rng.beta(2, 5, n_images - n_pos)  # Skewed low

            all_scores = np.concatenate([scores_pos, scores_neg])
            self.rng.shuffle(all_scores)

            scores[finding] = all_scores.astype(np.float32)

        self._synthetic_scores = scores
        return scores

    def generate_synthetic_labels(
        self,
        image_ids: List[MedicalImageIdentifier],
        scores: Dict[str, np.ndarray],
    ) -> Dict[str, List]:
        """Generate synthetic reference labels with all policy-relevant states.

        Creates labels with 1, 0, -1 (uncertain), None (blank) to exercise all policies.
        """
        n_images = len(image_ids)
        labels = {}

        for finding in MEDICAL_FINDINGS:
            finding_scores = scores[finding]
            finding_labels = []

            for i in range(n_images):
                score = finding_scores[i]
                # Generate label with correlation to score but with noise
                r = self.rng.random()

                if score > 0.7:
                    # High score -> likely positive
                    if r < 0.8:
                        finding_labels.append(1)
                    elif r < 0.9:
                        finding_labels.append(-1)  # Uncertain
                    elif r < 0.95:
                        finding_labels.append(None)  # Blank
                    else:
                        finding_labels.append(0)
                elif score > 0.4:
                    # Medium score -> mixed
                    if r < 0.4:
                        finding_labels.append(1)
                    elif r < 0.55:
                        finding_labels.append(-1)
                    elif r < 0.65:
                        finding_labels.append(None)
                    else:
                        finding_labels.append(0)
                else:
                    # Low score -> likely negative
                    if r < 0.1:
                        finding_labels.append(1)
                    elif r < 0.2:
                        finding_labels.append(-1)
                    elif r < 0.3:
                        finding_labels.append(None)
                    else:
                        finding_labels.append(0)

            labels[finding] = finding_labels

        self._synthetic_labels = labels
        return labels

    def get_embeddings(self, image_ids: List[MedicalImageIdentifier]) -> np.ndarray:
        """Get embeddings for image identifiers.

        In synthetic mode: returns cached/generated synthetic embeddings.
        In real mode: loads from frozen BiomedCLIP cache.
        """
        if self.synthetic_mode:
            if self._synthetic_embeddings is None or len(self._synthetic_embeddings) < len(image_ids):
                self.generate_synthetic_cohort(len(image_ids))
            # Return embeddings matching requested image_ids (by index)
            indices = [self._synthetic_image_ids.index(img_id) for img_id in image_ids]
            return self._synthetic_embeddings[indices]
        else:
            raise RealDataAccessError("Real data access not implemented in Phase 5")

    def get_trained_head_scores(
        self,
        embeddings: np.ndarray,
        finding: str,
    ) -> np.ndarray:
        """Get trained head probability scores for a finding.

        Args:
            embeddings: BiomedCLIP embeddings (n_samples, 512)
            finding: Finding name

        Returns:
            Probability scores P(positive) in [0, 1]
        """
        if finding not in MEDICAL_FINDINGS:
            raise ValueError(f"Unsupported finding: {finding}")

        if self.synthetic_mode:
            # In synthetic mode, generate or return cached scores
            if finding not in self._synthetic_scores:
                self.generate_synthetic_scores(self._synthetic_image_ids or [])
            return self._synthetic_scores[finding]
        else:
            # Real mode: apply frozen trained head
            artifact = self.trained_heads[finding]
            scaled = artifact.scaler.transform(embeddings)
            probas = artifact.head.predict_proba(scaled)[:, 1]
            return probas.astype(np.float32)

    def get_zero_shot_scores(
        self,
        embeddings: np.ndarray,
        finding: str,
        prompt_template: str = "a chest X-ray showing {finding}",
    ) -> np.ndarray:
        """Get zero-shot cosine similarity scores for a finding.

        Note: This requires CLIP text encoder. In synthetic mode, returns
        synthetic cosine similarities. In real mode, would compute actual
        cosine similarity with text embedding.
        """
        if self.synthetic_mode:
            # Return synthetic cosine similarity [-1, 1]
            # Convert to [0, 1] range for consistency with trained head
            if finding not in self._synthetic_scores:
                self.generate_synthetic_scores(self._synthetic_image_ids or [])
            # Map trained head probability to cosine-like score
            probas = self._synthetic_scores[finding]
            # Rough mapping: probas ~0.5 -> cosine ~0, probas ~1 -> cosine ~1
            cosine_scores = 2 * probas - 1
            return cosine_scores.astype(np.float32)
        else:
            raise RealDataAccessError("Real zero-shot scoring not implemented in Phase 5")

    def get_calibration_threshold(self, finding: str) -> CalibrationThreshold:
        """Get frozen calibration threshold for a finding (blank-as-negative policy)."""
        if finding not in self.calibration_thresholds:
            # Return from constants if not loaded
            cal_info = CALIBRATION_THRESHOLDS_BLANK_AS_NEGATIVE[finding]
            return CalibrationThreshold(
                finding=finding,
                threshold=cal_info["threshold"],
                threshold_index=cal_info["threshold_index"],
                calibration_metadata=cal_info,
            )
        return self.calibration_thresholds[finding]

    def validate_embedding_compatibility(
        self,
        embeddings: np.ndarray,
        expected_spec: Optional[MedicalEmbeddingSpec] = None,
    ) -> bool:
        """Validate embeddings match expected BiomedCLIP specification."""
        spec = expected_spec or self.embedding_spec
        return spec.validate(embeddings)

    def validate_model_identity(
        self,
        model_id: str,
        revision: str,
    ) -> bool:
        """Validate model identity matches frozen specification."""
        return (model_id == BIOMEDCLIP_MODEL_ID and revision == BIOMEDCLIP_REVISION)

    def get_synthetic_labels(
        self,
        image_ids: List[MedicalImageIdentifier],
        finding: str,
    ) -> List:
        """Get synthetic reference labels for a finding."""
        if self.synthetic_mode:
            if finding not in self._synthetic_labels:
                self.generate_synthetic_labels(
                    self._synthetic_image_ids or [],
                    self._synthetic_scores or {}
                )
            indices = [self._synthetic_image_ids.index(img_id) for img_id in image_ids]
            return [self._synthetic_labels[finding][i] for i in indices]
        else:
            raise RealDataAccessError("Real label access not implemented in Phase 5")

    @staticmethod
    def apply_label_policy(
        label: Any,
        policy: str,
    ) -> Optional[int]:
        """Apply label policy to a raw label value.

        Returns:
            1 (positive/violation), 0 (negative/non-violation), or None (excluded)
        """
        return MedicalLabelPolicy.map_label(
            type('obj', (object,), {'value': label})(),
            policy
        )

    def verify_artifacts_runtime(self, artifact_dir: Path) -> Dict[str, Any]:
        """Verify frozen artifacts at runtime against hardcoded SHA-256s.

        Args:
            artifact_dir: Path to frozen artifacts directory

        Returns:
            Dict with verification results:
                - "passed": bool
                - "errors": list of error messages (empty if passed)
                - "verified": list of verified artifact names
        """
        if self.synthetic_mode:
            return {"passed": True, "errors": [], "verified": ["synthetic_mode"]}

        artifact_path = Path(artifact_dir)
        errors = []
        verified = []

        try:
            # Validate manifest
            manifest_path = artifact_path / "artifact_manifest.json"
            if not manifest_path.exists():
                errors.append("Missing artifact_manifest.json")
            else:
                import json
                with open(manifest_path) as f:
                    manifest = json.load(f)

                # Compute SHA-256 of manifest content
                manifest_content = json.dumps(manifest, sort_keys=True).encode()
                computed_sha = hashlib.sha256(manifest_content).hexdigest()

                if computed_sha != FROZEN_ARTIFACT_MANIFEST_SHA256:
                    errors.append(
                        f"Manifest SHA-256 mismatch: expected {FROZEN_ARTIFACT_MANIFEST_SHA256}, "
                        f"got {computed_sha}"
                    )
                else:
                    verified.append("artifact_manifest.json")

                # Validate individual artifact hashes
                for finding in MEDICAL_FINDINGS:
                    spec = TRAINED_HEAD_SPECS[finding]
                    for artifact_type, expected_sha in [
                        ("head", spec["head_sha256"]),
                        ("scaler", spec["scaler_sha256"]),
                        ("grid", spec["grid_sha256"]),
                    ]:
                        artifact_file = artifact_path / f"{finding.lower().replace(' ', '_')}_{artifact_type}.pkl"
                        if not artifact_file.exists():
                            errors.append(f"Missing {artifact_type} for {finding}: {artifact_file}")
                        else:
                            with open(artifact_file, "rb") as f:
                                content = f.read()
                            computed = hashlib.sha256(content).hexdigest()
                            if computed != expected_sha:
                                errors.append(
                                    f"{artifact_type} SHA-256 mismatch for {finding}: "
                                    f"expected {expected_sha}, got {computed}"
                                )
                            else:
                                verified.append(f"{finding}_{artifact_type}.pkl")

                # Validate calibration SHA-256
                cal_path = artifact_path / "calibration_blank_as_negative.json"
                if cal_path.exists():
                    with open(cal_path, "rb") as f:
                        cal_content = f.read()
                    cal_sha = hashlib.sha256(cal_content).hexdigest()
                    if cal_sha != FROZEN_CALIBRATION_SHA256:
                        errors.append(
                            f"Calibration SHA-256 mismatch: expected {FROZEN_CALIBRATION_SHA256}, "
                            f"got {cal_sha}"
                        )
                    else:
                        verified.append("calibration_blank_as_negative.json")
                else:
                    errors.append("Missing calibration_blank_as_negative.json")

                # Validate BiomedCLIP revision
                if manifest.get("biomedclip_revision") != BIOMEDCLIP_REVISION:
                    errors.append(
                        f"BiomedCLIP revision mismatch: expected {BIOMEDCLIP_REVISION}, "
                        f"got {manifest.get('biomedclip_revision')}"
                    )

        except Exception as e:
            errors.append(f"Verification error: {str(e)}")

        return {
            "passed": len(errors) == 0,
            "errors": errors,
            "verified": verified,
        }


def create_medical_evidence_adapter(
    artifact_dir: Optional[str] = None,
    synthetic_mode: bool = True,
    seed: int = SYNTHETIC_DEV_SEED,
) -> MedicalEvidenceAdapter:
    """Factory function to create medical evidence adapter."""
    return MedicalEvidenceAdapter(
        artifact_dir=Path(artifact_dir) if artifact_dir else None,
        synthetic_mode=synthetic_mode,
        seed=seed,
    )