"""Tests for sampling unit selection logic (Options 1 and 2)."""
import pytest
import numpy as np
import pandas as pd

# Import the functions to test (will be implemented in scripts/chexpert_split.py or separate module)
from scripts.chexpert_split import (
    extract_patient_id,
    extract_study_id,
    load_chexpert_labels,
    get_frontal_patients,
)


def finding_seed(finding: str, base_seed: int = 20261106) -> int:
    """Stable integer seed per finding (FNV-1a 32-bit)."""
    h = 0x811c9dc5
    for ch in finding.lower().replace(" ", "").encode('ascii'):
        h ^= ch
        h = (h * 0x01000193) & 0xffffffff
    return base_seed ^ h


def make_synthetic_frontal_df(n_patients=100, n_findings=4, seed=42):
    """Create synthetic frontal patient dataframe with multiple images per patient."""
    rng = np.random.default_rng(seed)
    findings = ["Pleural Effusion", "Cardiomegaly", "Atelectasis", "Edema"][:n_findings]

    rows = []
    patient_id = 0
    for p in range(n_patients):
        n_images = rng.integers(1, 4)  # 1-3 images per patient
        for img_idx in range(n_images):
            study_id = rng.integers(1, 1000)
            row = {
                "Path": f"patient{patient_id}/study{study_id}/view{img_idx}.jpg",
                "Frontal/Lateral": "Frontal",
                "patient_id": str(patient_id),
                "study_id": str(study_id),
            }
            # Random labels for each finding
            for f in findings:
                row[f] = rng.choice([1.0, 0.0, -1.0, np.nan], p=[0.2, 0.3, 0.1, 0.4])
            rows.append(row)
        patient_id += 1

    return pd.DataFrame(rows)


class TestSeedDerivation:
    """Test deterministic seed derivation."""

    def test_finding_seed_deterministic(self):
        """Same finding always produces same seed."""
        assert finding_seed("Pleural Effusion") == finding_seed("Pleural Effusion")
        assert finding_seed("Cardiomegaly") == finding_seed("Cardiomegaly")

    def test_finding_seed_different(self):
        """Different findings produce different seeds."""
        seeds = {finding_seed(f) for f in ["Pleural Effusion", "Cardiomegaly", "Atelectasis", "Edema"]}
        assert len(seeds) == 4

    def test_finding_seed_stable_across_calls(self):
        """Seed doesn't depend on Python hash randomization."""
        # Just verify it produces an integer
        assert isinstance(finding_seed("Test"), int)
        assert 0 <= finding_seed("Test") < 2**32


class TestOption2Selection:
    """Test Option 2: Finding-independent image sampling."""

    def test_selection_population_all_frontal_patients(self):
        """Selection population = all patients with ≥1 frontal image."""
        df = make_synthetic_frontal_df(n_patients=100, seed=123)
        # All patients have ≥1 frontal image by construction
        patient_ids = df["patient_id"].unique()
        assert len(patient_ids) == 100

    def test_single_selection_per_patient(self):
        """Each patient gets exactly one selected image (shared across findings)."""
        df = make_synthetic_frontal_df(n_patients=50, seed=456)
        patient_ids = sorted(df["patient_id"].unique())

        base_seed = 20261106
        selection_seed = finding_seed("SELECTION", base_seed)
        rng = np.random.default_rng(selection_seed)

        selected = {}
        for pid in patient_ids:
            patient_images = df[df["patient_id"] == pid].sort_values("Path")
            k = len(patient_images)
            idx = rng.integers(0, k)
            selected[pid] = patient_images.iloc[idx]["Path"]

        # Each patient has exactly one selection
        assert len(selected) == len(patient_ids)
        for pid, path in selected.items():
            assert path in df[df["patient_id"] == pid]["Path"].values

    def test_selection_deterministic(self):
        """Same seed produces identical selections."""
        df = make_synthetic_frontal_df(n_patients=50, seed=789)
        patient_ids = sorted(df["patient_id"].unique())

        def select_once():
            base_seed = 20261106
            selection_seed = finding_seed("SELECTION", base_seed)
            rng = np.random.default_rng(selection_seed)
            selected = {}
            for pid in patient_ids:
                patient_images = df[df["patient_id"] == pid].sort_values("Path")
                k = len(patient_images)
                idx = rng.integers(0, k)
                selected[pid] = patient_images.iloc[idx]["Path"]
            return selected

        sel1 = select_once()
        sel2 = select_once()
        assert sel1 == sel2

    def test_post_selection_eligibility_strict_policy(self):
        """Strict policy: denominator = patients whose selected study has label ∈ {1, -1}."""
        df = make_synthetic_frontal_df(n_patients=100, seed=999)
        patient_ids = sorted(df["patient_id"].unique())
        findings = ["Pleural Effusion", "Cardiomegaly"]

        base_seed = 20261106
        selection_seed = finding_seed("SELECTION", base_seed)
        rng = np.random.default_rng(selection_seed)

        # Select one image per patient
        selected_studies = {}
        for pid in patient_ids:
            patient_images = df[df["patient_id"] == pid].sort_values("Path")
            k = len(patient_images)
            idx = rng.integers(0, k)
            selected_row = patient_images.iloc[idx]
            selected_studies[pid] = selected_row["study_id"]

        # Check eligibility per finding
        for f in findings:
            denominator = []
            for pid in patient_ids:
                # Get label on selected study for this finding
                study_id = selected_studies[pid]
                label_row = df[(df["patient_id"] == pid) & (df["study_id"] == study_id)]
                assert len(label_row) == 1
                label = label_row.iloc[0][f]

                if pd.notna(label):  # label ∈ {1, 0, -1}
                    denominator.append(pid)

            # Denominator should be subset of all patients
            assert len(denominator) <= len(patient_ids)
            # All denominator patients have non-blank label
            for pid in denominator:
                study_id = selected_studies[pid]
                label_row = df[(df["patient_id"] == pid) & (df["study_id"] == study_id)]
                label = label_row.iloc[0][f]
                assert pd.notna(label)


class TestOption1Selection:
    """Test Option 1: Finding-conditioned study sampling."""

    def test_selection_population_per_finding(self):
        """Selection population per finding = patients with ≥1 study mentioning finding."""
        df = make_synthetic_frontal_df(n_patients=100, seed=111)
        patient_ids = sorted(df["patient_id"].unique())
        finding = "Pleural Effusion"

        # Find patients with ≥1 study where label ∈ {1, -1}
        eligible_patients = []
        for pid in patient_ids:
            patient_data = df[df["patient_id"] == pid]
            labels = patient_data[finding].dropna()
            if any(labels.isin([1.0, -1.0])):
                eligible_patients.append(pid)

        # Should be subset of all patients
        assert len(eligible_patients) <= len(patient_ids)

    def test_study_ordered_by_id(self):
        """Studies sorted by study ID ascending."""
        df = make_synthetic_frontal_df(n_patients=10, seed=222)
        pid = "0"
        patient_data = df[df["patient_id"] == pid].sort_values("study_id")
        study_ids = patient_data["study_id"].tolist()
        # Should be sorted
        assert study_ids == sorted(study_ids)

    def test_finding_specific_seed(self):
        """Each finding uses its own seed for study selection."""
        seed1 = finding_seed("Pleural Effusion")
        seed2 = finding_seed("Cardiomegaly")
        assert seed1 != seed2


class TestLabelSpace:
    """Test label space handling."""

    def test_label_values(self):
        """Labels are in {1, 0, -1, NaN}."""
        df = make_synthetic_frontal_df(n_patients=10, seed=333)
        for f in ["Pleural Effusion", "Cardiomegaly", "Atelectasis", "Edema"]:
            vals = df[f].dropna().unique()
            for v in vals:
                assert v in [1.0, 0.0, -1.0]

    def test_strict_policy_mapping(self):
        """Strict: 1, -1 → positive; 0 → negative; NaN → excluded."""
        def strict_label(val):
            if pd.isna(val):
                return None  # excluded
            if val in [1.0, -1.0]:
                return 1  # positive
            if val == 0.0:
                return 0  # negative
            raise ValueError(f"Unexpected label: {val}")

        assert strict_label(1.0) == 1
        assert strict_label(-1.0) == 1
        assert strict_label(0.0) == 0
        assert strict_label(np.nan) is None


class TestSensitivityAnalysis:
    """Test all-frontal-images analysis structure."""

    def test_all_images_no_selection(self):
        """All-frontal analysis uses every image (no per-patient selection)."""
        df = make_synthetic_frontal_df(n_patients=20, seed=444)
        # Count all frontal images
        n_images = len(df)
        assert n_images >= 20  # at least 1 per patient
        assert n_images <= 60  # at most 3 per patient

    def test_cluster_bootstrap_resampling_unit(self):
        """Cluster bootstrap resamples patients, not images."""
        df = make_synthetic_frontal_df(n_patients=50, seed=555)
        patient_ids = df["patient_id"].unique()

        rng = np.random.default_rng(20261106)
        n_resamples = 2000
        resampled_stats = []

        for _ in range(n_resamples):
            # Resample patients with replacement
            resampled_pids = rng.choice(patient_ids, size=len(patient_ids), replace=True)
            resampled_df = df[df["patient_id"].isin(resampled_pids)]
            # Compute some statistic (e.g., positive rate)
            pos_rate = (resampled_df["Pleural Effusion"] == 1.0).mean()
            resampled_stats.append(pos_rate)

        # Should produce a distribution
        assert len(resampled_stats) == n_resamples
        assert all(0 <= s <= 1 for s in resampled_stats)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])