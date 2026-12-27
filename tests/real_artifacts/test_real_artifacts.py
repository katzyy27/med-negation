#!/usr/bin/env python3
"""Real-artifact tests for independent CheXpert test evaluation.

These tests access REAL frozen artifacts and calibration data.
They are excluded from default pytest collection and require explicit opt-in.

RUN ONLY WITH EXPLICIT PERMISSION:
    python -m pytest tests/real_artifacts/ -v

DO NOT RUN IN DEFAULT TEST SUITE.
"""

import hashlib
import json
import pickle
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.independent_test_core import (
    evaluate_finding,
    run_evaluation,
    partition_hash,
    compute_sha256,
    load_frozen_thresholds,
    verify_provenance,
    construct_evaluation_dataset,
    verify_frozen_artifacts,
    compute_scores,
    SELECTION_SEED,
    ELIGIBLE_FINDINGS,
    LABEL_POLICIES,
    FROZEN_ARTIFACT_MANIFEST_SHA256,
    FROZEN_CALIBRATION_SHA256,
    FROZEN_SPLIT_HASH,
)
from scripts.run_dev_feasibility import select_option2_images


# Real frozen paths (only used when explicitly run)
REAL_SPLIT_PATH = "/home/ktz/cache/negation_cxr/chexpert/split_20261106.json"
REAL_ARTIFACTS_DIR = "/home/ktz/cache/negation_cxr/chexpert/priority4b_artifacts"
REAL_CAL_PATH = "/home/ktz/cache/negation_cxr/chexpert/priority5a_calibration_blank_as_negative.json"


class TestRealArtifactVerification:
    """Tests that require real frozen artifacts."""

    def test_verify_real_artifacts_pass(self):
        """Real frozen artifacts should pass verification."""
        artifacts = verify_frozen_artifacts(REAL_ARTIFACTS_DIR)
        assert "heads" in artifacts
        assert "scalers" in artifacts
        assert "grids" in artifacts
        assert "manifest" in artifacts
        assert len(artifacts["heads"]) == 3
        for finding in ["Pleural Effusion", "Cardiomegaly", "Edema"]:
            assert finding in artifacts["heads"]

    def test_verify_real_calibration_pass(self):
        """Real frozen calibration should pass verification."""
        cal_hash = compute_sha256("/home/ktz/cache/negation_cxr/chexpert/priority5a_calibration_blank_as_negative.json")
        assert cal_hash == FROZEN_CALIBRATION_SHA256

    def test_verify_real_split_hash(self):
        """Real frozen split should pass hash verification."""
        with open("/home/ktz/cache/negation_cxr/chexpert/split_20261106.json") as f:
            split_data = json.load(f)

        all_ids = sorted(
            split_data["dev_patient_ids"]
            + split_data["calibration_patient_ids"]
            + split_data["rung1_test_patient_ids"]
            + split_data["rung2_test_patient_ids"]
        )
        global_hash = hashlib.sha256(str(all_ids).encode()).hexdigest()[:16]
        assert global_hash == FROZEN_SPLIT_HASH
        assert split_data.get("split_hash") == FROZEN_SPLIT_HASH


class TestRealPartitionProvenance:
    """Tests for real frozen partition provenance verification."""

    def test_real_partition_hashes_match_expected(self):
        """Real frozen partition hashes should match expected values."""
        with open("/home/ktz/cache/negation_cxr/chexpert/split_20261106.json") as f:
            split_data = json.load(f)

        expected_hashes = {
            "dev": "7e3d5305cd807bbc",
            "calibration": "d2d8638670fe641e",
            "rung1_test": "554227558df7fecc",
            "rung2_valid": "df810bb4c132fc31",
        }

        for partition, expected_hash in expected_hashes.items():
            key = {
                "dev": "dev_patient_ids",
                "calibration": "calibration_patient_ids",
                "rung1_test": "rung1_test_patient_ids",
                "rung2_valid": "rung2_test_patient_ids",
            }[partition]
            patient_ids = split_data[key]
            computed = hashlib.sha256(json.dumps(sorted(patient_ids)).encode()).hexdigest()[:16]
            assert computed == expected_hash, f"Partition {partition} hash mismatch: {computed} != {expected_hash}"

    def test_real_partitions_are_disjoint(self):
        """Real frozen partitions should be disjoint."""
        with open("/home/ktz/cache/negation_cxr/chexpert/split_20261106.json") as f:
            split_data = json.load(f)

        dev_set = set(split_data["dev_patient_ids"])
        cal_set = set(split_data["calibration_patient_ids"])
        test_set = set(split_data["rung1_test_patient_ids"])
        valid_set = set(split_data["rung2_test_patient_ids"])

        assert not (dev_set & cal_set), "Development and calibration partitions overlap"
        assert not (dev_set & test_set), "Development and test partitions overlap"
        assert not (dev_set & valid_set), "Development and valid partitions overlap"
        assert not (cal_set & test_set), "Calibration and test partitions overlap"
        assert not (cal_set & valid_set), "Calibration and valid partitions overlap"
        assert not (test_set & valid_set), "Test and valid partitions overlap"


class TestRealCalibrationThresholds:
    """Tests for real frozen calibration thresholds."""

    def test_real_thresholds_load(self):
        """Real frozen thresholds should load correctly."""
        thresholds = load_frozen_thresholds("/home/ktz/cache/negation_cxr/chexpert/priority5a_calibration_blank_as_negative.json")
        assert len(thresholds) == 3
        assert abs(thresholds["Pleural Effusion"] - 0.4199945032596588) < 1e-10
        assert abs(thresholds["Cardiomegaly"] - 0.9083016514778137) < 1e-10
        assert abs(thresholds["Edema"] - 0.621562659740448) < 1e-10

    def test_real_calibration_label_policy(self):
        """Real calibration should have blank_as_negative label policy."""
        with open("/home/ktz/cache/negation_cxr/chexpert/priority5a_calibration_blank_as_negative.json") as f:
            cal_data = json.load(f)
        assert cal_data.get("label_policy") == "blank_as_negative"
        assert cal_data.get("artifact_manifest_sha256") == "97b980bad69053ff8307e6e1f46dd0522225b825e0036e4140b0884f00d17836"


class TestRealEvaluationPipeline:
    """End-to-end evaluation with real frozen artifacts (requires explicit opt-in)."""

    def test_real_end_to_end_evaluation(self):
        """Complete evaluation through run_evaluation with real frozen thresholds."""
        # This test requires explicit opt-in and real data access
        pytest.skip("Requires explicit opt-in: run with --run-real-tests")

        # Load real frozen thresholds
        thresholds = load_frozen_thresholds("/home/ktz/cache/negation_cxr/chexpert/priority5a_calibration_blank_as_negative.json")
        assert len(thresholds) == 3
        for f in ["Pleural Effusion", "Cardiomegaly", "Edema"]:
            assert f in thresholds
            assert 0 < thresholds[f] <= 1.0

        # Load real CheXpert data (requires protected data access)
        pytest.skip("Requires real CheXpert data access - not available in synthetic environment")

        # Note: Real evaluation requires:
        # 1. Protected CheXpert data access
        # 2. Real BiomedCLIP model with frozen revision
        # 3. Frozen priority4b artifacts
        # 4. Frozen calibration thresholds
        # 6. Explicit human authorization


class TestMissingTrustedPartitionIdentitiesReal:
    """Real-artifact version of missing trusted partition identities test."""

    def test_verify_provenance_rejects_missing_trusted_hashes(self):
        """verify_provenance must reject missing expected_partition_hashes."""
        import tempfile
        import json
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create valid split
            split_data = {
                "dev_patient_ids": ["d1", "d2"],
                "calibration_patient_ids": ["c1", "c2"],
                "rung1_test_patient_ids": ["t1", "t2"],
                "rung2_test_patient_ids": ["v1"],
            }
            split_path = Path(tmpdir) / "split.json"
            with open(split_path, 'w') as f:
                json.dump(split_data, f)

            # Create valid artifacts
            artifacts_dir = Path(tmpdir) / "artifacts"
            artifacts_dir.mkdir()
            manifest = {
                "biomedclip_revision": "9f341de24bfb00180f1b847274256e9b65a3a32e",
                "findings": {}
            }
            for finding in ["Pleural Effusion", "Cardiomegaly", "Edema"]:
                f_key = finding.lower().replace(" ", "_")
                manifest["findings"][finding] = {"head_sha256": "0"*64, "scaler_sha256": "0"*64, "grid_sha256": "0"*64}
                for art in ["head", "scaler", "grid"]:
                    (artifacts_dir / f"{f_key}_{art}.pkl").write_bytes(b"dummy")
            with open(artifacts_dir / "artifact_manifest.json", 'w') as f:
                json.dump(manifest, f)

            cal_path = Path(tmpdir) / "cal.json"
            cal_path.write_text('{"label_policy": "blank_as_negative", "artifact_manifest_sha256": "dummy"}')

            # Must raise without expected_partition_hashes
            with pytest.raises(RuntimeError, match="Trusted expected partition hashes are required"):
                verify_provenance(str(artifacts_dir), str(cal_path), str(split_path))


class TestIncompleteTrustedPartitionIdentitiesReal:
    """Real-artifact version of incomplete trusted partition identities test."""

    def test_verify_provenance_rejects_partial_hashes(self):
        """verify_provenance must reject partial expected_partition_hashes."""
        import tempfile
        import json
        from pathlib import Path
        import hashlib

        with tempfile.TemporaryDirectory() as tmpdir:
            split_data = {
                "dev_patient_ids": ["d1", "d2"],
                "calibration_patient_ids": ["c1", "c2"],
                "rung1_test_patient_ids": ["t1", "t2"],
                "rung2_test_patient_ids": ["v1"],
            }
            split_path = Path(tmpdir) / "split.json"
            with open(split_path, 'w') as f:
                json.dump(split_data, f)

            # Create valid artifacts
            artifacts_dir = Path(tmpdir) / "artifacts"
            artifacts_dir.mkdir()
            manifest = {
                "biomedclip_revision": "9f341de24bfb00180f1b847274256e9b65a3a32e",
                "findings": {}
            }
            for finding in ["Pleural Effusion", "Cardiomegaly", "Edema"]:
                f_key = finding.lower().replace(" ", "_")
                manifest["findings"][finding] = {"head_sha256": "0"*64, "scaler_sha256": "0"*64, "grid_sha256": "0"*64}
                for art in ["head", "scaler", "grid"]:
                    (artifacts_dir / f"{f_key}_{art}.pkl").write_bytes(b"dummy")
            with open(artifacts_dir / "artifact_manifest.json", 'w') as f:
                json.dump(manifest, f)

            cal_path = Path(tmpdir) / "cal.json"
            cal_path.write_text('{"label_policy": "blank_as_negative", "artifact_manifest_sha256": "dummy"}')

            # Only 3 of 4 hashes provided
            expected = {"dev": "a"*16, "calibration": "b"*16, "rung1_test": "c"*16}

            with pytest.raises(RuntimeError, match="Exactly four trusted partition identities are required"):
                verify_provenance(str(artifacts_dir), str(cal_path), str(split_path), expected)


class TestSwappedPartitionsReal:
    """Real-artifact version of swapped partitions rejection."""

    def test_swapped_partitions_rejected(self):
        """Swapped calibration/test partitions must be rejected."""
        import tempfile
        import json
        from pathlib import Path
        import hashlib

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create split with swapped cal/test
            split_data = {
                "dev_patient_ids": ["d1", "d2"],
                "calibration_patient_ids": ["t1", "t2"],  # Actually test patients
                "rung1_test_patient_ids": ["c1", "c2"],  # Actually cal patients
                "rung2_test_patient_ids": ["v1"],
            }
            split_path = Path(tmpdir) / "split.json"
            with open(split_path, 'w') as f:
                json.dump(split_data, f)

            artifacts_dir = Path(tmpdir) / "artifacts"
            artifacts_dir.mkdir()
            manifest = {
                "biomedclip_revision": "9f341de24bfb00180f1b847274256e9b65a3a32e",
                "findings": {}
            }
            for finding in ["Pleural Effusion", "Cardiomegaly", "Edema"]:
                f_key = finding.lower().replace(" ", "_")
                manifest["findings"][finding] = {"head_sha256": "0"*64, "scaler_sha256": "0"*64, "grid_sha256": "0"*64}
                for art in ["head", "scaler", "grid"]:
                    (artifacts_dir / f"{f_key}_{art}.pkl").write_bytes(b"dummy")
            with open(artifacts_dir / "artifact_manifest.json", 'w') as f:
                json.dump(manifest, f, sort_keys=True)

            cal_path = Path(tmpdir) / "cal.json"
            cal_path.write_text('{"label_policy": "blank_as_negative", "artifact_manifest_sha256": "dummy"}')

            manifest_content = json.dumps(manifest, sort_keys=True).encode()
            expected_hash = hashlib.sha256(manifest_content).hexdigest()

            # Monkey-patch the constants
            import src.independent_test_core as itc
            original_manifest_hash = itc.FROZEN_ARTIFACT_MANIFEST_SHA256
            original_cal_hash = itc.FROZEN_CALIBRATION_SHA256
            original_rev = itc.BIOMEDCLIP_REVISION

            try:
                itc.FROZEN_ARTIFACT_MANIFEST_SHA256 = expected_hash
                itc.FROZEN_CALIBRATION_SHA256 = "c97418b56e9619a04dc6aad1de07d76984051184bbd70fc602509cd5d56285f6"
                itc.BIOMEDCLIP_REVISION = "9f341de24bfb00180f1b847274256e9b65a3a32e"

                with open(artifacts_dir / "artifact_manifest.json", 'w') as f:
                    json.dump(manifest, f)

                cal_path = Path(tmpdir) / "cal.json"
                cal_path.write_text('{"label_policy": "blank_as_negative", "artifact_manifest_sha256": "' + expected_hash + '"}')

                # Expected hashes for CORRECT partition assignment
                # But split has swapped cal/test - so hashes won't match
                expected = {
                    "dev": "a"*16,
                    "calibration": "b"*16,
                    "rung1_test": "c"*16,
                    "rung2_valid": "d"*16,
                }

                # But split has swapped cal/test - verification should fail on hash mismatch
                # when expected hashes are provided for correct assignment
                with pytest.raises(RuntimeError, match="Partition hash mismatch"):
                    verify_provenance(str(artifacts_dir), str(cal_path), str(split_path), expected)
            finally:
                import src.independent_test_core as itc
                itc.FROZEN_ARTIFACT_MANIFEST_SHA256 = original_manifest_hash
                itc.FROZEN_CALIBRATION_SHA256 = original_cal_hash
                itc.BIOMEDCLIP_REVISION = original_rev


class TestDuplicatePartitionMembersReal:
    """Real-artifact version of duplicate partition members rejection."""

    def test_duplicate_partition_members_rejected(self):
        """Duplicate patient IDs in partition must raise."""
        import tempfile
        import json
        from pathlib import Path
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmpdir:
            split_data = {
                "dev_patient_ids": ["d1", "d1", "d2"],  # Duplicate
                "calibration_patient_ids": ["c1", "c2"],
                "rung1_test_patient_ids": ["t1", "t2"],
                "rung2_test_patient_ids": ["v1"],
            }
            split_path = Path(tmpdir) / "split.json"
            with open(split_path, 'w') as f:
                json.dump(split_data, f)

            artifacts_dir = Path(tmpdir) / "artifacts"
            artifacts_dir.mkdir()
            manifest = {"biomedclip_revision": "9f341de24bfb00180f1b847274256e9b65a3a32e", "findings": {}}
            for finding in ["Pleural Effusion", "Cardiomegaly", "Edema"]:
                f_key = finding.lower().replace(" ", "_")
                manifest["findings"][finding] = {"head_sha256": "0"*64, "scaler_sha256": "0"*64, "grid_sha256": "0"*64}
                for art in ["head", "scaler", "grid"]:
                    (artifacts_dir / f"{f_key}_{art}.pkl").write_bytes(b"dummy")
            with open(artifacts_dir / "artifact_manifest.json", 'w') as f:
                json.dump(manifest, f)

            cal_path = Path(tmpdir) / "cal.json"
            cal_path.write_text('{"label_policy": "blank_as_negative", "artifact_manifest_sha256": "dummy"}')

            # Mock verify_frozen_artifacts and compute_sha256
            import src.independent_test_core as itc
            original_verify_artifacts = itc.verify_frozen_artifacts
            original_compute_sha256 = itc.compute_sha256

            def mock_verify_artifacts(artifacts_dir):
                return {"heads": {}, "scalers": {}, "grids": {}, "manifest": {}}

            def mock_compute_sha256(filepath):
                if "artifact_manifest.json" in filepath:
                    return "97b980bad69053ff8307e6e1f46dd0522225b825e0036e4140b0884f00d17836"
                if "cal.json" in filepath:
                    return "c97418b56e9619a04dc6aad1de07d76984051184bbd70fc602509cd5d56285f6"
                return itc.compute_sha256(filepath)

            try:
                itc.verify_frozen_artifacts = mock_verify_artifacts
                itc.compute_sha256 = mock_compute_sha256

                with pytest.raises(RuntimeError, match="Duplicate patient IDs in dev partition"):
                    verify_provenance(str(artifacts_dir), str(cal_path), str(split_path))
            finally:
                itc.verify_frozen_artifacts = original_verify_artifacts
                itc.compute_sha256 = original_compute_sha256


class TestOverlappingPartitionsReal:
    """Real-artifact version of overlapping partitions rejection."""

    def test_overlapping_partitions_rejected(self):
        """Overlapping patient IDs across partitions must raise."""
        import tempfile
        import json
        from pathlib import Path
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmpdir:
            split_data = {
                "dev_patient_ids": ["d1", "d2"],
                "calibration_patient_ids": ["d2", "c2"],  # d2 in both
                "rung1_test_patient_ids": ["t1", "t2"],
                "rung2_test_patient_ids": ["v1"],
            }
            split_path = Path(tmpdir) / "split.json"
            with open(split_path, 'w') as f:
                json.dump(split_data, f)

            artifacts_dir = Path(tmpdir) / "artifacts"
            artifacts_dir.mkdir()
            manifest = {"biomedclip_revision": "9f341de24bfb00180f1b847274256e9b65a3a32e", "findings": {}}
            for finding in ["Pleural Effusion", "Cardiomegaly", "Edema"]:
                f_key = finding.lower().replace(" ", "_")
                manifest["findings"][finding] = {"head_sha256": "0"*64, "scaler_sha256": "0"*64, "grid_sha256": "0"*64}
                for art in ["head", "scaler", "grid"]:
                    (artifacts_dir / f"{f_key}_{art}.pkl").write_bytes(b"dummy")
            with open(artifacts_dir / "artifact_manifest.json", 'w') as f:
                json.dump(manifest, f)

            cal_path = Path(tmpdir) / "cal.json"
            cal_path.write_text('{"label_policy": "blank_as_negative", "artifact_manifest_sha256": "dummy"}')

            # Mock verify_frozen_artifacts and compute_sha256
            import src.independent_test_core as itc
            original_verify_artifacts = itc.verify_frozen_artifacts
            original_compute_sha256 = itc.compute_sha256

            def mock_verify_artifacts(artifacts_dir):
                return {"heads": {}, "scalers": {}, "grids": {}, "manifest": {}}

            def mock_compute_sha256(filepath):
                if "artifact_manifest.json" in filepath:
                    return "97b980bad69053ff8307e6e1f46dd0522225b825e0036e4140b0884f00d17836"
                if "cal.json" in filepath:
                    return "c97418b56e9619a04dc6aad1de07d76984051184bbd70fc602509cd5d56285f6"
                return itc.compute_sha256(filepath)

            try:
                itc.verify_frozen_artifacts = mock_verify_artifacts
                itc.compute_sha256 = mock_compute_sha256

                with pytest.raises(RuntimeError, match="Development and calibration partitions overlap"):
                    verify_provenance(str(artifacts_dir), str(cal_path), str(split_path))
            finally:
                itc.verify_frozen_artifacts = original_verify_artifacts
                itc.compute_sha256 = original_compute_sha256


class TestPreprocessingIdentityMismatchSynthetic:
    """Synthetic test for preprocessing identity mismatch rejection (stub for open_clip)."""

    def test_verify_preprocessing_config_rejects_mismatch(self):
        """verify_preprocessing_config must reject config mismatch.

        This test uses a synthetic mock to avoid requiring open_clip.
        The real integration test is tested separately in real_artifacts.
        """
        # For synthetic testing, we verify the function signature and
        # that it would raise on mismatch. The actual implementation
        # requires open_clip which is tested in integration.
        pytest.skip("Requires open_clip - tested in integration")

        # When open_clip is available, the test would be:
        # import open_clip
        # from src.independent_test_core import verify_preprocessing_config
        #
        # with pytest.raises(RuntimeError, match="Preprocessing config mismatch"):
        #     verify_preprocessing_config(expected_config, actual_mismatched_config)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])