"""Synthetic-only regression tests for partition provenance."""

import hashlib
import json

import pytest

import src.independent_test_core as core


PARTITIONS = {
    "dev": "dev_patient_ids",
    "calibration": "calibration_patient_ids",
    "rung1_test": "rung1_test_patient_ids",
    "rung2_valid": "rung2_test_patient_ids",
}


def combined_hash(split):
    ids = sorted(
        patient
        for key in PARTITIONS.values()
        for patient in split[key]
    )
    return hashlib.sha256(
        str(ids).encode()
    ).hexdigest()[:16]


def identities(split):
    return {
        name: core.partition_hash(split[key])
        for name, key in PARTITIONS.items()
    }


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    original = {
        "dev_patient_ids": ["D001", "D002"],
        "calibration_patient_ids": ["C001", "C002"],
        "rung1_test_patient_ids": ["T001", "T002"],
        "rung2_test_patient_ids": ["V001", "V002"],
    }

    trusted = identities(original)

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()

    calibration = tmp_path / "calibration.json"
    calibration.write_text("{}")

    # Isolate partition verification from unrelated
    # artifact verification. No real artifacts are loaded.
    monkeypatch.setattr(
        core, "verify_frozen_artifacts",
        lambda *args, **kwargs: {}
    )

    monkeypatch.setattr(
        core, "FROZEN_CALIBRATION_SHA256",
        core.compute_sha256(str(calibration))
    )

    def verify(
        split, expected, update_global_hash=False
    ):
        actual = combined_hash(split)

        monkeypatch.setattr(
            core, "FROZEN_SPLIT_HASH",
            actual if update_global_hash
            else combined_hash(original)
        )

        payload = dict(split)
        payload["split_hash"] = actual

        split_path = tmp_path / "split.json"
        split_path.write_text(json.dumps(payload))

        return core.verify_provenance(
            artifacts_dir=str(artifacts),
            calibration_path=str(calibration),
            split_path=str(split_path),
            expected_partition_hashes=expected,
        )

    return original, trusted, verify


def test_valid_partition_identities(fixture):
    split, trusted, verify = fixture
    result = verify(split, trusted)
    assert result["partition_hashes"] == trusted


def test_missing_trusted_identities(fixture):
    split, _, verify = fixture
    with pytest.raises(
        RuntimeError, match="Trusted expected partition hashes"
    ):
        verify(split, None)


def test_empty_trusted_identities(fixture):
    split, _, verify = fixture
    with pytest.raises(
        RuntimeError, match="Exactly four"
    ):
        verify(split, {})


def test_incomplete_trusted_identities(fixture):
    split, trusted, verify = fixture
    incomplete = dict(trusted)
    del incomplete["rung1_test"]

    with pytest.raises(
        RuntimeError, match="Exactly four"
    ):
        verify(split, incomplete)


def test_extra_partition_identity(fixture):
    split, trusted, verify = fixture
    invalid = dict(trusted)
    invalid["unexpected"] = "0" * 16

    with pytest.raises(
        RuntimeError, match="Exactly four"
    ):
        verify(split, invalid)


def test_malformed_partition_identity(fixture):
    split, trusted, verify = fixture
    invalid = dict(trusted)
    invalid["dev"] = "not-a-valid-hash"

    with pytest.raises(
        RuntimeError, match="Invalid trusted partition hash"
    ):
        verify(split, invalid)


def test_mismatched_partition_identity(fixture):
    split, trusted, verify = fixture
    invalid = dict(trusted)
    invalid["dev"] = "0" * 16

    with pytest.raises(
        RuntimeError, match="Partition hash mismatch"
    ):
        verify(split, invalid)


def test_swapped_partitions_rejected(fixture):
    split, trusted, verify = fixture
    swapped = dict(split)

    swapped["calibration_patient_ids"] = (
        split["rung1_test_patient_ids"]
    )
    swapped["rung1_test_patient_ids"] = (
        split["calibration_patient_ids"]
    )

    # Combined membership is unchanged.
    assert combined_hash(swapped) == combined_hash(split)

    with pytest.raises(
        RuntimeError, match="Partition hash mismatch"
    ):
        verify(swapped, trusted)


def test_duplicate_patient_rejected(fixture):
    split, _, verify = fixture
    duplicate = dict(split)

    duplicate["dev_patient_ids"] = [
        "D001", "D001"
    ]

    # Give the malformed fixture internally matching
    # hashes to exercise the actual duplicate check.
    with pytest.raises(
        RuntimeError, match="Duplicate patient IDs"
    ):
        verify(
            duplicate,
            identities(duplicate),
            update_global_hash=True
        )


def test_overlapping_partitions_rejected(fixture):
    split, _, verify = fixture
    overlap = dict(split)

    overlap["calibration_patient_ids"] = [
        "D001", "C002"
    ]

    # Exercise disjointness checking independently
    # of the hash checks.
    with pytest.raises(
        RuntimeError, match="(?i)overlap|disjoint"
    ):
        verify(
            overlap,
            identities(overlap),
            update_global_hash=True
        )
