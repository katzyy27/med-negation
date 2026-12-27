"""Verification utilities for frozen artifacts.

These utilities are for HUMAN USE ONLY to verify frozen calibration and
artifact manifests against expected SHA-256 hashes.

They are NOT used by the synthetic evaluation engine or CLI.
"""

import hashlib
import json
from typing import Tuple, Dict


def verify_threshold_values(
    calibration_json_path: str,
    expected_sha256: str,
) -> Tuple[bool, Dict[str, float], str]:
    """
    Verify frozen calibration JSON against expected SHA-256.

    Returns:
        (verified, thresholds_dict, actual_sha256)
    """
    with open(calibration_json_path, 'rb') as f:
        content = f.read()

    actual_sha256 = hashlib.sha256(content).hexdigest()
    verified = actual_sha256 == expected_sha256

    data = json.loads(content)
    thresholds = {}
    for finding, finding_data in data.get("findings", {}).items():
        thresholds[finding] = finding_data.get("selected_threshold")

    return verified, thresholds, actual_sha256


def verify_artifact_manifest(
    manifest_path: str,
    expected_sha256: str,
) -> Tuple[bool, str]:
    """Verify frozen artifact manifest against expected SHA-256."""
    with open(manifest_path, 'rb') as f:
        content = f.read()

    actual_sha256 = hashlib.sha256(content).hexdigest()
    verified = actual_sha256 == expected_sha256

    return verified, actual_sha256


if __name__ == "__main__":
    print("Verification utilities module - for human use only")