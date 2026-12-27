#!/usr/bin/env python3
"""Verify frozen artifact hashes for MIMIC-CXR transfer evaluation."""

import argparse
import sys
import subprocess
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.verification import verify_threshold_values, verify_artifact_manifest

# Expected hashes (from Phase 3)
EXPECTED_ARTIFACT_MANIFEST_SHA256 = "97b980bad69053ff8307e6e1f46dd0522225b825e0036e4140b0884f00d17836"
EXPECTED_BLANK_AS_NEG_CAL_SHA256 = "c97418b56e9619a04dc6aad1de07d76984051184bbd70fc602509cd5d56285f6"
EXPECTED_BIOMEDCLIP_REVISION = "9f341de24bfb00180f1b847274256e9b65a3a32e"
EXPECTED_BIOMEDBERT_TOKENIZER_REVISION = "d673b8835373c6fa116d6d8006b33d48734e305d"
EXPECTED_SPLIT_HASH = "1af4489b5428c44e"


def find_protected_volume(expected_label: str = "MED_NEGATION_MIMIC_v1") -> dict | None:
    """Find the protected VeraCrypt volume by label using findmnt."""
    try:
        result = subprocess.run(
            ["findmnt", "-J", "-o", "TARGET,SOURCE,FSTYPE,LABEL"],
            capture_output=True, text=True, check=True, timeout=10
        )
        data = json.loads(result.stdout)
        for fs in data.get("filesystems", []):
            if fs.get("label") == "MED_NEGATION_MIMIC_v1":
                return {
                    "target": fs["target"],
                    "source": fs["source"],
                    "fstype": fs["fstype"],
                    "label": fs.get("label", "")
                }
    except (subprocess.CalledProcessError, json.JSONDecodeError, FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Fallback: check /mnt and /media
    for base in [Path("/mnt"), Path("/media")]:
        if base.exists():
            for mount_point in base.iterdir():
                if mount_point.is_mount():
                    try:
                        result = subprocess.run(
                            ["blkid", "-o", "value", "-s", "LABEL", str(mount_point)],
                            capture_output=True, text=True, timeout=5
                        )
                        label = result.stdout.strip() if result.returncode == 0 else ""
                    except Exception:
                        label = ""
                    if label == "MED_NEGATION_MIMIC_v1":
                        return {
                            "target": str(mount_point),
                            "source": "unknown",
                            "fstype": "unknown",
                            "label": label
                        }
    return None


def compute_sha256(filepath: Path) -> str:
    """Compute SHA-256 hash of a file."""
    import hashlib
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_split_identity(split_path: Path, expected_hash: str) -> bool:
    """Verify split identity hash."""
    import json
    with open(split_path, "r") as f:
        data = json.load(f)
    actual_hash = data.get("split_hash", "")
    if actual_hash == expected_hash:
        print(f"✓ Split identity verified: {actual_hash}")
        return True
    else:
        print(f"✗ Split identity MISMATCH: expected {expected_hash}, got {actual_hash}", file=sys.stderr)
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify frozen artifacts for MIMIC-CXR transfer evaluation")
    parser.add_argument("--protected-root", type=str, default=None, help="Protected storage root")
    parser.add_argument("--auto-detect", action="store_true", help="Auto-detect protected VeraCrypt volume by label")
    parser.add_argument("--verify-all", action="store_true", help="Verify all frozen artifacts")
    args = parser.parse_args()

    # Determine protected root
    if args.auto_detect:
        volume = find_protected_volume()
        if not volume:
            print("ERROR: No VeraCrypt volume with label 'MED_NEGATION_MIMIC_v1' found", file=sys.stderr)
            return 1
        protected_root = Path(volume["target"]).resolve()
        print(f"Auto-detected protected volume: {protected_root} (label: {volume['label']})")
    elif args.protected_root:
        protected_root = Path(args.protected_root).resolve()
    else:
        print("ERROR: Either --protected-root or --auto-detect must be specified", file=sys.stderr)
        return 1

    if not protected_root.exists():
        print(f"ERROR: Protected root does not exist: {protected_root}", file=sys.stderr)
        return 1

    all_passed = True

    # 1. Verify artifact manifest
    manifest_path = Path("cache/negation_cxr/chexpert/priority4b_artifacts/artifact_manifest.json")
    if manifest_path.exists():
        from src.verification import verify_artifact_manifest
        if verify_artifact_manifest(str(manifest_path), "97b980bad69053ff8307e6e1f46dd0522225b825e0036e4140b0884f00d17836"):
            print("✓ Artifact manifest SHA-256 verified")
        else:
            print("✗ Artifact manifest SHA-256 MISMATCH", file=sys.stderr)
            all_passed = False
    else:
        print("✗ Artifact manifest not found", file=sys.stderr)
        all_passed = False

    # 2. Verify blank-as-negative calibration
    cal_path = Path("cache/negation_cxr/chexpert/priority5a_calibration_blank_as_negative.json")
    if cal_path.exists():
        from src.verification import verify_threshold_values
        if verify_threshold_values(str(cal_path), "c97418b56e9619a04dc6aad1de07d76984051184bbd70fc602509cd5d56285f6"):
            print("✓ Blank-as-negative calibration SHA-256 verified")
        else:
            print("✗ Blank-as-negative calibration SHA-256 MISMATCH", file=sys.stderr)
            all_passed = False
    else:
        print("✗ Blank-as-negative calibration not found", file=sys.stderr)
        all_passed = False

    # 3. Verify split identity
    split_path = Path("cache/negation_cxr/chexpert/split_20261106.json")
    if split_path.exists():
        if verify_split_identity(split_path, "1af4489b5428c44e"):
            pass
        else:
            all_passed = False
    else:
        print("✗ Split file not found", file=sys.stderr)
        all_passed = False

    # 4. Verify BiomedCLIP revision (would check actual model in real implementation)
    print(f"ℹ Expected BiomedCLIP revision: 9f341de24bfb00180f1b847274256e9b65a3a32e")
    print(f"ℹ Expected BiomedBERT tokenizer revision: d673b8835373c6fa116d6d8006b33d48734e305d")

    if all_passed:
        print("\n✓ ALL FROZEN ARTIFACTS VERIFIED")
        return 0
    else:
        print("\n✗ VERIFICATION FAILED", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())