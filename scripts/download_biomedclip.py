#!/usr/bin/env python3
"""Download and verify BiomedCLIP checkpoint for reproducible Phase 3 execution.

This script downloads the exact frozen revision of BiomedCLIP and verifies
all required files are present. It does NOT run real medical images - it
only prepares the local snapshot for authorized cache extraction.
"""

import argparse
import json
import hashlib
import os
from pathlib import Path
from typing import Dict, List

from huggingface_hub import hf_hub_download, model_info, snapshot_download


# Frozen revision from prereg_amendment_2026-11-07_biomedclip_freeze.md
BIOMEDCLIP_REVISION = "9f341de24bfb00180f1b847274256e9b65a3a32e"
BIOMEDCLIP_REPO_ID = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"

# BiomedBERT tokenizer revision (pinned to revision at BiomedCLIP training time)
# BiomedCLIP revision: 9f341de24bfb00180f1b847274256e9b65a3a32e (2025-01-14)
# Tokenizer repo revision as of that date: d673b8835373c6fa116d6d8006b33d48734e305d (2023-11-06, unchanged since)
BIOMEDBERT_TOKENIZER_REVISION = "d673b8835373c6fa116d6d8006b33d48734e305d"
BIOMEDBERT_TOKENIZER_REPO_ID = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"

# Required files for BiomedCLIP (from HF Hub listing)
REQUIRED_FILES = [
    "open_clip_config.json",
    "open_clip_pytorch_model.bin",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "vocab.txt",
    "LICENSE.md",
    "README.md",
]

# Optional files (examples, etc.)
OPTIONAL_FILES = [
    "biomed-vlp-eval.svg",
    "biomed_clip_example.ipynb",
]


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 of a file."""
    hash_obj = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_obj.update(chunk)
    return hash_obj.hexdigest()


def verify_model_files(local_dir: Path) -> Dict:
    """Verify all required model files exist and are readable."""
    results = {
        "revision": BIOMEDCLIP_REVISION,
        "repo_id": BIOMEDCLIP_REPO_ID,
        "local_dir": str(local_dir),
        "files": {},
        "all_present": True,
        "all_readable": True,
    }

    for filename in REQUIRED_FILES:
        file_path = local_dir / filename
        if file_path.exists():
            try:
                sha256 = compute_file_sha256(file_path)
                size = file_path.stat().st_size
                results["files"][filename] = {
                    "present": True,
                    "size_bytes": size,
                    "sha256": sha256,
                }
            except Exception as e:
                results["files"][filename] = {
                    "present": True,
                    "error": f"Failed to read: {e}",
                }
                results["all_readable"] = False
        else:
            results["files"][filename] = {"present": False}
            results["all_present"] = False

    # Check optional files
    for filename in OPTIONAL_FILES:
        file_path = local_dir / filename
        if file_path.exists():
            try:
                sha256 = compute_file_sha256(file_path)
                size = file_path.stat().st_size
                results["files"][filename] = {
                    "present": True,
                    "size_bytes": size,
                    "sha256": sha256,
                    "optional": True,
                }
            except Exception as e:
                results["files"][filename] = {
                    "present": True,
                    "error": f"Failed to read: {e}",
                    "optional": True,
                }

    return results


def download_biomedclip(local_dir: Path, force: bool = False) -> Dict:
    """Download BiomedCLIP at the frozen revision using snapshot_download."""
    local_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading BiomedCLIP revision {BIOMEDCLIP_REVISION} to {local_dir}")
    print(f"Repository: {BIOMEDCLIP_REPO_ID}")

    # First, verify revision exists on HF Hub
    info = model_info(BIOMEDCLIP_REPO_ID, revision=BIOMEDCLIP_REVISION)
    print(f"Confirmed revision on HF Hub: {info.sha}")
    print(f"Last modified: {info.lastModified}")

    # Use snapshot_download to get all files at once with pinned revision
    # This is the recommended approach for OpenCLIP local-dir loading
    try:
        print("  Downloading snapshot...")
        snapshot_path = snapshot_download(
            repo_id=BIOMEDCLIP_REPO_ID,
            revision=BIOMEDCLIP_REVISION,
            local_dir=local_dir,
            local_dir_use_symlinks=False,
        )
        print(f"  Snapshot downloaded to: {snapshot_path}")
        downloaded = os.listdir(local_dir)
        print(f"  Files: {downloaded}")
    except Exception as e:
        print(f"    ERROR downloading snapshot: {e}")
        return {
            "revision": BIOMEDCLIP_REVISION,
            "repo_id": BIOMEDCLIP_REPO_ID,
            "downloaded": [],
            "local_dir": str(local_dir),
            "error": str(e),
        }

    # Also download tokenizer at pinned revision for reproducibility
    print(f"\nDownloading BiomedBERT tokenizer revision {BIOMEDBERT_TOKENIZER_REVISION}...")
    try:
        tokenizer_path = snapshot_download(
            repo_id=BIOMEDBERT_TOKENIZER_REPO_ID,
            revision=BIOMEDBERT_TOKENIZER_REVISION,
            local_dir=local_dir / "tokenizer",
            local_dir_use_symlinks=False,
        )
        print(f"  Tokenizer snapshot: {tokenizer_path}")
    except Exception as e:
        print(f"    WARNING: Could not download tokenizer snapshot: {e}")

    return {
        "revision": BIOMEDCLIP_REVISION,
        "repo_id": BIOMEDCLIP_REPO_ID,
        "downloaded": downloaded,
        "local_dir": str(local_dir),
        "snapshot_path": snapshot_path,
        "tokenizer_revision": BIOMEDBERT_TOKENIZER_REVISION,
        "tokenizer_repo_id": BIOMEDBERT_TOKENIZER_REPO_ID,
    }


def load_open_clip_config(local_dir: Path) -> Dict:
    """Load and verify the OpenCLIP config."""
    config_path = local_dir / "open_clip_config.json"
    with open(config_path) as f:
        config = json.load(f)

    # Verify key parameters match expectations
    expected = {
        "model_cfg.embed_dim": 512,
        "model_cfg.vision_cfg.timm_model_name": "vit_base_patch16_224",
        "model_cfg.text_cfg.hf_model_name": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract",
        "model_cfg.text_cfg.context_length": 256,
        "preprocess_cfg.mean": [0.48145466, 0.4578275, 0.40821073],
        "preprocess_cfg.std": [0.26862954, 0.26130258, 0.27577711],
    }

    def get_nested(d, key):
        for k in key.split("."):
            d = d[k]
        return d

    verification = {}
    for key, expected_val in expected.items():
        actual_val = get_nested(config, key)
        verification[key] = {
            "expected": expected_val,
            "actual": actual_val,
            "matches": actual_val == expected_val,
        }

    return {
        "config": config,
        "verification": verification,
        "all_match": all(v["matches"] for v in verification.values()),
    }


def main():
    parser = argparse.ArgumentParser(description="Download and verify BiomedCLIP checkpoint")
    parser.add_argument(
        "--local-dir",
        type=str,
        default="~/cache/negation_cxr/biomedclip_snapshot",
        help="Local directory for snapshot",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if files exist",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing download",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        help="Write verification results to JSON file",
    )
    args = parser.parse_args()

    local_dir = Path(args.local_dir).expanduser()

    if args.verify_only:
        print("Verifying existing BiomedCLIP snapshot...")
        results = verify_model_files(local_dir)
        config_check = load_open_clip_config(local_dir)
        results["config_verification"] = config_check
    else:
        print("Downloading BiomedCLIP snapshot...")
        download_result = download_biomedclip(local_dir, force=args.force)
        print("\nVerifying download...")
        results = verify_model_files(local_dir)
        config_check = load_open_clip_config(local_dir)
        results["config_verification"] = config_check
        results["download"] = download_result

    # Print summary
    print("\n" + "=" * 60)
    print("BIOMEDCLIP SNAPSHOT VERIFICATION")
    print("=" * 60)
    print(f"Revision: {results['revision']}")
    print(f"Local dir: {results['local_dir']}")
    print(f"All required files present: {results['all_present']}")
    print(f"All files readable: {results['all_readable']}")
    print(f"Config verification passed: {config_check['all_match']}")

    print("\nFile details:")
    for filename, info in results["files"].items():
        if info.get("present"):
            status = "OK" if not info.get("error") else "FAIL"
            size_mb = info.get("size_bytes", 0) / (1024 * 1024)
            opt = " (optional)" if info.get("optional") else ""
            print(f"  {status} {filename}: {size_mb:.2f} MB{opt}")
        else:
            print(f"  FAIL {filename}: MISSING")

    print("\nConfig verification:")
    for key, check in config_check["verification"].items():
        status = "OK" if check["matches"] else "FAIL"
        print(f"  {status} {key}: expected={check['expected']}, actual={check['actual']}")

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults written to {args.output_json}")

    # Exit code
    if results["all_present"] and results["all_readable"] and config_check["all_match"]:
        print("\nOK ALL CHECKS PASSED")
        return 0
    else:
        print("\nFAIL SOME CHECKS FAILED")
        return 1


if __name__ == "__main__":
    exit(main())