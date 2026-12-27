#!/usr/bin/env python3
"""
Offline-session environment configuration for MIMIC-CXR processing.

This script configures all relevant environment variables to point to a
user-supplied protected storage root. It validates the designated root and
fails safely if absent, inaccessible, or not the expected mount.

Does NOT assume Windows drive letters (R:) remain constant.
Does NOT hardcode any specific mount point.

Usage:
    # Source the output to configure current shell:
    eval "$(python scripts/configure_offline_session.py --protected-root /mnt/research --print-exports)"

    # Or generate a script file to source later:
    python scripts/configure_offline_session.py --protected-root /mnt/research --output-script offline_env.sh
    source offline_env.sh

    # Auto-detect VeraCrypt volume by label:
    eval "$(python scripts/configure_offline_session.py --auto-detect --print-exports)"
"""

import argparse
import os
import sys
import subprocess
import json
from pathlib import Path
import json as json_module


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


def validate_protected_root(root: Path, expected_label: str = None) -> tuple[bool, str]:
    """
    Validate that the protected root exists, is accessible, and optionally matches expected label.

    Returns:
        (is_valid, error_message)
    """
    if not root.exists():
        return False, f"Protected root does not exist: {root}"

    if not root.is_dir():
        return False, f"Protected root is not a directory: {root}"

    # Test write access
    try:
        test_file = root / ".offline_session_write_test"
        test_file.write_text("offline_session_test")
        test_file.unlink()
    except (OSError, PermissionError) as e:
        return False, f"Protected root not writable: {root} ({e})"

    # Check for expected label file if provided
    if expected_label:
        label_file = root / ".offline_storage_label"
        if not label_file.exists():
            return False, f"Expected label file not found: {label_file}. This does not appear to be the correct offline storage volume."
        try:
            actual_label = label_file.read_text().strip()
            if actual_label != expected_label:
                return False, f"Label mismatch: expected '{expected_label}', found '{actual_label}'"
        except (OSError, PermissionError) as e:
            return False, f"Cannot read label file: {label_file} ({e})"

    return True, "OK"


def build_environment_exports(protected_root: Path) -> dict[str, str]:
    """Build all environment variable exports for the offline session."""
    exports = {}

    # Core temporary directories
    tmp_dir = protected_root / "tmp"
    exports["TMPDIR"] = str(tmp_dir)
    exports["TMP"] = str(tmp_dir)
    exports["TEMP"] = str(tmp_dir)

    # XDG cache
    exports["XDG_CACHE_HOME"] = str(protected_root / "cache")

    # Hugging Face caches
    exports["HF_HOME"] = str(protected_root / "hf")
    exports["HF_HUB_CACHE"] = str(protected_root / "hf" / "hub")
    exports["HF_DATASETS_CACHE"] = str(protected_root / "hf" / "datasets")

    # PyTorch
    exports["TORCH_HOME"] = str(protected_root / "torch")

    # Matplotlib
    exports["MPLCONFIGDIR"] = str(protected_root / "mpl")

    # Python bytecode cache
    exports["PYTHONPYCACHEPREFIX"] = str(protected_root / "pycache")

    # Project-specific directories
    exports["NEGATION_CXR_PROTECTED_ROOT"] = str(protected_root)
    exports["NEGATION_CXR_IMAGES"] = str(protected_root / "images")
    exports["NEGATION_CXR_METADATA"] = str(protected_root / "metadata")
    exports["NEGATION_CXR_EMBEDDINGS"] = str(protected_root / "embeddings")
    exports["NEGATION_CXR_OUTPUTS"] = str(protected_root / "outputs")
    exports["NEGATION_CXR_LOGS"] = str(protected_root / "logs")
    exports["NEGATION_CXR_TMP"] = str(tmp_dir)

    return exports


def generate_exports_script(exports: dict[str, str]) -> str:
    """Generate a shell script with export statements."""
    lines = ["#!/bin/bash", "# Offline session environment configuration", "# Auto-generated by configure_offline_session.py", ""]
    for key, value in exports.items():
        # Escape for shell
        escaped = value.replace('"', '\\"')
        lines.append(f'export {key}="{escaped}"')
    lines.append("")
    lines.append("# Create directories")
    for key, value in exports.items():
        if key.endswith("_DIR") or key.endswith("_ROOT") or key in ("TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME", "HF_HOME", "TORCH_HOME", "MPLCONFIGDIR", "PYTHONPYCACHEPREFIX"):
            lines.append(f'mkdir -p "{value}"')
    lines.append("")
    lines.append("echo 'Offline session environment configured.'")
    lines.append("echo 'Protected root: $NEGATION_CXR_PROTECTED_ROOT'")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Configure offline session environment for MIMIC-CXR processing",
        add_help=True,
    )
    parser.add_argument(
        "--protected-root",
        type=str,
        default=None,
        help="Path to protected storage root (e.g., /mnt/research). Must be accessible and writable. Required unless --auto-detect is used.",
    )
    parser.add_argument(
        "--auto-detect",
        action="store_true",
        help="Auto-detect protected VeraCrypt volume by label (MED_NEGATION_MIMIC_v1)",
    )
    parser.add_argument(
        "--expected-label",
        type=str,
        default="MED_NEGATION_MIMIC_v1",
        help="Expected volume label (content of .offline_storage_label file) for additional validation",
    )
    parser.add_argument(
        "--print-exports",
        action="store_true",
        help="Print export statements to stdout (for eval \"$(...)\")",
    )
    parser.add_argument(
        "--output-script",
        type=str,
        default=None,
        help="Write export script to file (to source later)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output validation result and exports as JSON",
    )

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

    # Validate
    is_valid, error_msg = validate_protected_root(protected_root, args.expected_label)

    if not is_valid:
        if args.json:
            result = {"valid": False, "error": error_msg, "protected_root": str(protected_root)}
            print(json.dumps(result))
        else:
            print(f"VALIDATION FAILED: {error_msg}", file=sys.stderr)
        return 1

    # Build exports
    exports = build_environment_exports(protected_root)

    if args.json:
        result = {"valid": True, "protected_root": str(protected_root), "exports": exports}
        print(json.dumps(result))
        return 0

    if args.print_exports:
        for key, value in exports.items():
            print(f'export {key}="{value}"')
        return 0

    if args.output_script:
        script_content = generate_exports_script(exports)
        Path(args.output_script).write_text(script_content)
        print(f"Offline session script written: {args.output_script}")
        print(f"To use: source {args.output_script}")
        return 0

    # Default: print summary
    print(f"VALIDATION PASSED: {protected_root}")
    print("Environment variables to be set:")
    for key, value in exports.items():
        print(f"  {key}={value}")
    print()
    print("Usage:")
    print(f'  eval "$(python scripts/configure_offline_session.py --protected-root {protected_root} --print-exports)"')
    print(f'  python scripts/configure_offline_session.py --protected-root {protected_root} --output-script offline_env.sh && source offline_env.sh')
    print(f'  eval "$(python scripts/configure_offline_session.py --auto-detect --print-exports)"')
    return 0


if __name__ == "__main__":
    sys.exit(main())