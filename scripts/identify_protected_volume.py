#!/usr/bin/env python3
"""
Identify and validate the protected VeraCrypt volume on Windows/WSL.

This script locates the VeraCrypt volume by label, validates it,
and returns the WSL mount path. It fails closed if the volume
is not found, not mounted, or fails validation.

Usage:
    python scripts/identify_protected_volume.py --expected-label MED_NEGATION_MIMIC_v1
    python scripts/identify_protected_volume.py --json
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path
import shutil


def find_veracrypt_mounts() -> list[dict]:
    """Find all mounted VeraCrypt volumes using mount/findmnt."""
    mounts = []

    # Use findmnt for reliable mount information
    try:
        result = subprocess.run(
            ["findmnt", "-J", "-o", "TARGET,SOURCE,FSTYPE,LABEL"],
            capture_output=True, text=True, check=True
        )
        data = json.loads(result.stdout)
        for fs in data.get("filesystems", []):
            if fs.get("fstype") in ("ntfs", "exfat", "vfat", "ext4", "exfat"):
                mounts.append({
                    "target": fs["target"],
                    "source": fs["source"],
                    "fstype": fs["fstype"],
                    "label": fs.get("label", "")
                })
    except (subprocess.CalledProcessError, json.JSONDecodeError, FileNotFoundError):
        pass

    # Fallback: check /mnt and /media for mounted volumes
    for base in [Path("/mnt"), Path("/media")]:
        if base.exists():
            for mount_point in base.iterdir():
                if mount_point.is_mount():
                    try:
                        # Try to get label via blkid
                        result = subprocess.run(
                            ["blkid", "-o", "value", "-s", "LABEL", str(mount_point)],
                            capture_output=True, text=True, timeout=5
                        )
                        label = result.stdout.strip() if result.returncode == 0 else ""
                    except Exception:
                        label = ""

                    mounts.append({
                        "target": str(mount_point),
                        "source": "unknown",
                        "fstype": "unknown",
                        "label": label
                    })

    return mounts


def find_protected_volume(expected_label: str) -> dict | None:
    """Find the protected volume by label."""
    mounts = find_veracrypt_mounts()
    for mount in mounts:
        if mount.get("label") == expected_label:
            return mount
    return None


def validate_protected_volume(mount: dict, expected_label: str) -> tuple[bool, str]:
    """Validate the protected volume mount."""
    mount_path = Path(mount["target"])

    # Check it's a valid mount point
    if not mount_path.is_mount():
        return False, f"Path is not a mount point: {mount_path}"

    # Check label matches
    if mount.get("label") != expected_label:
        return False, f"Label mismatch: expected '{expected_label}', got '{mount.get('label')}'"

    # Test write access
    try:
        test_file = mount_path / ".protected_volume_test"
        test_file.write_text("protected_volume_test")
        test_file.unlink()
    except (OSError, PermissionError) as e:
        return False, f"Volume not writable: {mount_path} ({e})"

    # Check available space (at least 20 GB)
    try:
        stat = shutil.disk_usage(mount_path)
        free_gb = stat.free / (1024**3)
        if free_gb < 20:
            return False, f"Insufficient free space: {free_gb:.1f} GB (need ≥20 GB)"
    except Exception as e:
        return False, f"Could not check disk space: {e}"

    return True, "OK"


def main() -> int:
    import shutil
    parser = argparse.ArgumentParser(
        description="Identify and validate the protected VeraCrypt volume",
        add_help=True,
    )
    parser.add_argument(
        "--expected-label",
        type=str,
        default="MED_NEGATION_MIMIC_v1",
        help="Expected volume label (default: MED_NEGATION_MIMIC_v1)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output result as JSON",
    )
    parser.add_argument(
        "--print-path",
        action="store_true",
        help="Print only the mount path if found",
    )

    args = parser.parse_args()

    protected_volume = find_protected_volume(args.expected_label)

    if not protected_volume:
        if args.json:
            result = {"found": False, "error": f"No volume with label '{args.expected_label}' found"}
            print(json.dumps(result))
        else:
            print(f"ERROR: No volume with label '{args.expected_label}' found", file=sys.stderr)
        return 1

    is_valid, error = validate_protected_volume(protected_volume, args.expected_label)

    if not args.json:
        if protected_volume:
            print(f"Found protected volume: {protected_volume['target']} (label: {protected_volume['label']})")

    if not validate_protected_volume(protected_volume, args.expected_label)[0]:
        if args.json:
            result = {"found": True, "valid": False, "mount": protected_volume, "error": validate_protected_volume(protected_volume, args.expected_label)[1]}
            print(json.dumps(result))
        else:
            print(f"ERROR: Volume validation failed: {validate_protected_volume(protected_volume, args.expected_label)[1]}", file=sys.stderr)
        return 1

    if args.json:
        result = {"found": True, "valid": True, "mount": protected_volume}
        print(json.dumps(result))
    elif args.print_path:
        print(protected_volume["target"])
    else:
        print(f"SUCCESS: Protected volume validated at {protected_volume['target']}")

    return 0


if __name__ == "__main__":
    import shutil
    sys.exit(main())