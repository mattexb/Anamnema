"""`anamnema uninstall`: a plan by default, removal only with an explicit --apply."""

import argparse
from pathlib import Path
from typing import Any

from anamnema.installation import prepared
from anamnema.setup_config import SetupError
from anamnema.uninstallation import (
    NativeUninstaller,
    finish_folders,
    manifest_path,
    read_manifest,
)


def add_uninstall(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--profile", type=Path, required=True, help="the installation JSON the install used"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--apply", action="store_true", help="remove everything listed, memory data included"
    )
    mode.add_argument("--dry-run", action="store_true")


def run_uninstall(args: argparse.Namespace) -> dict[str, Any]:
    if not args.profile.is_absolute():
        raise SetupError("uninstall requires the absolute --profile the install used")
    # An uninstall stopped while deleting folders may have taken the profile or any file it
    # names with it; its recovery file says what is left, and it is read before any of them.
    path = manifest_path()
    manifest = read_manifest(path)
    if manifest is not None and manifest.profile == args.profile:
        if not args.apply:
            folders = [str(folder) for folder in manifest.folders]
            return {"mode": "dry-run", "resumes": str(path), "folders": folders}
        removed = finish_folders(manifest, path)
        return {"mode": "apply", "resumed": True, "folders_removed": removed, "complete": True}
    installer, renames = prepared(args.profile, apply=args.apply)
    uninstaller = NativeUninstaller(installer)
    if not args.apply:
        return {**uninstaller.plan(), "renames": renames}
    return {**uninstaller.apply(), "renamed": renames}
