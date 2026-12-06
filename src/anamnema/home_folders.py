"""The service folders in the user's home that the installation brought into being.

The user units go in ``~/.config/systemd/user`` and systemd keeps the finishing timer's stamp in
``$XDG_DATA_HOME/systemd/timers``. On a fresh account neither exists, and the clean VM test of
0.3.0 found both left empty after the uninstall. The first install stage records which of them,
and of their parents, were missing; uninstall removes exactly those, deepest first, and only
while they are empty. A folder that was already there, or holds anything, stays.
"""

import json
import os
from pathlib import Path

from anamnema.private_files import PrivateFiles
from anamnema.setup_config import SetupError

RECORD_FOLDER = "home-folders"
RECORD_NAME = "record.json"
RECORD_BYTES = 16384


def timer_folder() -> Path:
    """Where systemd keeps a user timer's persistent stamp (systemd.timer(5))."""
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "systemd" / "timers"


def missing(targets: tuple[Path, ...]) -> list[Path]:
    """Each target and its parents up to the first that exists, inside the home only."""
    home = Path.home()
    found: list[Path] = []
    for target in targets:
        if not target.is_absolute() or ".." in target.parts:
            raise SetupError("home service folders must be absolute without traversal")
        path = target
        while not path.exists() and path != home and path.is_relative_to(home):
            if path not in found:
                found.append(path)
            path = path.parent
    return found


def record(state_root: Path, targets: tuple[Path, ...]) -> None:
    """Note the missing folders once, before anything creates them; a replay keeps the note."""
    files = PrivateFiles(0o700, 0o600, ".home-folders-")
    folder = state_root / RECORD_FOLDER
    path = folder / RECORD_NAME
    if path.exists():
        return
    # Its own private folder: the installer's state root itself need not be private.
    files.directory(folder)
    data = json.dumps([str(path) for path in missing(targets)])
    files.save(path, data.encode("utf-8"))


def remove_created(state_root: Path) -> list[str]:
    """Remove the recorded folders that are still empty, deepest first."""
    files = PrivateFiles(0o700, 0o600, ".home-folders-")
    try:
        raw = files.read(state_root / RECORD_FOLDER / RECORD_NAME, RECORD_BYTES)
    except FileNotFoundError:
        return []
    try:
        listed = [Path(item) for item in json.loads(raw.decode("utf-8"))]
    except (UnicodeError, ValueError, TypeError) as exc:
        raise SetupError("home folder record is invalid; nothing removed") from exc
    home = Path.home()
    removed: list[str] = []
    for folder in sorted(listed, key=lambda p: len(p.parts), reverse=True):
        if not folder.is_relative_to(home) or folder == home or folder.is_symlink():
            raise SetupError("home folder record names a path outside the home; nothing removed")
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
            removed.append(str(folder))
    return removed
