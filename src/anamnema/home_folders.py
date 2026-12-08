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


def inside_home(path: Path) -> bool:
    """Strictly under the home, lexically and in fact: no symbolic link on the way from the
    home to it, and the nearest existing ancestor resolves inside the real home (Elian's
    review of e911326, finding 4: a symlinked XDG_DATA_HOME led outside)."""
    home = Path.home()
    if path == home or not path.is_relative_to(home) or home.is_symlink():
        return False
    step = home
    for part in path.relative_to(home).parts:
        step = step / part
        if step.is_symlink():
            return False
    existing = next(p for p in (path, *path.parents) if p.exists())
    return existing.resolve().is_relative_to(home.resolve())


def missing(targets: tuple[Path, ...]) -> list[Path]:
    """Each target and its parents up to the first that exists, inside the home only; a target
    reached through a symbolic link is not recorded, so nothing outside is ever removed."""
    home = Path.home()
    found: list[Path] = []
    for target in targets:
        if not target.is_absolute() or ".." in target.parts:
            raise SetupError("home service folders must be absolute without traversal")
        if not inside_home(target):
            continue
        path = target
        while not path.exists() and path != home:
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
    ordered = sorted(listed, key=lambda p: len(p.parts), reverse=True)
    # Every candidate is checked before the first removal: an ancestor may have changed since.
    if any(".." in folder.parts or not inside_home(folder) for folder in ordered):
        raise SetupError("home folder record names a path outside the home; nothing removed")
    removed: list[str] = []
    for folder in ordered:
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
            removed.append(str(folder))
    return removed
