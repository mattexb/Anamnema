"""The client's own journal of transcript submission: what it planned and did on this machine.

One JSON file per scope (an instance and the work it names: a session, a window, a run), under
the user's state folder, written whole through a temporary file and renamed, under a file lock,
so two runs at once and a crash mid-write never leave half a file. It holds identities, digests
and states, never a credential or transcript text. It records local progress; it never proves
that the memory service stored anything: the service's own receipts do.
"""

import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from pydantic import JsonValue

from anamnema.archive_models import digest
from anamnema.file_lock import exclusive
from anamnema.setup_config import SetupError

Entry = dict[str, Any]


def journal_root(given: Path | None) -> Path:
    """The journal folder: the one given, else ``anamnema/journal`` under the user's state
    home (XDG)."""
    if given is not None:
        return given
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / "anamnema" / "journal"


class LocalJournal:
    """Scoped entries, each changed only under its own lock."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def update(
        self, instance: str, scope: list[JsonValue], change: Callable[[Entry], Entry]
    ) -> Entry:
        """Read the scope's entry (empty when none), change it, and write it back whole."""
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        folder = self.root / digest(instance)[:32]
        folder.mkdir(exist_ok=True, mode=0o700)
        path = folder / f"{digest(scope)[:32]}.json"
        with exclusive(folder / f"{path.stem}.lock", "the submission journal"):
            entry = _read(path)
            changed = change(dict(entry))
            if changed != entry:
                _write(path, changed)
            return changed


def _read(path: Path) -> Entry:
    try:
        found: object = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise SetupError(f"submission journal {path.name} cannot be read") from exc
    if not isinstance(found, dict):
        raise SetupError(f"submission journal {path.name} is not an object")
    return dict(cast(Entry, found))


def _write(path: Path, entry: Entry) -> None:
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(entry, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
