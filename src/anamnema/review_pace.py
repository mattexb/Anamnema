"""The pace of the turn-end reviews, counted in turns and never by the clock.

Ported from the source project review_pace.py (7b8d1c9, alignment feature 3, 2026-11-28), unchanged but
for the explicit types Anamnema's checker asks.

Review pace is counted in turns, not in time. The suspect batch used to rest 30 minutes and a
verdict to hold 30
days; the concept and entity questions came at any turn end. Now one review stop comes every
``hooks.review_every_turns`` turns of a session and holds all of them, and a verdict holds for
``hooks.review_verdict_turns`` turns of the synth. The numbers come from the windows processed
so far: 261 windows, 36 turns each on average, 25 in the middle one, so one stop in a typical
window. A memory line called stale is still settled at once (``stalecheck``).

Two counts. A session counts its own turns since its last review stop (``HookState``). The
synth counts every turn of every session in one file, which is the clock a verdict is held by:
``verdicts`` records, for each note judged, the count at that moment.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

TURNS_FILE = "review-turns.json"
LOCK_FILE = "review-turns.lock"
TURNS = "turns"
VERDICTS = "verdicts"


def _read(folder: Path) -> dict[str, object]:
    try:
        raw = json.loads((folder / TURNS_FILE).read_text(encoding="utf-8"))
    except OSError, ValueError:
        return {}
    return cast(dict[str, object], raw) if isinstance(raw, dict) else {}


def _write(folder: Path, record: dict[str, object]) -> None:
    """Atomically: a crash leaves the old count or the new one, never half a file."""
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=folder, delete=False, suffix=".tmp"
    ) as handle:
        json.dump(record, handle)
    Path(handle.name).replace(folder / TURNS_FILE)


def turns(folder: Path) -> int:
    """The synth's turns counted so far, every session together."""
    count = _read(folder).get(TURNS)
    return count if isinstance(count, int) else 0


def verdicts(folder: Path) -> dict[str, int]:
    """For each note judged since the count began: the synth's turn count at its last verdict."""
    found = _read(folder).get(VERDICTS)
    if not isinstance(found, dict):
        return {}
    items = cast(dict[object, object], found).items()
    return {str(note): turn for note, turn in items if isinstance(turn, int)}


@contextmanager
def _locked(folder: Path) -> Generator[None]:
    """Hold the record for one read-and-write. Every session's turn end and every check write
    the whole record they read, so two at once lost one of the writes: a verdict dropped, its
    note unheld, and the doubt it answered back again (161 of 300 verdicts
    kept under a stress run). The lock is a file of its own, since the record is replaced.
    """
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / LOCK_FILE).open("w", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def count_turn(folder: Path) -> int:
    """One more turn of the synth; the new count."""
    with _locked(folder):
        record = _read(folder)
        count = turns(folder) + 1
        _write(folder, {**record, TURNS: count})
    return count


def record_verdict(folder: Path, note: str) -> None:
    """A check or a fit verdict was just recorded on this note: remember at which turn."""
    with _locked(folder):
        record = _read(folder)
        _write(folder, {**record, VERDICTS: {**verdicts(folder), note: turns(folder)}})


def due(since_last: int, every: int) -> bool:
    """Whether a session that has had ``since_last`` turns since its last review stop is owed
    one now.
    """
    return since_last >= every


def held(note: str, known: dict[str, int], now: int, hold: int) -> bool:
    """Whether a verdict on this note is recent enough, in turns, to answer a new doubt a
    briefing review raises about it. A note with no verdict on record holds nothing.
    """
    return note in known and now - known[note] <= hold


def new_page(folder: Path, name: str, key: list[str], text: str) -> Path | None:
    """Write ``<name>.md`` in ``folder`` and return it, unless this same ``key`` set was shown
    last time; a review is pointed at once per new set, never again for the same one."""
    digest = hashlib.sha256(json.dumps(key).encode("utf-8")).hexdigest()
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    seen = folder / f"{name}.seen"
    if seen.exists() and seen.read_text(encoding="utf-8").strip() == digest:
        return None
    page = folder / f"{name}.md"
    page.write_text(text, encoding="utf-8")
    seen.write_text(digest, encoding="utf-8")
    return page
