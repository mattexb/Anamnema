"""Which notes the prompt brought with which owner message: the log the turn end judges use from.

Ported from the source project (7b8d1c9, alignment feature 13, 2026-11-28): the delivery rows of
``loop.py`` and ``usefulness.turn_notes``. One line per delivery, with its channel, the owner's
message and context window it came at, and the notes. The window keeps a compaction's message 6
apart from the next window's message 6, so a note is never judged against an answer that had
nothing to do with it (the source project, 2026-11-11). Store-free, for the hooks.
"""

import json
import os
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

PROMPT_CHANNEL = "prompt"
ACTION_CHANNEL = "action"
RESULT_CHANNEL = "result"
BRIEFING_CHANNEL = "briefing"


def delivery_path(state_path: Path) -> Path:
    """The session's delivery log, beside its hook state."""
    return state_path.with_name(state_path.name.removesuffix(".recall.json") + ".deliveries.jsonl")


def record_delivery(
    state_path: Path,
    channel: str,
    turn: tuple[int, int],
    notes: Sequence[str],
    faded: Sequence[str] = (),
    **extra: Any,
) -> None:
    """Append one delivery, naming the notes left out as faded (the source project ``_deliver``: the log
    is how the fading level is checked, so a row is written when faded notes are its only
    content); nothing when there is neither. The log is private, as the other session files."""
    if not notes and not faded and not any(extra.values()):
        return
    message, window = turn
    row = {
        "channel": channel,
        "message": message,
        "window": window,
        "notes": list(notes),
        "faded": list(faded),
        **{key: value for key, value in extra.items() if value},
        "at": datetime.now(UTC).isoformat(),
    }
    path = delivery_path(state_path)
    descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _prompt_row(line: str, message: int, window: int) -> dict[str, Any] | None:
    """The log row of this prompt message and window, None for any other or unreadable line."""
    try:
        found = json.loads(line)
    except ValueError:
        return None
    if not isinstance(found, dict):
        return None
    row = cast(dict[str, Any], found)
    if row.get("channel") != PROMPT_CHANNEL or row.get("message") != message:
        return None
    if row.get("window") != window:
        return None
    return row


def turn_notes(state_path: Path, message: int, window: int) -> list[str]:
    """The notes the prompt delivered with this message of this window."""
    path = delivery_path(state_path)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    notes: list[str] = []
    for line in lines:
        row = _prompt_row(line, message, window)
        for note in cast(list[object], row.get("notes") or []) if row else []:
            if str(note) not in notes:
                notes.append(str(note))
    return notes
