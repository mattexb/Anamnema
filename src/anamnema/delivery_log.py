"""Which notes the prompt brought with which owner message: the log the turn end judges use from.

One line per delivery, with its channel, the owner's message and context window it came at, and the
notes. The window keeps a compaction's message 6 apart from the next window's message 6, so a note
is never judged against an answer that had nothing to do with it. Store-free, for the hooks."""

import json
import os
from collections.abc import Sequence
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

PROMPT_CHANNEL = "prompt"
ACTION_CHANNEL = "action"
RESULT_CHANNEL = "result"
BRIEFING_CHANNEL = "briefing"
# The hook run in this process, when one counts what it delivers (delivery_receipt): each row it
# writes carries the run's id and each card it brings is named in its list, so two runs of one
# session that overlap never count each other's work.
RUN: ContextVar[str | None] = ContextVar("anamnema_delivery_run", default=None)
RUN_CARDS: ContextVar[list[str] | None] = ContextVar("anamnema_delivery_run_cards", default=None)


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
    """Append one delivery, naming the notes left out as faded; nothing when there is neither. The
    log is private, as the other session files."""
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
        **({"run": run} if (run := RUN.get()) else {}),
        "at": datetime.now(UTC).isoformat(),
    }
    path = delivery_path(state_path)
    descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def logged(path: Path) -> list[dict[str, Any]]:
    """A JSON-lines log's rows, oldest first; a line that is not a row is skipped, and a log
    that cannot be read has none."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    rows: list[dict[str, Any]] = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(cast(dict[str, Any], row))
    return rows


def row_ids(row: dict[str, Any], key: str) -> list[str]:
    """The ids a row lists under ``key``; anything but a list is none."""
    value = row.get(key)
    return [str(i) for i in cast(list[object], value)] if isinstance(value, list) else []


def turn_notes(state_path: Path, message: int, window: int) -> list[str]:
    """The notes the prompt delivered with this message of this window."""
    notes: list[str] = []
    for row in logged(delivery_path(state_path)):
        if (row.get("channel"), row.get("message"), row.get("window")) != (
            PROMPT_CHANNEL,
            message,
            window,
        ):
            continue
        notes += [note for note in row_ids(row, "notes") if note not in notes]
    return notes
