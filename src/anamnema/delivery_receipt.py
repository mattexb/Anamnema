"""The receipt a hook shows under the message or action that triggered it: what the memory put
before the assistant in that one hook run, by kind and count, never the content.

It is counted from what the run itself recorded, not from the text it returns: the delivery-log
rows it wrote (notes, lessons, briefings), each tagged with the run's id, and the entity cards it
added to the session, named in the run's own list. Another hook of the same session running at
the same time writes to the same log and card record; its work carries its own run, so neither
counts the other's. A note
or card already brought earlier in the session is never brought again, so it is never counted
again. A run that brought nothing shows nothing, and a failed one keeps its own notice: a receipt
never stands for a recall that did not happen. Store-free, for the hooks.

A client may not show what a hook says before a tool runs (Claude Code drops a pre-tool message
on an allowed call): the lessons' receipt is then held for that call, by its id, and the hook
after the tool shows it under the same call.
"""

import json
import os
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from anamnema.delivery_log import (
    BRIEFING_CHANNEL,
    RUN,
    RUN_CARDS,
    delivery_path,
    logged,
    row_ids,
)
from anamnema.file_lock import posix_lock

OPENING = "memory: brought "
SEPARATOR = ", "
# The receipt is drawn in yellow (ANSI SGR 33) so it stands apart from the client's grey hook
# lines.
YELLOW = "\x1b[33m"
RESET = "\x1b[0m"
HELD_SUFFIX = ".receipts.json"
# Receipts held for calls whose after-hook never came (an interrupted tool) are dropped oldest
# first past this many.
HELD_KEPT = 32


@dataclass(frozen=True)
class Mark:
    """One hook run: the id its delivery rows carry and the cards it brings, as they come."""

    run: str = ""
    cards: list[str] = field(default_factory=list[str])


@dataclass(frozen=True)
class Delivered:
    """What one run brought: counts by kind, and the other context parts it added by name."""

    notes: int = 0
    lessons: int = 0
    cards: int = 0
    briefings: int = 0
    other: tuple[tuple[str, int], ...] = ()


def mark(path: Path | None) -> Mark:
    """Start counting this process's hook run: from now its rows and cards are its own. The
    ``path`` is the session state the run will write beside (None: nothing will be logged)."""
    del path  # the run is the process's, whatever session state it writes
    run = Mark(uuid.uuid4().hex)
    RUN.set(run.run)
    RUN_CARDS.set(run.cards)
    return run


def since(path: Path | None, before: Mark, other: dict[str, int] | None = None) -> Delivered:
    """What the run ``before`` recorded, with the ``other`` parts it added (a kind and how
    many). A briefing row's notes travel inside the briefing and count as the briefing."""
    parts = tuple((kind, count) for kind, count in (other or {}).items() if count > 0)
    if path is None:
        return Delivered(cards=len(before.cards), other=parts)
    rows = [r for r in logged(delivery_path(path)) if before.run and r.get("run") == before.run]
    return Delivered(
        notes=sum(len(row_ids(r, "notes")) for r in rows if r.get("channel") != BRIEFING_CHANNEL),
        lessons=sum(len(row_ids(r, "lessons")) for r in rows),
        cards=len(before.cards),
        briefings=sum(1 for r in rows if r.get("briefing")),
        other=parts,
    )


def _count(number: int, word: str) -> str:
    return f"{number} {word}{'' if number == 1 else 's'}"


def receipt(delivered: Delivered) -> str | None:
    """The line under the triggering message, or None when the run brought nothing."""
    counted = (
        (delivered.notes, "note"),
        (delivered.lessons, "lesson"),
        (delivered.cards, "card"),
        (delivered.briefings, "briefing"),
        *((count, kind) for kind, count in delivered.other),
    )
    parts = [_count(number, word) for number, word in counted if number > 0]
    return paint(OPENING + SEPARATOR.join(parts)) if parts else None


def paint(text: str) -> str:
    """``text`` in the receipt's colour, reset at its end."""
    return YELLOW + text + RESET


@contextmanager
def _held(path: Path, create: bool) -> Generator[dict[str, str]]:
    """The session's held receipts by call id, read and written back under a lock; private.
    Without ``create`` a session that never held one has no file, and none is made."""
    held_path = path.with_name(path.name.removesuffix(".recall.json") + HELD_SUFFIX)
    fcntl = posix_lock("holding a delivery receipt")
    descriptor = os.open(held_path, os.O_RDWR | (os.O_CREAT if create else 0), 0o600)
    with os.fdopen(descriptor, "r+", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            found: object = json.loads(handle.read() or "{}")
        except ValueError:
            found = {}
        held = cast(dict[str, str], found) if isinstance(found, dict) else {}
        yield held
        kept = dict(list(held.items())[-HELD_KEPT:])
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps(kept))


def hold(path: Path | None, call: str, line: str | None) -> bool:
    """Keep ``line`` for the hook after the tool call ``call``; whether it was kept (it is not
    without a session state, a call id or a line)."""
    if path is None or not call or line is None:
        return False
    try:
        with _held(path, True) as held:
            held[call] = line
    except OSError:
        return False
    return True


def release(path: Path | None, call: str) -> str | None:
    """The receipt held for the tool call ``call``, taken so it is shown once; None if none."""
    if path is None or not call:
        return None
    try:
        with _held(path, False) as held:
            return held.pop(call, None)
    except OSError:
        return None


def with_receipt(answer: dict[str, object], line: str | None) -> dict[str, object]:
    """The hook's answer with the receipt as its visible message; a message already there (a
    failure notice) is kept and the receipt follows it on its own line."""
    if line is None:
        return answer
    told = answer.get("systemMessage")
    return {**answer, "systemMessage": f"{told}\n{line}" if told else line}
