"""One line in the owner's chat at the end of a turn: what the memory put before the assistant.

Ported from the source project (7b8d1c9, alignment feature 14, 2026-11-28): ``turn_line.py``. It makes
the memory's work visible to the owner at each turn, who otherwise cannot see it. The line is
counted from what the hooks already record and printed by the Stop hook as its
``systemMessage``: it costs the assistant no tokens and it cannot forget it or word it. A turn
in which the memory sent nothing prints nothing.

Counted since the line before: the rows of the session's delivery log (notes, lessons,
briefings, what the budget held back and what faded), the entity cards brought, the characters
added to the session's budget, the prompt searches still waiting for an answer, and the
compaction rebuilds that started or ended. Store-free, for the hooks.
"""

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from anamnema.archive_models import digest
from anamnema.delivery_log import BRIEFING_CHANNEL, delivery_path
from anamnema.hook_session import SessionState, load_session, record_session

OMITTED = "omitted_for_budget"
FADED = "faded"
OPENING = "memory: "
SEPARATOR = " · "


@dataclass(frozen=True)
class Turn:
    """What the memory did since the last line."""

    notes: int = 0
    lessons: int = 0
    briefings: tuple[str, ...] = ()
    cards: tuple[str, ...] = ()
    held_back: int = 0
    faded: int = 0
    waiting: int = 0
    turn_tokens: int = 0
    window_tokens: int = 0
    budget_tokens: int = 0
    background: tuple[str, ...] = ()

    def empty(self) -> bool:
        """Nothing sent, held back, faded, waiting or in the background."""
        sent = self.notes or self.lessons or self.briefings or self.cards
        return not (sent or self.held_back or self.faded or self.waiting or self.background)


def logged(path: Path) -> list[dict[str, Any]]:
    """The delivery log's rows, oldest first; a line that is not a row is skipped."""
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


def _ids(row: dict[str, Any], key: str) -> list[str]:
    value = row.get(key)
    return [str(i) for i in cast(list[object], value)] if isinstance(value, list) else []


def take(state: SessionState, path: Path, budget: tuple[int, int]) -> tuple[Turn, dict[str, Any]]:
    """What happened since the last line, and the state's marks moved to now. A mark ahead of
    what it measures means a compaction emptied it: counting starts again from nothing.
    ``budget`` is the session's budget in characters and the characters per token."""
    characters, per_token = budget
    rows = logged(delivery_path(path))
    told = state.line_rows if state.line_rows <= len(rows) else 0
    new = rows[told:]
    cards_told = state.line_cards if state.line_cards <= len(state.entity_cards) else 0
    spent = state.line_injected if state.line_injected <= state.injected else 0
    notes = [i for row in new if row.get("channel") != BRIEFING_CHANNEL for i in _ids(row, "notes")]
    turn = Turn(
        notes=len(notes),
        lessons=sum(len(_ids(row, "lessons")) for row in new),
        briefings=tuple(str(row["briefing"]) for row in new if row.get("briefing")),
        cards=tuple(state.entity_cards[cards_told:]),
        held_back=sum(len(_ids(row, OMITTED)) for row in new),
        faded=sum(len(_ids(row, FADED)) for row in new),
        waiting=len(state.missed),
        turn_tokens=round((state.injected - spent) / per_token),
        window_tokens=round(state.injected / per_token),
        budget_tokens=round(characters / per_token),
    )
    marks = {
        "line_rows": len(rows),
        "line_cards": len(state.entity_cards),
        "line_injected": state.injected,
    }
    return turn, marks


def rebuild_marks(state_directory: Path | None, instance: str, session: str) -> dict[str, str]:
    """Each compaction rebuild of the session in its present state, by key."""
    if state_directory is None:
        return {}
    marks: dict[str, str] = {}
    prefix = digest([instance, session])
    folder = state_directory / "rebuilds"
    for path in sorted(folder.glob(f"{prefix}.*.json")) if folder.is_dir() else []:
        try:
            found = json.loads(path.read_text(encoding="utf-8"))
        except OSError, ValueError:
            continue
        record = cast(dict[str, Any], found) if isinstance(found, dict) else {}
        mark = _rebuild_mark(record)
        if mark is not None:
            marks[f"rebuild:{record.get('generation')}:{record.get('status')}"] = mark
    return marks


def _rebuild_mark(record: dict[str, Any]) -> str | None:
    """What one rebuild record tells in its state; None for a state not told."""
    status = record.get("status")
    held = len(cast(list[object], record.get("members") or []))
    if status == "running":
        return f"{_count(held, 'briefing')} rebuilding"
    if status == "done":
        kept = len(cast(list[object], record.get("unchanged") or []))
        return "rebuild done" + (f", {kept} kept as they were" if kept else "")
    if status == "failed":
        return f"rebuild failed: {_count(held, 'briefing')} kept as before"
    return None


def background(state: SessionState, now: dict[str, str]) -> tuple[tuple[str, ...], list[str]]:
    """What the background work did since the last line, each state told once, and the keys
    to keep. The first look tells nothing: what happened before the line existed is not news."""
    told = state.line_background
    if told is None:
        return (), list(now)
    return tuple(mark for key, mark in now.items() if key not in told), list(now)


def owner_line(
    path: Path, roots: tuple[Path | None, str, str], budget: tuple[int, int]
) -> str | None:
    """Count since the last line, move the marks, and return the line; None when nothing
    happened. ``roots`` are the compaction rebuilds' state directory, the instance and the
    session."""
    state_directory, instance, session = roots
    state = load_session(path)
    turn, marks = take(state, path, budget)
    told, keys = background(state, rebuild_marks(state_directory, instance, session))
    record_session(path, (), 0, line_background=tuple(keys), **marks)
    return line(copy.replace(turn, background=told))


def _count(number: int, word: str) -> str:
    return f"{number} {word}{'' if number == 1 else 's'}"


def line(turn: Turn) -> str | None:
    """The line as the owner reads it, or None for a turn with nothing to tell."""
    if turn.empty():
        return None
    sent: list[str] = []
    if turn.notes:
        sent.append(_count(turn.notes, "note"))
    if turn.lessons:
        sent.append(_count(turn.lessons, "lesson"))
    if turn.cards:
        sent.append(f"{_count(len(turn.cards), 'card')} ({', '.join(turn.cards)})")
    if turn.briefings:
        sent.append(f"{_count(len(turn.briefings), 'briefing')} ({', '.join(turn.briefings)})")
    parts = [", ".join(sent)] if sent else []
    if not sent and (turn.held_back or turn.waiting or turn.faded):
        parts.append("nothing sent")
    if turn.notes or turn.lessons:
        parts.append(
            f"{turn.turn_tokens:,} tokens of notes this turn, {turn.window_tokens:,} of "
            f"{turn.budget_tokens:,} since the compaction"
        )
    if turn.held_back:
        parts.append(f"{turn.held_back} held back: the budget is spent")
    if turn.faded:
        parts.append(f"{turn.faded} left out: faded, never used")
    if turn.waiting:
        parts.append(f"{_count(turn.waiting, 'search')} got no answer yet")
    parts.extend(turn.background)
    return OPENING + SEPARATOR.join(parts)
