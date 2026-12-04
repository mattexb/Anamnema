"""The turn end's lessons in conflict: once per new set, a page and one line pointing at it.

Ported from the source project 0.14.0 (a task, ``lesson_review.py``). A lesson in conflict has two notes
asking for opposite actions in the same situation, so one side is wrong, and a wrong lesson
misleads action (Matteo, 2026-12-04). It is never delivered while in conflict; the review stop
brings it with the commands that settle it. A list that cannot be read never breaks the hook.
"""

import hashlib
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

USAGE = (
    "Read each lesson whole first (anamnema lesson --lesson <id>) and the sources of the notes "
    "on both sides. Then one command per lesson:\n"
    "- the owner changed the rule, or it was a task now done: anamnema retire-lesson "
    '--lesson <id> --reason "..."\n'
    "- the owner's own words settle it and the lesson still holds: fix its routes first if "
    "they need it (anamnema reword-lesson), then anamnema settle-lesson --lesson <id> "
    '[--statement "<the lesson reworded>"] --reason "<the owner\'s words that settle it>"\n'
    "- no source settles it yet: leave it; it stays held back and comes again at a later review."
)

Conflicts = Callable[[], list[dict[str, Any]]]


def review_page(lessons: list[dict[str, Any]]) -> str:
    """The lessons in conflict as a page: each with its statement and what disagrees."""
    lines = ["# Lessons in conflict, held back until you settle them", "", USAGE, ""]
    for lesson in lessons:
        lines += [
            f"## {lesson['id']}",
            f"- statement: {lesson.get('statement')}",
            f"- what disagrees: {lesson.get('conflict') or 'not stated'}",
            "",
        ]
    return "\n".join(lines)


def lesson_review(conflicts: Conflicts, instance: str, folder: Path) -> str | None:
    """The one-line pointer when the lessons in conflict changed since the last pointer; None
    when there are none, they were already shown, or they cannot be read now."""
    try:
        found = conflicts()
    except Exception:
        LOGGER.warning("lessons in conflict not read", exc_info=True)
        return None
    if not found:
        return None
    key = sorted(str(lesson["id"]) for lesson in found)
    digest = hashlib.sha256(json.dumps(key).encode("utf-8")).hexdigest()
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    seen = folder / f"{instance}.lesson-conflicts.seen"
    if seen.exists() and seen.read_text(encoding="utf-8").strip() == digest:
        return None
    page = folder / f"{instance}.lesson-conflicts.md"
    page.write_text(review_page(found), encoding="utf-8")
    seen.write_text(digest, encoding="utf-8")
    return (
        f"Memory: {len(found)} lesson(s) in conflict are held back; settle or retire each: {page}"
    )
