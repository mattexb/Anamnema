"""The turn end's entity questions: once per new set, a page and one line pointing at it.

Ported from the source project (7b8d1c9, alignment feature 6, 2026-11-28): ``entity_review.py``. A name
the linker could not settle and a person or thing it proposed are brought to the assistant once
per new set of questions, with the commands that answer them. The assistant settles them from
the sources and its memory;
only who a person is, when no source says, goes to the owner. A question list that cannot be
read never breaks the hook.
"""

import hashlib
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

USAGE = (
    "These are yours to settle now: read the note's source (anamnema source --instance <you> "
    "--note <note>) and your memory, then: anamnema entities --instance <you> --settle <note> "
    '<name> <entity> --reason "..." (any entity, not only the listed candidates) | --confirm '
    '<name> --reason "..." | --drop <name> --reason "...". A session is never an entity; a '
    "part or episode of a project is that project. Ask the owner only who a person is when no "
    "source says."
)

Questions = Callable[[], dict[str, list[dict[str, Any]]]]


def review_page(questions: dict[str, list[dict[str, Any]]]) -> str:
    """The questions as a page: each ambiguity with its note, each proposed entity."""
    lines = ["# Entity questions", "", USAGE, ""]
    if questions["ambiguous"]:
        lines.append("## Names that fit several entities (never guessed)")
        for item in questions["ambiguous"]:
            lines.append(f"- note {item['note']}: {'; '.join(item['ambiguous'])}")
            lines.append(f"  {str(item.get('text') or '')[:300]}")
        lines.append("")
    if questions["unconfirmed"]:
        lines.append("## Proposed entities (confirm or drop)")
        lines.extend(
            f"- {item['name']} ({item['type']}), {item['notes']} notes"
            for item in questions["unconfirmed"]
        )
    return "\n".join(lines) + "\n"


def entity_review(questions: Questions, instance: str, folder: Path) -> str | None:
    """The one-line pointer when the open questions changed since the last pointer; None when
    there are none, they were already shown, or they cannot be read now."""
    try:
        found = questions()
    except Exception:
        LOGGER.warning("entity questions not read", exc_info=True)
        return None
    if not found.get("ambiguous") and not found.get("unconfirmed"):
        return None
    key = sorted(str(q["note"]) for q in found["ambiguous"])
    key += sorted(str(q["name"]) for q in found["unconfirmed"])
    digest = hashlib.sha256(json.dumps(key).encode("utf-8")).hexdigest()
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    seen = folder / f"{instance}.entity-questions.seen"
    if seen.exists() and seen.read_text(encoding="utf-8").strip() == digest:
        return None
    page = folder / f"{instance}.entity-questions.md"
    page.write_text(review_page(found), encoding="utf-8")
    seen.write_text(digest, encoding="utf-8")
    return (
        f"Memory: {len(found['ambiguous'])} ambiguous name(s) and {len(found['unconfirmed'])} "
        "proposed entities wait. Settle them now from the notes' sources and your memory, in "
        f"this session, never handing them on: {page}"
    )
