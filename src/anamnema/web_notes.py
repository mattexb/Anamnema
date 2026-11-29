"""How a web note reaches a session: its fields in a search, its line in a hook, a cap per prompt.

Ported from the source project (``web_notes.py``, 2026-11-29). A web note is shown as what a page or search
said, never an instruction, with how it was read, the page's date and when it was searched; past
its recheck day it says so. A burst of searches can hold many facts on one subject, so at most
``max_per_prompt`` web notes reach one prompt; a search asked for still finds the rest.
"""

from __future__ import annotations

import json
from functools import cache
from importlib.resources import files
from typing import Any

from pydantic import Field, ValidationError

from anamnema.setup_config import Nonempty, SetupError, StrictModel

WEB_KIND = "web"
# The web note's own fields a search result carries beside its common header.
WEB_FIELDS = (
    "web_source",
    "web_basis",
    "web_page_date",
    "web_searched_at",
    "web_recheck_after",
)
ACTIVE = "active"


class WebNotesPolicy(StrictModel):
    """The cap per prompt and the words of a web note's line."""

    max_per_prompt: int = Field(ge=0)
    recheck_mark: Nonempty
    page_date_label: Nonempty
    not_stated: Nonempty
    reading: Nonempty


@cache
def web_notes_policy() -> WebNotesPolicy:
    """The packaged policy, read once per process.

    Raises:
        SetupError: When it cannot be read or does not validate.
    """
    try:
        text = files("anamnema").joinpath("config/web.json").read_text(encoding="utf-8")
        return WebNotesPolicy.model_validate_json(json.dumps(json.loads(text)["notes"]))
    except (OSError, UnicodeError, ValueError, KeyError, ValidationError) as exc:
        raise SetupError(f"invalid web notes policy ({type(exc).__name__})") from exc


def web_header(note: dict[str, Any]) -> dict[str, Any]:
    """The web fields of a web note for a search result; nothing for any other note."""
    if note.get("kind") != WEB_KIND:
        return {}
    return {key: note.get(key) for key in WEB_FIELDS}


def web_line(note: dict[str, Any], text: str, today: str, policy: WebNotesPolicy) -> str:
    """One web note as a hook line; ``today`` is the ISO date the recheck day runs against."""
    marks = [WEB_KIND, str(note.get("web_basis") or policy.not_stated)]
    marks.append(f"{policy.page_date_label} {note.get('web_page_date') or policy.not_stated}")
    recheck = str(note.get("web_recheck_after") or "")
    if recheck and recheck[:10] <= today:
        marks.append(policy.recheck_mark)
    status = note.get("status")
    if status and status != ACTIVE:
        replaced = note.get("superseded_by")
        marks.append(str(status) + (f", replaced by {replaced}" if replaced else ""))
    searched = str(note.get("web_searched_at") or "")[:10] or policy.not_stated
    return (
        f"- [{', '.join(marks)}] {text} (source: {note.get('web_source')}; searched "
        f"{searched}; {policy.reading}) [{note.get('id')}]"
    )


def cap_web(notes: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """The notes with at most ``limit`` web notes among them, in their order."""
    kept: list[dict[str, Any]] = []
    web = 0
    for note in notes:
        if note.get("kind") == WEB_KIND:
            if web >= limit:
                continue
            web += 1
        kept.append(note)
    return kept
