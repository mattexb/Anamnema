"""How a recalled note's pictures read in its line (the source project ``with_pictures``, ``picture_note``).

Kept apart from ``note_pictures`` so the prompt hooks, which never load the store driver, can
render the lines the service sends them.
"""

from typing import Any, cast

PICTURE = "picture"


def picture_mark(note: dict[str, Any]) -> str:
    """``; picture: <where>`` for each picture of a note, for its line after the kind."""
    pictures = note.get("pictures")
    if not isinstance(pictures, list):
        return ""
    shown = [cast(dict[str, Any], p) for p in cast(list[object], pictures) if isinstance(p, dict)]
    return "".join(f"; picture: {p['where']}" for p in shown if p.get("where"))
