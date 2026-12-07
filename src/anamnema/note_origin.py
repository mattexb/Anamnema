"""Where a decision was taken and how old it is, on its line.

A principle holds everywhere and names no project. A decision, a rule given for one project
included, says "decided in <project>": a hint, never a filter, so it still comes in other
projects. Past ``decision_age_days`` it also shows its age, counted from when it happened
(``event_time``), else from when it was said. Everything comes from what the note stored when it
was made, so a later change to its transcript changes nothing.
"""

from __future__ import annotations

import json
from datetime import date
from functools import cache
from importlib.resources import files
from typing import Any

from anamnema.facets import FacetPolicy, facet_policy
from anamnema.setup_config import SetupError, StrictModel

DAYS_PER_MONTH = 30


class OriginPolicy(StrictModel):
    """The note kinds that are decisions, and from how many days a decision shows its age."""

    decision_kinds: tuple[str, ...] = ()
    decision_age_days: int = 0


@cache
def origin_policy() -> OriginPolicy:
    """The packaged policy, read once per process.

    Raises:
        SetupError: When it cannot be read or does not validate.
    """
    try:
        text = files("anamnema").joinpath("config/origin.json").read_text(encoding="utf-8")
        return OriginPolicy.model_validate_json(json.dumps(json.loads(text)["origin"]))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SetupError(f"invalid origin policy ({type(exc).__name__})") from exc


def origin(
    note: dict[str, Any],
    today: date,
    policy: OriginPolicy | None = None,
    projects: FacetPolicy | None = None,
) -> str:
    """``; decided in <project>`` and ``; N months ago`` for a decision; nothing otherwise."""
    rules = policy or origin_policy()
    if str(note.get("kind")) not in rules.decision_kinds:
        return ""
    names = projects or facet_policy()
    project = names.named(note.get("project"))
    parts = (
        [f"decided in {project}"] if project and project not in names.unlabelled_projects else []
    )
    started = str(note.get("event_time") or note.get("said_at") or "")[:10]
    try:
        days = (today - date.fromisoformat(started)).days
    except ValueError:
        days = 0
    if rules.decision_age_days and days >= rules.decision_age_days:
        months = days // DAYS_PER_MONTH
        parts.append(f"{months} month{'' if months == 1 else 's'} ago")
    return "".join(f"; {part}" for part in parts)
