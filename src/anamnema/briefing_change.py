"""How far a briefing's subject moved since it was built, and whether that is worth a rebuild.

Ported from the source project (7b8d1c9, alignment feature 12, 2026-11-28): ``Change`` and
``changed_since`` of ``rebuild.py`` (task 113) and the ``rebuild`` settings. A briefing is
rebuilt only when more than ``min_changed_notes`` notes, or more than ``min_changed_share`` of
the notes it was built from, were added, went, or were checked or rewritten after its build
started; below that it stands, and the session is told it is a little behind, with the count.
A record that cannot show what it was built from always rebuilds.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from importlib.resources import files
from pathlib import Path
from typing import Annotated, Any, cast

from pydantic import Field, ValidationError

from anamnema.setup_config import Nonempty, SetupError, StrictModel

# The dates on a note that say it was added or corrected.
STAMPS = ("created_at", "checked_at", "rewritten_at")


class RebuildPolicy(StrictModel):
    """the source project's ``rebuild`` settings that a single-machine rebuild uses."""

    min_changed_notes: Annotated[int, Field(ge=0)]
    min_changed_share: Annotated[float, Field(ge=0, le=1)]
    unchanged: Nonempty
    behind: Nonempty
    pending: Nonempty
    failed: Nonempty
    # The merged question of a briefing rebuilt with its narrower ones; {focus} is their
    # numbered subjects (the source project rebuild.question).
    question: Nonempty = (
        "Carried over a compaction: the subjects below were held together before it. Cover each"
        " one as its own focus, so none is lost in the others:\n{focus}"
    )


def rebuild_policy(path: Path | None = None) -> RebuildPolicy:
    """The packaged rebuild policy, or an explicit replacement."""
    try:
        raw = (
            path.read_text(encoding="utf-8")
            if path
            else files("anamnema").joinpath("config/rebuild.json").read_text(encoding="utf-8")
        )
        return RebuildPolicy.model_validate_json(raw)
    except (OSError, UnicodeError, ValidationError) as exc:
        raise SetupError(f"invalid rebuild policy ({type(exc).__name__})") from exc


def moment(value: object) -> datetime | None:
    """A stored date as a moment, from ISO text; None when it is not one or carries no zone."""
    if not isinstance(value, str):
        return None
    try:
        found = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return found if found.tzinfo is not None else None


@dataclass(frozen=True)
class Change:
    """The notes changed, in words and as a count, out of the ``size`` notes the briefing was
    built from; ``unknown`` when its record cannot show what it was built from."""

    reason: str = ""
    notes: int = 0
    size: int = 0
    unknown: bool = False

    def due(self, policy: RebuildPolicy) -> bool:
        """Rebuilt when more notes changed than the threshold, or more than its share."""
        if self.unknown or self.notes > policy.min_changed_notes:
            return True
        return self.notes > 0 and self.notes > policy.min_changed_share * self.size


def changed_since(metadata: dict[str, Any], notes: Iterable[dict[str, Any]]) -> Change:
    """What changed on a briefing's subject since it was built, given the notes its selectors
    hold now: a note added or gone, or one added, checked or rewritten after the build started.
    A date that is there and cannot be read is not "no change"."""
    built = moment(metadata.get("started"))
    listed = metadata.get("selected")
    if built is None or not isinstance(listed, list):
        return Change("its record does not say what it was built from", unknown=True)
    before = {str(note) for note in cast(list[object], listed)}
    now = {str(note["id"]): note for note in notes}
    touched: list[str] = []
    for note, fields in now.items():
        stamps = [(fields.get(stamp), moment(fields.get(stamp))) for stamp in STAMPS]
        if any(raw not in (None, "") and at is None for raw, at in stamps):
            return Change(f"note {note} carries a date that cannot be read", unknown=True)
        if any(at is not None and at > built for _, at in stamps):
            touched.append(note)
    counts = {
        "added": len(now.keys() - before),
        "gone": len(before - now.keys()),
        "checked or rewritten": len(set(touched) & before),
    }
    reason = ", ".join(f"{count} {word}" for word, count in counts.items() if count)
    return Change(reason, sum(counts.values()), len(before))
