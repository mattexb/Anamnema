"""What a session start brings: the project's best open items, and the advice no lesson holds.

A session that starts in a project folder hears first what is still open there: the notes of the
asked kinds in that project, best first by the same priority recall ranks with, never one below
the trust floor. With a placement deadline it also hears how many advice notes have been in no
lesson for longer than that: every lesson pass missed them, so no lesson can bring them back, and
the fault is said at every start until they are placed.
"""

from datetime import UTC, datetime
from typing import Annotated, Any

from pydantic import Field

from anamnema.finishing import overdue_unplaced
from anamnema.graph_store import GraphStore
from anamnema.memory_rating import effective_trust, priority, rating_of
from anamnema.setup_config import Nonempty, StrictModel

ACTIVE = "active"
# The note fields a start line needs; vectors are never read here.
NOTE_FIELDS = (
    ".note_id, .text, .kind, .said_at, .status, .trust_positive, .trust_negative, "
    ".useful, .not_useful, .wrong_open, .event_time"
)


class StartRequest(StrictModel):
    """The project folder's name, the kinds that count as open items, and the placement check."""

    project: Nonempty | None = None
    kinds: tuple[Nonempty, ...] = Field(default=(), max_length=16)
    count: Annotated[int, Field(ge=0, le=20)] = 3
    placement_kinds: tuple[Nonempty, ...] = Field(default=(), max_length=16)
    placement_hours: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None


def start_items(store: GraphStore, instance: str, request: StartRequest) -> dict[str, Any]:
    """The project's best open notes, and the advice notes overdue for a lesson."""
    notes = _open_notes(store, instance, request) if request.kinds and request.count else []
    unplaced = (
        overdue_unplaced(store, instance, request.placement_kinds, request.placement_hours)
        if request.placement_hours is not None and request.placement_kinds
        else []
    )
    return {"notes": notes, "unplaced": unplaced}


def _open_notes(store: GraphStore, instance: str, request: StartRequest) -> list[dict[str, Any]]:
    s = store.settings
    rows = store.read(
        f"MATCH (n:{s.note_label} {{instance:$instance}}) "
        "WHERE n.kind IN $kinds AND coalesce(n.status,'active')='active' "
        "AND n.repeat_of IS NULL AND ($project IS NULL OR EXISTS { "
        f"MATCH (n)-[:IN_GROUP]->(g:{s.group_label} {{kind:'project'}}) "
        "WHERE toLower(g.value)=toLower($project) }) "
        f"RETURN n {{{NOTE_FIELDS}}} AS note LIMIT $limit",
        instance=instance,
        kinds=list(request.kinds),
        project=request.project,
        limit=s.max_items,
    )
    now = datetime.now(UTC)
    ranked: list[tuple[float, str, dict[str, Any]]] = []
    for row in rows:
        # A stored date or time as ISO text, as every other reader hands it on.
        note = {
            k: v.iso_format() if callable(getattr(v, "iso_format", None)) else v
            for k, v in dict(row["note"]).items()
        }
        rating = rating_of(note)
        if effective_trust(rating, s.rating) < s.rating.floor:
            continue
        note["id"] = note.pop("note_id")
        note["status"] = note.get("status") or ACTIVE
        ranked.append((priority(rating, now, True, s.rating), str(note["id"]), note))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [note for _, _, note in ranked[: request.count]]
