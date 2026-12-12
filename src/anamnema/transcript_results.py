"""What each transcript submission route answers when it stored its part.

A versioned 2xx answer is not proof of storage by itself: the client accepts a part as stored
only when its answer holds that route's result, field by field, with its types. Fields beyond
these (a replay flag, the request id) are allowed; a missing or mistyped one is not.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Count = Annotated[int, Field(ge=0)]


class RouteResult(BaseModel):
    """A stored part's answer: the route's own fields, typed as the service writes them."""

    model_config = ConfigDict(extra="allow", strict=True)


class ArchiveResult(RouteResult):
    records: Count
    verified: Literal[True]
    identities: list[str]


class CompleteResult(RouteResult):
    records: Count
    receipt: str


class ManifestPartResult(RouteResult):
    part: Count
    records: Count


class CaptureResult(RouteResult):
    mode: Literal["apply"]
    sources_verified: Literal[True]
    marks: Count
    inserted: Count
    already_present: Count
    not_materialized: Count
    placed_again: Count
    topics_created: Count
    topic_joins: Count
    note_ids: list[str]
    lesson_notes: list[Any]


class GrowthResult(RouteResult):
    status: Literal["complete", "partial"]
    outcomes: list[dict[str, Any]]
    stale_turns: list[str]


class ChunkResult(RouteResult):
    created: bool
    notes: Count
    selector: str


class WindowResult(RouteResult):
    notes: Count
    inserted: Count
    already_present: Count
    topic_joins: Count
    topics_created: Count
    placed_again: Count
    merge_judged: Count
    merge_deferred: Count
    merge_changed: Count
    merge_replayed: Count
    repeats: Count
    retellings: Count


class WebResult(RouteResult):
    notes: Count
    already_stored: Count
    repeats: Count
    deferred: Count
    outdated: Count
    undecided: Count
