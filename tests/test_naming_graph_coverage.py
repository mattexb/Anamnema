"""Subject writes that contradict themselves, and naming calls over a bound or without an owner."""

from typing import Any

import pytest
from pydantic import ValidationError

from anamnema.naming_graph import NamingGraph, SubjectWrite
from anamnema.setup_config import SetupError


def write(**changes: Any) -> SubjectWrite:
    values: dict[str, Any] = {
        "note": "note-one",
        "text": "Retention is fourteen days.",
        "source_ids": ("source-one",),
        "state": "named",
        "subject": "fixture retention",
        "model": "fixture-model",
        "version": "fixture-v1",
        "vector": (0.0, 0.0, 1.0, 0.0),
    }
    return SubjectWrite.model_validate({**values, **changes})


def test_a_named_subject_needs_text_and_an_embedding() -> None:
    for changes in ({"subject": "  "}, {"vector": None}):
        with pytest.raises(ValidationError, match="named subjects require"):
            write(**changes)


def test_an_unknown_subject_carries_no_text_and_no_new_embedding() -> None:
    for changes in ({"subject": "something"}, {"vector": (0.0, 1.0, 0.0, 0.0)}):
        with pytest.raises(ValidationError, match="unknown subjects use only"):
            write(state="unknown", **{"subject": "", "vector": None, **changes})
    assert write(state="unknown", subject="", vector=None).state == "unknown"


def test_provenance_needs_distinct_source_ids() -> None:
    for sources in ((), ("source-one", "source-one")):
        with pytest.raises(ValidationError, match="distinct source ids"):
            write(source_ids=sources)


def test_naming_calls_without_an_owner_or_over_the_bound_are_refused(graph: Any) -> None:
    naming = NamingGraph(graph)
    over = graph.settings.max_items + 1
    with pytest.raises(SetupError, match="selection exceeds configured bounds or lacks an owner"):
        naming.pending("", 5)
    with pytest.raises(SetupError, match="selection exceeds configured bounds or lacks an owner"):
        naming.pending("owner", over)
    with pytest.raises(SetupError, match="requires an assistant instance"):
        naming.seed("")
    single_write = (write(),)
    with pytest.raises(SetupError, match="write exceeds configured bounds or lacks an owner"):
        naming.write("", single_write)
    oversized_writes = tuple(write(note=f"n{i}") for i in range(over))
    with pytest.raises(SetupError, match="write exceeds configured bounds or lacks an owner"):
        naming.write("owner", oversized_writes)
    with pytest.raises(SetupError, match="attempt batch exceeds configured bounds"):
        naming.attempted("", [])
    oversized_attempts = [{"id": f"n{i}"} for i in range(over)]
    with pytest.raises(SetupError, match="attempt batch exceeds configured bounds"):
        naming.attempted("owner", oversized_attempts)
