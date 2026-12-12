"""Hook deliveries through the service: the client sends only the deliveries inside a window's
time span, as times and note ids; the service takes them only inside that window, only for the
bearer's notes and within the graph bound, and tells its repeat merge about them."""

from types import SimpleNamespace
from typing import Any

import pytest
from test_memory_workflow import memory_workflow as memory_workflow

from anamnema.graph_store import MemoryDenied
from anamnema.memory_models import MemoryInputError
from anamnema.merge_policy import merge_policy
from anamnema.note_echo import NoteEcho
from anamnema.repeat_merge import RepeatMerger
from anamnema.transcript_client import window_deliveries
from anamnema.transcript_jobs import DeliveryRow, WindowReach, echoing

__all__ = ["memory_workflow"]


def _span(window: Any) -> tuple[str, str]:
    stamps = sorted(record.timestamp for record in window.records)
    return stamps[0], stamps[-1]


def test_a_window_carries_only_the_deliveries_inside_it(memory_workflow: Any) -> None:
    window = memory_workflow[5]
    first, last = _span(window)
    rows = [
        {"at": last, "notes": ["n2"], "channel": "prompt"},
        {"at": first, "notes": ["n1"]},
        {"at": "1999-01-01T00:00:00+00:00", "notes": ["before"]},
        {"at": "not a time", "notes": ["broken"]},
        {"at": first, "notes": []},
    ]
    inside = window_deliveries(window, lambda _session: rows)
    expected = [{"at": first, "notes": ["n1"]}, {"at": last, "notes": ["n2"]}]
    assert sorted(inside, key=str) == sorted(expected, key=str)
    assert [row["at"] for row in inside] == sorted(row["at"] for row in inside)
    assert window_deliveries(window, None) == []


def _reach(engine: Any, archive: Any) -> WindowReach:
    policy = merge_policy().model_copy(update={"enabled": True})
    merger = RepeatMerger(engine.store, policy, SimpleNamespace(identity="fixture-judge"))  # pyright: ignore[reportArgumentType]
    return WindowReach(engine.store, (archive, None), engine.sources, engine.encoder, merger)  # pyright: ignore[reportArgumentType]


def test_the_service_takes_deliveries_only_inside_the_window_and_of_the_bearer(
    memory_workflow: Any,
) -> None:
    instance, _, engine, _, _, window, _, archive = memory_workflow
    reach = _reach(engine, archive)
    first, _ = _span(window)
    assert echoing(reach, instance, window, ()) is reach.merger
    outside = (DeliveryRow(at="1999-01-01T00:00:00+00:00", notes=("n1",)),)
    with pytest.raises(MemoryInputError, match="not inside this window"):
        echoing(reach, instance, window, outside)
    foreign = (DeliveryRow(at=first, notes=("no-such-note",)),)
    with pytest.raises(MemoryDenied):
        echoing(reach, instance, window, foreign)
    many = tuple(f"n{index}" for index in range(engine.store.settings.max_items + 1))
    with pytest.raises(MemoryInputError, match="graph bound"):
        echoing(reach, instance, window, (DeliveryRow(at=first, notes=many),))


def test_the_service_echo_is_told_exactly_the_deliveries_sent(memory_workflow: Any) -> None:
    instance, _, engine, _, _, window, _, archive = memory_workflow
    owned = engine.store.read(
        f"MATCH (n:{engine.store.settings.note_label} {{instance:$owner}}) "
        "RETURN n.note_id AS id LIMIT 1",
        owner=instance,
    )
    first, _ = _span(window)
    note = owned[0]["id"]
    rows = (DeliveryRow(at=first, notes=(note,)),)
    merger = echoing(_reach(engine, archive), instance, window, rows)
    assert merger is not None and isinstance(merger.echo, NoteEcho)
    assert merger.echo.deliveries("any session") == [{"at": first, "notes": [note]}]
