"""The loop check of one window or one day (the source project loop port, alignment feature 14)."""

import json
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from test_graph import check, note

from anamnema.delivery_log import PROMPT_CHANNEL, record_delivery
from anamnema.graph_corrections import correct
from anamnema.loop_check import LoopGraph, Span, record, window_span, write
from anamnema.memory_models import Outcome


def test_the_window_starts_at_the_last_compaction(tmp_path: Path) -> None:
    transcript = tmp_path / "t.jsonl"
    lines = [
        {"timestamp": "2026-11-28T08:00:00Z"},
        {"timestamp": "2026-11-28T09:00:00Z", "subtype": "compact_boundary"},
        {"timestamp": "2026-11-28T10:00:00Z"},
        {"timestamp": "2026-11-28T12:00:00Z", "subtype": "compact_boundary"},
    ]
    transcript.write_text("\n".join(json.dumps(line) for line in lines))
    end = datetime(2026, 11, 28, 11, tzinfo=UTC)
    span = window_span(transcript, "s1", end)
    assert span.start == datetime(2026, 11, 28, 9, tzinfo=UTC)
    assert span.session == "s1"
    window_end = datetime(2026, 11, 28, 7, tzinfo=UTC)
    with pytest.raises(ValueError, match="no timed line"):
        window_span(transcript, "s1", window_end)


def test_a_fixed_note_and_a_lesson_that_came_back_are_recorded(graph: Any, tmp_path: Path) -> None:
    owner = "loop-" + uuid.uuid4().hex[:12]
    graph.put(
        owner,
        (
            note(owner, "fixed"),
            note(owner, "lesson", kind="failure", text="The gate ran twice for nothing."),
            note(owner, "old", text="Retention was seven days."),
        ),
    )
    assert correct(graph, owner, check("c1", note="fixed", outcome=Outcome.RIGHT))
    assert correct(graph, owner, check("c2", note="old", outcome=Outcome.WRONG))
    state = tmp_path / "s1.recall.json"
    record_delivery(state, PROMPT_CHANNEL, (1, 0), ["fixed", "lesson", "old"])
    now = datetime.now(UTC)
    span = Span("window", now - timedelta(hours=1), now + timedelta(hours=1), "s1")
    found = record(LoopGraph(graph, owner), tmp_path, Span(**{**span.__dict__, "session": None}))
    assert found["fixed"]["by_outcome"] == {"right": 1, "wrong": 1}
    assert [n["note"] for n in found["noted"]["notes"]] == ["lesson"]
    assert {t["note"] for t in found["came_back"]["traces"]} == {"fixed", "lesson"}
    misleading = found["came_back"]["outdated_or_wrong_delivered"]
    assert [m["note"] for m in misleading] == ["old"]
    assert misleading[0]["wrong_open"]
    assert found["line"].startswith("window: 2 notes checked (1 right, 1 wrong)")
    written = write(tmp_path / "reports", found)
    assert json.loads(written.read_text())["label"] == "window"
    assert written.stat().st_mode & 0o777 == 0o600
    empty = record(LoopGraph(graph, owner), tmp_path / "none", span)
    assert "no delivery log yet" in empty["line"]
