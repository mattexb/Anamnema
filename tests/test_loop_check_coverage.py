"""Loop check: odd times and damaged lines are skipped, and what is not a trace is not one."""

import json
import uuid
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from test_graph import note

from anamnema.delivery_log import PROMPT_CHANNEL, record_delivery
from anamnema.loop_check import LoopGraph, Span, day_span, deliveries, record, when, window_span


@pytest.mark.parametrize("value", [None, "not a time", "2026-13-45T99:00:00Z", ""])
def test_a_stored_time_that_cannot_be_read_is_none(value) -> None:
    assert when(value) is None


def test_a_time_without_a_zone_is_taken_as_utc_and_extra_digits_are_cut() -> None:
    assert when("2026-11-28T10:00:00") == datetime(2026, 11, 28, 10, tzinfo=UTC)
    assert when("2026-11-28T10:00:00.1234567Z") == datetime(2026, 11, 28, 10, 0, 0, 123456, UTC)


def test_a_local_day_runs_from_its_midnight_to_the_next() -> None:
    zone = timezone(timedelta(hours=2))
    span = day_span(date(2026, 11, 28), zone)
    assert span.label == "2026-11-28"
    assert span.session is None
    assert span.start == datetime(2026, 11, 27, 22, tzinfo=UTC)
    assert span.end == datetime(2026, 11, 28, 22, tzinfo=UTC)


def test_the_window_skips_lines_that_are_not_timed_records(tmp_path: Path) -> None:
    transcript = tmp_path / "t.jsonl"
    lines = [
        "this is not json",
        json.dumps(["a", "list"]),
        json.dumps({"timestamp": "garbled"}),
        json.dumps({"no": "timestamp"}),
        json.dumps({"timestamp": "2026-11-28T08:00:00Z"}),
        json.dumps({"timestamp": "2026-11-28T12:00:00Z"}),
    ]
    transcript.write_text("\n".join(lines), encoding="utf-8")
    span = window_span(transcript, "s1", datetime(2026, 11, 28, 11, tzinfo=UTC))
    assert span.start == datetime(2026, 11, 28, 8, tzinfo=UTC)
    assert span.label == "s1 2026-11-28T11:00:00Z"


def test_deliveries_skip_damaged_rows_and_those_outside_the_span(tmp_path: Path) -> None:
    now = datetime.now(UTC)
    inside = {"at": now.isoformat(), "channel": PROMPT_CHANNEL, "notes": ["n1"]}
    before = {"at": (now - timedelta(days=2)).isoformat(), "notes": ["n2"]}
    log = tmp_path / "s1.deliveries.jsonl"
    rows = ["{broken", json.dumps([1, 2]), json.dumps(before), json.dumps({"at": "garbled"})]
    log.write_text("\n".join([*rows, json.dumps(inside)]) + "\n", encoding="utf-8")
    (tmp_path / "s2.deliveries.jsonl").write_text(
        json.dumps({**inside, "notes": ["n3"]}) + "\n", encoding="utf-8"
    )
    span = Span("window", now - timedelta(hours=1), now + timedelta(hours=1))
    found, logs = deliveries(tmp_path, span)
    assert logs == 2
    assert {row["session"] for row in found} == {"s1", "s2"}
    assert sorted(note for row in found for note in row["notes"]) == ["n1", "n3"]
    only, count = deliveries(tmp_path, Span(**{**span.__dict__, "session": "s1"}))
    assert count == 1
    assert [row["notes"] for row in only] == [["n1"]]


def test_a_note_that_is_absent_unchecked_or_made_after_its_delivery_is_no_trace(
    graph: Any, tmp_path: Path
) -> None:
    owner = "loop-" + uuid.uuid4().hex[:12]
    graph.put(owner, (note(owner, "plain"),))
    state = tmp_path / "s1.recall.json"
    record_delivery(state, PROMPT_CHANNEL, (1, 0), ["ghost", "plain", "late"])
    graph.put(owner, (note(owner, "late", kind="failure", text="Made after the delivery."),))
    now = datetime.now(UTC)
    span = Span("window", now - timedelta(hours=1), now + timedelta(hours=1))
    found = record(LoopGraph(graph, owner), tmp_path, span)
    assert found["came_back"]["traces"] == []
    assert found["came_back"]["outdated_or_wrong_delivered"] == []
    assert found["came_back"]["deliveries"] == 1
