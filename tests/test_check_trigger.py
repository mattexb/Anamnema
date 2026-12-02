"""Ported from the source project tests/consolidate/test_check_trigger.py (7b8d1c9, alignment feature 3).

The check trigger: the to-check list and the Stop gate (check-trigger plan, 2026-11-02).
"""

from __future__ import annotations

import json
import multiprocessing
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from anamnema import check_queue as checkqueue
from anamnema import review_pace, turn_review
from anamnema import stop_gate as stopgate
from anamnema.check_queue import CHECKED, CLAIMED, DEFERRED, PENDING, Entry
from anamnema.stop_gate import is_go, read_gate

GO_WORDS = ("go", "go on", "go at will", "do it")
NOW = datetime(2026, 11, 2, 6, 0, tzinfo=UTC)


def _entry(note: str, reason: str = "two values for one thing", at: str = "") -> Entry:
    return Entry(note, reason, checkqueue.SOURCE_FLAG, queued_at=at)


def test_the_same_suspicion_is_queued_once() -> None:
    entries: list[Entry] = []
    assert checkqueue.add(entries, [_entry("n1"), _entry("n1", "Two values for one thing ")]) == 1
    assert checkqueue.add(entries, [_entry("n1", "another reason")]) == 1
    assert [e.note for e in entries] == ["n1", "n1"]


def test_review_suspects_are_read_from_the_suspect_section_only(tmp_path: Path) -> None:
    (tmp_path / "review.md").write_text(
        "# Review: x\n\nNo stored memory was changed.\n\n## Suspect\n\n"
        "- abc123: dated 2025 but names later models\n\n## Left out\n\n"
        "- def456 (2026-10-01): not about the subject\n",
        encoding="utf-8",
    )
    found = checkqueue.review_suspects([tmp_path / "review.md", tmp_path / "none.md"], "s1")
    assert [(e.note, e.source, e.session) for e in found] == [
        ("abc123", checkqueue.SOURCE_REVIEW, "s1")
    ]


def test_a_note_judged_after_it_was_queued_is_settled() -> None:
    entries = [
        _entry("n1", at="2026-11-02T05:00:00+00:00"),
        _entry("n2", at="2026-11-02T05:00:00+00:00"),
        _entry("n3", at="2026-11-02T05:00:00+00:00"),
    ]
    judged = {
        # The store answers in Z with nanoseconds; the list holds +00:00.
        "n1": "2026-11-02T05:30:00.123456789Z",
        "n2": "2026-11-02T04:00:00Z",
        "n3": "",  # deleted by a wrong check
    }
    assert checkqueue.settle(entries, judged, frozenset()) == 2
    assert [e.state for e in entries] == [CHECKED, PENDING, CHECKED]


def test_a_verdict_holds_against_a_later_review_but_not_a_flag_or_an_old_verdict() -> None:
    reworded = _entry("n1", "the same doubt, worded anew", "2026-11-06T11:00:00Z")
    flagged = _entry("n2", "seen wrong while answering", "2026-11-06T11:00:00Z")
    long_ago = _entry("n3", "a doubt after the hold ended", "2026-11-06T11:00:00Z")
    reading = _entry("n4", "a rule read anew", "2026-11-06T11:00:00Z")
    reworded.source = long_ago.source = checkqueue.SOURCE_REVIEW
    reading.source = checkqueue.SOURCE_READING
    judged: dict[str, str] = dict.fromkeys(("n1", "n2", "n3", "n4"), "2026-11-05T11:00:00Z")
    # The hold is counted in turns: n1, n2 and n4 were judged few turns ago, n3 long ago.
    held = frozenset({"n1", "n2", "n4"})
    assert checkqueue.settle([reworded, flagged, long_ago, reading], judged, held) == 1
    states = (reworded.state, flagged.state, long_ago.state, reading.state)
    assert states == (CHECKED, PENDING, PENDING, PENDING)


def test_the_pace_is_counted_in_turns_and_a_verdict_is_held_by_them(tmp_path: Path) -> None:
    assert review_pace.turns(tmp_path) == 0
    assert review_pace.verdicts(tmp_path) == {}
    assert [review_pace.count_turn(tmp_path) for _ in range(3)] == [1, 2, 3]
    review_pace.record_verdict(tmp_path, "n1")  # judged at the synth's turn 3
    assert review_pace.count_turn(tmp_path) == 4  # counting keeps the verdicts
    known = review_pace.verdicts(tmp_path)
    assert known == {"n1": 3}
    assert review_pace.held("n1", known, 1003, 1000)
    assert not review_pace.held("n1", known, 1004, 1000)
    assert not review_pace.held("never-judged", known, 4, 1000)
    assert not review_pace.due(24, 25)
    assert review_pace.due(25, 25)


def _count_and_judge(folder: str, name: str, times: int) -> None:
    for number in range(times):
        review_pace.count_turn(Path(folder))
        review_pace.record_verdict(Path(folder), f"{name}-{number}")


def test_two_sessions_writing_at_once_lose_no_turn_and_no_verdict(tmp_path: Path) -> None:
    # Without a lock around the read-and-write, two writers kept 342 turns
    # of 600 and 161 verdicts of 300.
    workers = [
        multiprocessing.Process(target=_count_and_judge, args=(str(tmp_path), name, 60))
        for name in ("a", "b", "c")
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert [worker.exitcode for worker in workers] == [0, 0, 0]
    assert review_pace.turns(tmp_path) == 180
    assert len(review_pace.verdicts(tmp_path)) == 180


def test_a_review_stop_takes_the_rules_and_failures_brought_to_the_session() -> None:
    """Anamnema keeps no use count per note and no entity types on the hook's note reads, so the
    readings are rules, failures and principles in id order (a recorded difference)."""
    policy = turn_review.turn_review_policy().model_copy(
        update={"fade_exempt_kinds": ("principle", "failure"), "review_notes": 2}
    )
    notes = [
        {"id": "fact", "kind": "fact"},  # a plain fact: fading judges it
        {"id": "slip", "kind": "failure"},
        {"id": "rule", "kind": "principle"},
        {"id": "read", "kind": "principle"},  # judged 10 turns ago
        {"id": "gone", "kind": "principle", "status": "outdated"},
        {"id": "zrule", "kind": "principle"},
    ]
    found = turn_review.readings(notes, policy, {"read": 90}, 100)
    assert [(e.note, e.source) for e in found] == [
        ("rule", checkqueue.SOURCE_READING),
        ("slip", checkqueue.SOURCE_READING),
    ]


def test_a_note_owed_a_reading_is_queued_once_however_often_it_is_brought() -> None:
    # The rising count was part of the key, so one unanswered rule had five
    # entries after five review stops and filled the batch with itself.
    entries: list[Entry] = []
    for times in (34, 59, 84):
        reason = f"brought to you {times} times"
        checkqueue.add(entries, [Entry("rule", reason, checkqueue.SOURCE_READING)])
    assert [e.note for e in entries] == ["rule"]
    assert "84 times" in entries[0].reason
    assert entries[0].state == PENDING
    # Answered, then owed again many turns later: the same entry comes back, queued anew.
    entries[0].state, entries[0].queued_at = CHECKED, "2026-11-02T05:00:00+00:00"
    again = Entry("rule", "brought to you 120 times", checkqueue.SOURCE_READING)
    assert checkqueue.add(entries, [again]) == 1
    assert [e.state for e in entries] == [PENDING]
    assert entries[0].queued_at > "2026-11-02T05:00:00+00:00"


def test_a_batch_is_bounded_oldest_first_and_the_rest_carries_forward() -> None:
    entries = [_entry(f"n{i}", at=f"2026-11-02T05:0{i}:00+00:00") for i in range(7)]
    shown = checkqueue.batch(entries, 5)
    assert [e.note for e in shown] == ["n0", "n1", "n2", "n3", "n4"]
    assert {e.state for e in shown} == {CLAIMED}
    # Claimed entries come back first next time; nothing is lost.
    again = checkqueue.batch(entries, 5)
    assert [e.note for e in again] == ["n0", "n1", "n2", "n3", "n4"]
    assert checkqueue.counts(entries)[PENDING] == 2


def test_an_unreadable_source_is_deferred_visibly_never_checked() -> None:
    entries = [_entry("n1"), _entry("n2")]
    checkqueue.batch(entries, 5)
    assert checkqueue.defer(entries, "n1", "Mongo unreachable") == 1
    assert (entries[0].state, entries[0].defer_reason) == (DEFERRED, "Mongo unreachable")
    assert checkqueue.counts(entries)[CHECKED] == 0
    page = "\n".join(checkqueue.batch_page([entries[1]], 0, "usage"))
    assert "never guess" in page


def test_a_deferred_note_comes_back_when_flagged_or_checked() -> None:
    # The office, 2026-11-02: the source became readable, yet deferred entries never returned.
    entries = [
        _entry("n1", "review suspect", "2026-11-02T05:00:00+00:00"),
        _entry("n2", at="2026-11-02T05:00:00+00:00"),
    ]
    checkqueue.defer(entries, "n1", "graph unreachable")
    checkqueue.defer(entries, "n2", "graph unreachable")
    assert checkqueue.add(entries, [_entry("n1", "source readable again")]) == 1
    assert (len(entries), entries[0].state, entries[0].defer_reason) == (2, PENDING, "")
    assert checkqueue.settle(entries, {"n2": "2026-11-02T06:00:00Z"}, frozenset()) == 1
    assert entries[1].state == CHECKED


def test_an_old_review_read_again_leaves_a_deferral_in_place(tmp_path: Path) -> None:
    # Every turn end re-read the same review and reopened the
    # deferred note, so it was raised again at every Stop.
    review = tmp_path / "review.md"
    review.write_text("## Suspect\n\n- n1: superseded image\n", encoding="utf-8")
    entries: list[Entry] = []
    checkqueue.add(entries, checkqueue.review_suspects([review], "s1"))
    checkqueue.defer(entries, "n1", "record-less import")
    assert checkqueue.add(entries, checkqueue.review_suspects([review], "s1")) == 0
    assert (len(entries), entries[0].state) == (1, DEFERRED)
    # A review written after the deferral is a new flag and reopens it.
    later = datetime.fromisoformat(entries[0].updated_at) + timedelta(seconds=5)
    stamp = later.timestamp()
    os.utime(review, (stamp, stamp))
    assert checkqueue.add(entries, checkqueue.review_suspects([review], "s1")) == 1
    assert entries[0].state == PENDING


def test_the_list_survives_a_save_and_load(tmp_path: Path) -> None:
    path = tmp_path / "queue.json"
    entries = [_entry("n1", at="2026-11-02T05:00:00+00:00")]
    checkqueue.save(path, entries)
    assert checkqueue.load(path) == entries
    assert checkqueue.load(tmp_path / "missing.json") == []


def test_a_go_is_the_owners_instruction_never_quoted_text() -> None:
    assert is_go("go", GO_WORDS, 6)
    assert is_go("ok then go at will", GO_WORDS, 6)
    assert is_go("go with both, share with elian first", GO_WORDS, 6)
    assert not is_go("what does `go` mean here", GO_WORDS, 6)
    assert not is_go('he wrote "go" yesterday, is that still right?', GO_WORDS, 6)
    assert not is_go("settings.py is out of standards", GO_WORDS, 6)
    # Only the first words of the message count.
    assert not is_go("tell me first about the batch and the gate then go", GO_WORDS, 6)


def _write(path: Path, entries: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")


def _launch(task: str, when: datetime, monitor: bool = False) -> dict:
    text = (
        f"Monitor started (task {task}, expires in 30m)"
        if monitor
        else f"Command running in background with ID: {task}. Output is being written to: x"
    )
    content = [{"type": "tool_result", "tool_use_id": "t", "content": text}]
    return {
        "type": "user",
        "timestamp": when.isoformat().replace("+00:00", "Z"),
        "message": {"role": "user", "content": content},
    }


def _notice(task: str, status: str) -> dict:
    prompt = f"<task-notification>\n<task-id>{task}</task-id>\n<status>{status}</status>\n"
    return {"type": "attachment", "attachment": {"type": "queued_command", "prompt": prompt}}


def _owner(text: str) -> dict:
    return {"type": "user", "message": {"role": "user", "content": text}}


def test_the_gate_waits_on_a_running_job_and_opens_when_it_ends(tmp_path: Path) -> None:
    transcript = tmp_path / "t.jsonl"
    rows = [_owner("check the notes"), _launch("b1", NOW), _launch("m1", NOW, monitor=True)]
    _write(transcript, rows)
    gate = read_gate(transcript, GO_WORDS, 6, 12, NOW)
    assert (gate.open, gate.waiting_on) == (False, ["b1", "m1"])
    _write(transcript, [*rows, _notice("b1", "completed"), _notice("m1", "failed")])
    assert read_gate(transcript, GO_WORDS, 6, 12, NOW).open


def test_a_job_without_an_end_notice_stops_delaying_after_the_stale_limit(tmp_path: Path) -> None:
    transcript = tmp_path / "t.jsonl"
    _write(transcript, [_owner("hello"), _launch("old", NOW - timedelta(hours=13))])
    gate = read_gate(transcript, GO_WORDS, 6, 12, NOW)
    assert (gate.open, gate.unreconciled) == (True, ["old"])


def test_the_synths_own_text_quoting_a_launch_line_is_not_a_launch(tmp_path: Path) -> None:
    transcript = tmp_path / "t.jsonl"
    quoted = {
        "type": "assistant",
        "timestamp": NOW.isoformat(),
        "message": {"content": [{"type": "text", "text": "Monitor started (task X"}]},
    }
    echoed = _launch("y", NOW)
    echoed["message"]["content"][0]["content"] = (
        "log line: Command running in background with ID: y"
    )
    _write(transcript, [_owner("hello"), quoted, echoed])
    assert read_gate(transcript, GO_WORDS, 6, 12, NOW).open


def test_the_turn_answering_a_go_waits(tmp_path: Path) -> None:
    transcript = tmp_path / "t.jsonl"
    _write(transcript, [_owner("go at will")])
    gate = read_gate(transcript, GO_WORDS, 6, 12, NOW)
    assert (gate.open, gate.go_turn) == (False, True)


def test_each_turn_reads_only_what_the_transcript_gained(tmp_path: Path) -> None:
    transcript, cache = tmp_path / "t.jsonl", tmp_path / "gate.json"
    rows = [_owner("check the notes"), _launch("b1", NOW)]
    _write(transcript, rows)
    assert read_gate(transcript, GO_WORDS, 6, 12, NOW, cache).waiting_on == ["b1"]
    read_from = json.loads(cache.read_text(encoding="utf-8"))["offset"]
    assert read_from == transcript.stat().st_size
    # The launch is remembered from the cache, and the end is found in the new part alone.
    with transcript.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_notice("b1", "completed")) + "\n")
    assert read_gate(transcript, GO_WORDS, 6, 12, NOW, cache).open
    assert json.loads(cache.read_text(encoding="utf-8"))["ended"] == ["b1"]


def test_a_first_read_takes_only_the_end_of_a_long_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stopgate, "FIRST_SCAN_BYTES", 400)
    transcript = tmp_path / "t.jsonl"
    filler = [_owner("x" * 100) for _ in range(5)]
    _write(transcript, [_launch("far", NOW), *filler, _launch("near", NOW)])
    gate = read_gate(transcript, GO_WORDS, 6, 12, NOW, tmp_path / "gate.json")
    assert gate.waiting_on == ["near"]


def test_an_unreadable_transcript_never_withholds_the_batch(tmp_path: Path) -> None:
    assert read_gate(tmp_path / "missing.jsonl", GO_WORDS, 6, 12, NOW).open
