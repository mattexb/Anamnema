"""The submission client's branches against a scripted service: lookups that find nothing, find
an unknown state or fail; parts over the bound; empty and split plans; turns no prompt opened."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from test_capture_cli_coverage import arguments, transcript

from anamnema.archive_models import Record
from anamnema.capture_cli import prepare_capture
from anamnema.extraction_config import extraction_config
from anamnema.local_journal import LocalJournal
from anamnema.memory_client import NoRecord, NotSent, Refused, Unresolved, Write
from anamnema.notes_policy import notes_policy
from anamnema.service_config import ServiceSettings, load_service
from anamnema.setup_config import SetupError
from anamnema.speech_policy import speech_policy
from anamnema.transcript_client import (
    RemoteResults,
    archive_records,
    capture_parts,
    grow_through_service,
    record_plan,
    send_part,
    web_store_files,
)
from anamnema.transcript_results import ChunkResult
from anamnema.web_store import web_store_policy

ROUTE = ("/p", ChunkResult)
STORED = {"created": True, "notes": 1, "selector": "s"}


@dataclass
class Scripted:
    """A client whose answers are given in order: a submission's, then each lookup's."""

    answers: list[Any]
    service: ServiceSettings = field(default_factory=load_service)
    sent: list[tuple[str, bool, bool]] = field(default_factory=list[tuple[str, bool, bool]])

    def require(self, _: Any) -> None:
        return None

    def write(self, path: str, body: Any, write: Write) -> dict[str, Any]:
        self.sent.append((write.request_id, write.resolve, write.finish))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return dict(answer)


def test_a_finish_with_no_receipt_sends_the_part_fresh() -> None:
    remote = Scripted([NoRecord("none"), STORED])
    assert send_part(remote, ROUTE, {}, "r1", True) == STORED
    assert remote.sent == [("r1", True, False), ("r1", False, False)]


def test_nothing_sent_is_raised_as_it_is() -> None:
    with pytest.raises(NotSent):
        send_part(Scripted([NotSent("down")]), ROUTE, {}, "r2", False)


def test_a_lost_reply_with_no_receipt_is_held_as_not_received() -> None:
    remote = Scripted([Unresolved("lost"), NoRecord("none")])
    held = send_part(remote, ROUTE, {}, "r3", False)
    assert held["held"] == "not_received" and "again" in held["next"]


@pytest.mark.parametrize(
    "lookup", [SetupError("lookup failed"), {"state": "odd"}, {"state": "stored", "result": 1}]
)
def test_a_lookup_that_fails_or_gives_no_known_state_is_held_unknown(lookup: Any) -> None:
    held = send_part(Scripted([Unresolved("lost"), lookup]), ROUTE, {}, "r4", False)
    assert held["held"] == "unknown" and "--finish" in held["next"]


def _records(count: int, size: int = 1) -> list[Record]:
    return [
        Record("me", "claude", "s", "conversation", "2026-01-01", n + 1, {"t": f"{n}" + "x" * size})
        for n in range(count)
    ]


def test_plans_split_by_count_and_bytes_and_an_empty_plan_sends_nothing(tmp_path: Path) -> None:
    assert [len(b) for b in record_plan(_records(5), 2, 1_000_000)] == [2, 2, 1]
    assert [len(b) for b in record_plan(_records(3, 400), 10, 1000)] == [1, 1, 1]
    assert record_plan([], 2, 1000) == []
    empty = archive_records(Scripted([]), LocalJournal(tmp_path), [], (2, False))
    assert empty == {"batches": 0, "records": 0, "held": []}


def _prepared(tmp_path: Path, *rows: Any) -> Any:
    tmp_path.mkdir(parents=True, exist_ok=True)
    return prepare_capture(arguments(transcript(tmp_path, "fixture", *rows), "fixture", "--apply"))


def test_marks_split_into_parts_by_record_and_one_record_over_the_bound_is_refused(
    tmp_path: Path,
) -> None:
    prepared = _prepared(
        tmp_path,
        ("fact: One.", {"uuid": "a"}),
        ("fact: Two.", {"uuid": "b"}),
        ("fact: Three.", {"uuid": "c"}),
    )
    one = len(json.dumps({"marks": [{"m": "x" * 400}]}))
    parts = capture_parts(prepared.marks, one + 200)
    assert len(parts) > 1 and sum(len(part) for part in parts) == 3
    with pytest.raises(NotSent, match="over the service's request bound"):
        capture_parts(prepared.marks, 50)


def test_growth_reports_turns_no_prompt_opened_and_turns_over_the_bound(tmp_path: Path) -> None:
    alone = _prepared(tmp_path / "a", ("fact(Office Host): Said before any prompt.", {}))
    report = grow_through_service(Scripted([]), alone, False)
    assert report["status"] == "complete" and report["no_owner_prompt"] == 1
    turned = _prepared(
        tmp_path / "b",
        ("The office host?", {"type": "user", "uuid": "prompt"}),
        ("fact(Office Host): It runs Debian.", {"uuid": "said"}),
        ("fact: No card named here.", {"uuid": "plain"}),
    )
    tight = load_service().model_copy(update={"max_request_bytes": 64})
    report = grow_through_service(Scripted([], service=tight), turned, False)
    assert report["status"] == "partial" and report["held"][0]["held"] == "not_sent"


def _facts(root: Path, name: str, text: str) -> Path:
    path = root / "s1" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_a_facts_file_over_the_bound_is_set_aside_and_another_refusal_leaves_it_waiting(
    tmp_path: Path,
) -> None:
    policy = web_store_policy()
    kept = {"capture": "c", "at": "2026-01-01T00:00:00+00:00", "facts": []}
    big = _facts(tmp_path, "big", json.dumps({**kept, "capture": "x" * 400}))
    busy = _facts(tmp_path, "busy", json.dumps(kept))
    tight = load_service().model_copy(update={"max_request_bytes": 300})
    remote = Scripted([Refused(409, "in progress"), NoRecord("none")], service=tight)
    done = web_store_files(remote, [big, busy], policy, ("me", False))
    assert done["refused"] == 1 and (big.parent / policy.stuck_folder / big.name).is_file()
    assert done["status"] == "partial" and done["held"][0]["held"] == "refused"
    assert busy.exists()


def _results(remote: Any, tmp_path: Path) -> RemoteResults:
    policies = (extraction_config(), notes_policy(), speech_policy())
    return RemoteResults(remote, LocalJournal(tmp_path), policies, False)


SELECTOR = {
    "_id": "a" * 64,
    "instance": "me",
    "substrate": "claude",
    "session": "s",
    "window": "b" * 64,
    "run": "r",
    "chunk": 0,
}


def test_a_chunk_answer_over_the_bound_is_not_sent_and_a_held_one_stops_the_run(
    tmp_path: Path,
) -> None:
    tight = load_service().model_copy(update={"max_request_bytes": 300})
    with pytest.raises(NotSent, match="over the service's request bound"):
        _results(Scripted([], service=tight), tmp_path)._send(SELECTOR, "x" * 400)  # pyright: ignore[reportPrivateUsage]
    held = Scripted([Unresolved("lost"), {"state": "accepted"}])
    with pytest.raises(SetupError, match="kept in the local outbox"):
        _results(held, tmp_path)._send(SELECTOR, "{}")  # pyright: ignore[reportPrivateUsage]
    assert capture_parts([], 1000) == []


@pytest.mark.parametrize("answer", [{}, {"created": "yes", "notes": 1, "selector": "s"}])
def test_an_empty_or_malformed_success_is_never_taken_as_stored(answer: dict[str, Any]) -> None:
    """On submit, on finish and on a stored lookup alike, an answer that is not the route's
    result is held as unknown, with the lookup-first way on."""
    submitted = send_part(Scripted([answer]), ROUTE, {}, "m1", False)
    finished = send_part(Scripted([{"state": "accepted"}, answer]), ROUTE, {}, "m2", True)
    looked = send_part(Scripted([{"state": "stored", "result": answer}]), ROUTE, {}, "m3", True)
    for held in (submitted, finished, looked):
        assert held["held"] == "unknown" and "not taken as stored" in held["reason"]
        assert "--finish" in held["next"]
