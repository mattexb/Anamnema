"""A lesson-chain step the service did not answer in time is looked up under its request id,
never called failed: stored becomes the step's answer, still unknown at the chain's deadline is
reported unresolved with the id to finish it under, and nothing but the class and the id leaves."""

import json
import time
from pathlib import Path

import pytest
from test_capture_events import event_queue as event_queue
from test_capture_lesson_step import BUILT, CANARY, LINKED, _with_lessons, done_with, failed_with

from anamnema.capture_queue import CaptureQueue
from anamnema.capture_worker import chain_lessons
from anamnema.memory_client import Unresolved
from anamnema.native_judge import safe_details
from anamnema.snapshot_worker import CommandResult

__all__ = ["event_queue"]


def unanswered(request: str = "req42") -> CommandResult:
    details = {"kind": "Unresolved", "request": request}
    return failed_with(2, json.dumps({"error": f"timed out {CANARY}", "details": details}))


def quick(queue: CaptureQueue, seconds: float = 0.01) -> CaptureQueue:
    policy = queue.policy.model_copy(update={"retry_seconds": seconds})
    return CaptureQueue(queue.deployment, policy)


def test_the_client_names_the_request_an_unanswered_write_was_sent_under() -> None:
    details = safe_details(Unresolved(f"outcome unknown {CANARY}", "abc123"))
    assert details == {"kind": "Unresolved", "request": "abc123"}
    assert safe_details(Unresolved("x", f"bad id {CANARY}")) == {"kind": "Unresolved"}
    assert safe_details(Unresolved("x")) == {"kind": "Unresolved"}


def test_an_unanswered_build_is_looked_up_until_stored_and_counts_as_done(
    event_queue: CaptureQueue, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = quick(_with_lessons(event_queue, tmp_path))
    answers = [
        unanswered(),
        done_with({"state": "accepted", "result": None}),
        done_with({"state": "stored", "result": BUILT}),
    ]
    seen: list[list[str]] = []

    def step(command: list[str], *_: object) -> CommandResult:
        if command[3] == "link-concepts":
            return done_with(LINKED)
        seen.append(command)
        return answers.pop(0)

    monkeypatch.setattr("anamnema.capture_worker.run_command", step)
    report = chain_lessons(("n1",), queue.deployment, queue.policy, time.monotonic() + 30)
    assert (report["build"], report["lessons_written"]) == ("done", 1)
    assert "--request-id" not in seen[0]
    assert all(c[-2:] == ["--request-id", "req42"] for c in seen[1:]) and len(seen) == 3


def test_a_build_still_unanswered_at_the_deadline_is_unresolved_with_its_request(
    event_queue: CaptureQueue, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = quick(_with_lessons(event_queue, tmp_path), 0.05)

    def step(command: list[str], *_: object) -> CommandResult:
        if command[3] == "link-concepts":
            return done_with(LINKED)
        if "--request-id" in command:
            return done_with({"state": "accepted", "result": None})
        return unanswered()

    monkeypatch.setattr("anamnema.capture_worker.run_command", step)
    report = chain_lessons(("n1",), queue.deployment, queue.policy, time.monotonic() + 0.3)
    assert report["build"] == "unresolved"
    assert report["reason"] == {"exit": 2, "kind": "Unresolved", "request": "req42"}
    assert CANARY not in json.dumps(report)


def test_an_unanswered_link_that_uses_the_chains_time_is_unresolved_and_no_build_runs(
    event_queue: CaptureQueue, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = quick(_with_lessons(event_queue, tmp_path), 0.05)
    policy = queue.policy.model_copy(update={"lesson_chain_seconds": 0.3})
    built: list[list[str]] = []

    def step(command: list[str], *_: object) -> CommandResult:
        if command[3] == "build-lessons":
            built.append(command)
            return done_with(BUILT)
        return unanswered("link7")

    monkeypatch.setattr("anamnema.capture_worker.run_command", step)
    report = chain_lessons(("n1",), queue.deployment, policy, time.monotonic() + 30)
    assert report["link"] == "unresolved"
    assert report["link_reason"] == {"exit": 2, "kind": "Unresolved", "request": "link7"}
    assert (report["build"], report["reason"], built) == ("skipped", "no time left", [])


def test_a_refused_lookup_leaves_the_step_unresolved_and_stops_without_resending(
    event_queue: CaptureQueue, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = quick(_with_lessons(event_queue, tmp_path))
    refused = failed_with(
        2, json.dumps({"error": CANARY, "details": {"kind": "Refused", "status": 403}})
    )
    sent: list[list[str]] = []

    def step(command: list[str], *_: object) -> CommandResult:
        if command[3] == "link-concepts":
            return done_with(LINKED)
        sent.append(command)
        return refused if "--request-id" in command else unanswered()

    monkeypatch.setattr("anamnema.capture_worker.run_command", step)
    report = chain_lessons(("n1",), queue.deployment, queue.policy, time.monotonic() + 30)
    assert report["build"] == "unresolved"
    assert report["reason"] == {
        "exit": 2,
        "kind": "Unresolved",
        "request": "req42",
        "lookup": "Refused",
    }
    assert len(sent) == 2 and "--request-id" not in sent[0]
    assert sent[1][-2:] == ["--request-id", "req42"]
    assert CANARY not in json.dumps(report)
