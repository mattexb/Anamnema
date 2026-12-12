"""Capture worker: files passed to the lesson step, deadlines, a vanished transcript, a drain."""

import time
from pathlib import Path

import pytest
from test_capture_events import event_queue as event_queue
from test_capture_events import payload, write_record
from test_capture_lesson_step import LINKED, _capture_report, _with_lessons, done_with

from anamnema import capture_worker
from anamnema.capture_events import request_from_event
from anamnema.capture_worker import CapturePending, chain_lessons, drain_capture, execute_job
from anamnema.setup_config import SetupError, load_config

LESSON_FILES = (
    "archive_config",
    "memory_config",
    "search_config",
    "speech_config",
    "extraction_config",
    "lessons_config",
)


def test_the_lesson_step_gets_each_configuration_file_the_deployment_names(
    event_queue, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = _with_lessons(event_queue, tmp_path)
    named = {field: tmp_path / f"{field}.json" for field in LESSON_FILES}
    deployment = queue.deployment.model_copy(update=named)
    commands: list[list[str]] = []

    def step(command: list[str], *_: object):
        commands.append(command)
        return done_with({"status": "success", "lessons": [], "unresolved": []})

    monkeypatch.setattr("anamnema.capture_worker.run_command", step)
    report = chain_lessons(("n1",), deployment, queue.policy, time.monotonic() + 30)
    assert report["build"] == "done"
    assert len(commands) == 2
    for command in commands:
        for field, path in named.items():
            option = "--" + field.replace("_", "-")
            assert command[command.index(option) + 1] == str(path)


def test_a_link_step_that_uses_up_the_time_leaves_no_time_to_place(
    event_queue, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = _with_lessons(event_queue, tmp_path)
    verbs: list[str] = []

    def slow(command: list[str], *_: object):
        verbs.append(command[3])
        time.sleep(0.2)
        return done_with(LINKED)

    monkeypatch.setattr("anamnema.capture_worker.run_command", slow)
    report = chain_lessons(("n1",), queue.deployment, queue.policy, time.monotonic() + 0.1)
    assert report == {"notes": 1, "link": "done", "build": "skipped", "reason": "no time left"}
    assert verbs == ["link-concepts"]


def test_a_transcript_that_vanished_stays_pending_as_invalid(event_queue) -> None:
    queue = event_queue
    job = request_from_event(payload(queue), "stop", queue.deployment, queue.policy)
    assert job is not None
    write_record(job.transcript, "fact: A queued note.")
    job.transcript.unlink()
    monotonic = time.monotonic()
    with pytest.raises(CapturePending) as pending:
        execute_job(job, queue.deployment, queue.policy, monotonic + 30)
    assert pending.value.category == "invalid_transcript"


def test_a_deadline_that_passed_while_waiting_leaves_the_job_pending(event_queue) -> None:
    queue = event_queue
    job, _ = _capture_report(queue, [])
    started_at = time.monotonic()
    with pytest.raises(CapturePending) as pending:
        execute_job(job, queue.deployment, queue.policy, started_at - 1)
    assert pending.value.category == "deadline"


@pytest.mark.parametrize("answer", ["fail", "not json"])
def test_a_child_that_fails_or_answers_badly_leaves_the_job_pending(
    event_queue, monkeypatch: pytest.MonkeyPatch, answer: str
) -> None:
    queue = event_queue
    job, _ = _capture_report(queue, [])

    def worker(command: list[str], *_: object) -> str:
        if answer == "fail":
            raise SetupError("child refused")
        return answer

    monkeypatch.setattr("anamnema.capture_worker.run_worker", worker)
    started_at = time.monotonic()
    with pytest.raises(CapturePending) as pending:
        execute_job(job, queue.deployment, queue.policy, started_at + 30)
    assert pending.value.category == "capture_failed"


def test_a_configuration_changed_while_the_child_ran_leaves_the_job_pending(
    event_queue, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = event_queue
    job, report = _capture_report(queue, [])
    changed = load_config().model_copy(update={"backend": "cpu"})

    def worker(command: list[str], *_: object) -> str:
        queue.deployment.config.write_text(changed.model_dump_json(), encoding="utf-8")
        return report

    monkeypatch.setattr("anamnema.capture_worker.run_worker", worker)
    started_at = time.monotonic()
    with pytest.raises(CapturePending) as pending:
        execute_job(job, queue.deployment, queue.policy, started_at + 30)
    assert pending.value.category == "configuration_changed"


def test_a_drain_that_starts_past_its_deadline_takes_no_job(event_queue) -> None:
    queue = event_queue
    job, _ = _capture_report(queue, [])
    queue.enqueue(job)
    report = drain_capture(queue, deadline=time.monotonic() - 1)
    assert report["completed"] == 0
    assert report["failed"] == 0
    assert report["pending"] == 1
    assert report["worker_budget_exhausted"] is True


def test_a_retried_job_looks_its_parts_up_and_finishes_them(event_queue) -> None:
    """The child gets the worker's own journal and, on a retry, --finish."""
    data = {**payload(event_queue), "hook_event_name": event_queue.policy.native_events["stop"]}
    job = request_from_event(data, "stop", event_queue.deployment, event_queue.policy)
    assert job is not None
    first = capture_worker._command(job, event_queue.deployment)  # pyright: ignore[reportPrivateUsage]
    again = capture_worker._command(job.model_copy(update={"attempts": 1}), event_queue.deployment)  # pyright: ignore[reportPrivateUsage]
    journal = str(event_queue.deployment.state_root / "journal")
    assert first[first.index("--journal-dir") + 1] == journal
    assert "--finish" not in first and "--finish" in again
