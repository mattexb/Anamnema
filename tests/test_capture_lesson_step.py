"""The lesson step after a capture: no lesson waits for a night run."""

import json
import time
from pathlib import Path

import pytest
from test_capture_events import event_queue as event_queue
from test_capture_events import payload, write_record

from anamnema.archive_models import digest
from anamnema.capture_events import prepare_job, request_from_event
from anamnema.capture_queue import CaptureQueue
from anamnema.capture_worker import chain_lessons, execute_job
from anamnema.snapshot_worker import CommandResult


def _capture_report(queue: CaptureQueue, owed: list[str]) -> tuple[object, str]:
    job = request_from_event(payload(queue), "stop", queue.deployment, queue.policy)
    assert job is not None
    write_record(job.transcript, "fact: A queued note.")
    prepared = prepare_job(job, queue.deployment)
    report = {
        "mode": "apply",
        "marks": 1,
        "sources_verified": True,
        "source_marks_digest": digest([mark.id for mark in prepared.marks]),
        "notes_model_calls": 0,
        "inserted": 1,
        "lesson_notes": owed,
    }
    return job, json.dumps(report)


def done_with(output: object) -> CommandResult:
    """A lesson-chain child that exits 0 with ``output`` as its JSON."""
    body = json.dumps(output).encode()
    return CommandResult(0, body)


def failed_with(code: int, stderr: str) -> CommandResult:
    """A lesson-chain child that exits ``code`` with ``stderr``."""
    said = stderr.encode()
    return CommandResult(code, b"", said)


BUILT = {"status": "success", "lessons": [{"id": "l1"}], "unresolved": []}
LINKED = {"status": "complete", "mode": "apply", "notes": 2, "calls": [{"notes": 2}]}
CANARY = "private-canary-words"


def _with_lessons(queue: CaptureQueue, tmp_path: Path) -> CaptureQueue:
    service = tmp_path / "service.json"
    service.write_text("{}", encoding="utf-8")
    deployment = queue.deployment.model_copy(update={"service_config": service})
    return CaptureQueue(deployment, queue.policy)


def test_a_capture_places_its_own_advice_notes_at_once(
    event_queue: CaptureQueue, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = _with_lessons(event_queue, tmp_path)
    job, report = _capture_report(queue, ["n1", "n2"])
    commands: list[list[str]] = []

    def worker(command: list[str], *_: object) -> str:
        commands.append(command)
        return report

    def step(command: list[str], *_: object) -> CommandResult:
        commands.append(command)
        return done_with(BUILT if command[3] == "build-lessons" else LINKED)

    monkeypatch.setattr("anamnema.capture_worker.run_worker", worker)
    monkeypatch.setattr("anamnema.capture_worker.run_command", step)
    done = execute_job(job, queue.deployment, queue.policy, time.monotonic() + 30)
    assert [c[3] for c in commands] == ["capture", "link-concepts", "build-lessons"]
    link = commands[1]
    assert link[link.index("--notes") + 1 :] == ["n1", "n2"]
    assert "--apply" in link
    lessons = commands[2]
    assert lessons[lessons.index("--service-config") + 1] == str(queue.deployment.service_config)
    assert "--lesson-model-file" not in lessons and "--model-file" not in link
    assert [lessons[i + 1] for i, a in enumerate(lessons) if a == "--note"] == ["n1", "n2"]
    assert done["lesson_step"] == {
        "notes": 2,
        "link": "done",
        "build": "done",
        "lessons_written": 1,
        "unresolved": 0,
        "already_judged": 0,
        "judge_again": 0,
        "refused": 0,
        "held_back": 0,
        "membership": "not read here",
    }
    assert "lesson_notes" not in done
    assert done["inserted"] == 1


def test_a_failed_lesson_step_leaves_the_capture_complete_and_the_notes_pending(
    event_queue: CaptureQueue, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = _with_lessons(event_queue, tmp_path)
    job, report = _capture_report(queue, ["n1"])
    line = {
        "error": f"judge prompt quoting {CANARY}",
        "details": {"kind": "JudgePromptError", "bytes": 78057, "limit": 65536},
    }
    monkeypatch.setattr("anamnema.capture_worker.run_worker", lambda *_: report)
    monkeypatch.setattr(
        "anamnema.capture_worker.run_command",
        lambda *_: failed_with(2, f"a line that is not JSON {CANARY}\n" + json.dumps(line)),
    )
    done = execute_job(job, queue.deployment, queue.policy, time.monotonic() + 30)
    reason = {"exit": 2, "kind": "JudgePromptError", "bytes": 78057, "limit": 65536}
    assert done["lesson_step"] == {
        "notes": 1,
        "link": "failed",
        "link_reason": reason,
        "build": "failed",
        "reason": reason,
    }
    assert CANARY not in json.dumps(done)
    assert done["inserted"] == 1


def test_without_a_lesson_model_an_owed_note_or_time_no_lesson_step_runs(
    event_queue: CaptureQueue, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = event_queue
    deployed = _with_lessons(event_queue, tmp_path).deployment
    monkeypatch.setattr(
        "anamnema.capture_worker.run_command",
        lambda *_: pytest.fail("no child may start"),
    )
    deadline = time.monotonic() + 30
    skipped = {"link": "skipped", "build": "skipped"}
    assert chain_lessons(("n1",), queue.deployment, queue.policy, deadline) == {
        "notes": 1,
        **skipped,
        "reason": "no memory service deployed",
    }
    assert chain_lessons((), queue.deployment, queue.policy, deadline)["notes"] == 0
    assert chain_lessons(("n1",), deployed, queue.policy, time.monotonic() - 1) == {
        "notes": 1,
        **skipped,
        "reason": "worker deadline reached",
    }


def test_through_the_service_the_lesson_steps_run_on_its_models(
    event_queue: CaptureQueue, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = tmp_path / "service.json"
    service.write_text("{}", encoding="utf-8")
    deployment = event_queue.deployment.model_copy(update={"service_config": service})
    commands: list[list[str]] = []

    def step(command: list[str], *_: object) -> CommandResult:
        commands.append(command)
        return done_with({"status": "success", "lessons": [], "unresolved": []})

    monkeypatch.setattr("anamnema.capture_worker.run_command", step)
    report = chain_lessons(("n1",), deployment, event_queue.policy, time.monotonic() + 30)
    assert report["build"] == "done" and report["lessons_written"] == 0
    assert [c[3] for c in commands] == ["link-concepts", "build-lessons"]
    for command in commands:
        assert command[command.index("--service-config") + 1] == str(service)
        assert "--model-file" not in command and "--lesson-model-file" not in command


def test_a_partial_link_reports_its_failed_calls_by_class_only(
    event_queue: CaptureQueue, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deployment = _with_lessons(event_queue, tmp_path).deployment
    partial = {
        **LINKED,
        "status": "partial",
        "calls": [
            {"notes": 1},
            {"error": CANARY, "error_details": {"kind": "JudgeWorkerError", "note": CANARY}},
            {"error": CANARY},
        ],
    }
    built = {
        **BUILT,
        "lessons": [],
        "unresolved": ["n1"],
        "already_judged": ["n2"],
        "refused": [CANARY],
    }

    def step(command: list[str], *_: object) -> CommandResult:
        output = built if command[3] == "build-lessons" else partial
        return done_with(output)

    monkeypatch.setattr("anamnema.capture_worker.run_command", step)
    report = chain_lessons(
        ("n1", "n2", CANARY), deployment, event_queue.policy, time.monotonic() + 30
    )
    assert report["link"] == "partial"
    assert report["link_failed_calls"] == 2
    assert report["link_reason"] == {"kind": "JudgeWorkerError"}
    assert (report["build"], report["lessons_written"], report["unresolved"]) == ("done", 0, 1)
    assert report["already_judged"] == 1
    assert report["refused"] == 1
    assert report["membership"] == "not read here"
    assert CANARY not in json.dumps(report)


@pytest.mark.parametrize(
    "link",
    [
        b"not json",
        b"{}",
        json.dumps({"calls": []}).encode(),
        json.dumps({**LINKED, "mode": "x"}).encode(),
    ],
)
def test_a_link_answer_that_is_not_the_typed_report_is_unknown_never_done(
    event_queue: CaptureQueue, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, link: bytes
) -> None:
    deployment = _with_lessons(event_queue, tmp_path).deployment

    def step(command: list[str], *_: object) -> CommandResult:
        return CommandResult(0, link) if command[3] == "link-concepts" else done_with(BUILT)

    monkeypatch.setattr("anamnema.capture_worker.run_command", step)
    report = chain_lessons(("n1",), deployment, event_queue.policy, time.monotonic() + 30)
    assert report["link"] == "unknown" and report["build"] == "done"


@pytest.mark.parametrize(
    "answer,build,reason",
    [
        (failed_with(1, f"plain {CANARY}\n"), "failed", {"exit": 1, "kind": "other"}),
        (
            failed_with(2, json.dumps({"error": CANARY, "details": {"kind": CANARY}})),
            "failed",
            {"exit": 2, "kind": "other"},
        ),
        (
            failed_with(
                2,
                json.dumps(
                    {
                        "error": CANARY,
                        "details": {
                            "kind": "JudgeAnswerError",
                            "at": f"x {CANARY} y",
                            "bytes": "12",
                            CANARY: 3,
                        },
                    }
                ),
            ),
            "failed",
            {"exit": 2, "kind": "JudgeAnswerError"},
        ),
        (
            failed_with(
                2,
                json.dumps(
                    {
                        "error": CANARY,
                        "details": {"kind": "JudgeAnswerError", "at": "lessons (missing)"},
                    }
                ),
            ),
            "failed",
            {"exit": 2, "kind": "JudgeAnswerError", "at": "lessons (missing)"},
        ),
        (
            done_with({"status": "failed", "note": CANARY}),
            "unknown",
            {"kind": "ValidationError", "at": "status (literal_error)"},
        ),
        (
            done_with({"status": "success", "lessons": CANARY, "unresolved": []}),
            "unknown",
            {"kind": "ValidationError", "at": "lessons (list_type)"},
        ),
        (OSError(CANARY), "failed", {"kind": "OSError"}),
    ],
)
def test_a_failed_lesson_job_names_only_a_known_class_numbers_and_a_schema_path(
    event_queue: CaptureQueue,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    answer: object,
    build: str,
    reason: dict[str, object],
) -> None:
    deployment = _with_lessons(event_queue, tmp_path).deployment

    def step(command: list[str], *_: object) -> CommandResult:
        if command[3] == "link-concepts":
            return done_with(LINKED)
        if isinstance(answer, Exception):
            raise answer
        assert isinstance(answer, CommandResult)
        return answer

    monkeypatch.setattr("anamnema.capture_worker.run_command", step)
    report = chain_lessons(("n1",), deployment, event_queue.policy, time.monotonic() + 30)
    assert (report["link"], report["build"], report["reason"]) == ("done", build, reason)
    assert CANARY not in json.dumps(report)
