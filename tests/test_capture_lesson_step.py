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
from anamnema.setup_config import SetupError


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
        if command[3] == "capture":
            return report
        return json.dumps({"status": "success", "lessons": [{"id": "l1"}], "unresolved": []})

    monkeypatch.setattr("anamnema.capture_worker.run_worker", worker)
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
        "linked": True,
        "placed": True,
        "lessons": 1,
        "unresolved": 0,
    }
    assert "lesson_notes" not in done
    assert done["inserted"] == 1


def test_a_failed_lesson_step_leaves_the_capture_complete_and_the_notes_pending(
    event_queue: CaptureQueue, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = _with_lessons(event_queue, tmp_path)
    job, report = _capture_report(queue, ["n1"])

    def worker(command: list[str], *_: object) -> str:
        if command[3] == "capture":
            return report
        raise SetupError("lesson step timed out")

    monkeypatch.setattr("anamnema.capture_worker.run_worker", worker)
    done = execute_job(job, queue.deployment, queue.policy, time.monotonic() + 30)
    assert done["lesson_step"] == {
        "notes": 1,
        "linked": "SetupError",
        "placed": False,
        "reason": "SetupError",
    }
    assert done["inserted"] == 1


def test_without_a_lesson_model_an_owed_note_or_time_no_lesson_step_runs(
    event_queue: CaptureQueue, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = event_queue
    deployed = _with_lessons(event_queue, tmp_path).deployment
    monkeypatch.setattr(
        "anamnema.capture_worker.run_worker",
        lambda *_: pytest.fail("no child may start"),
    )
    deadline = time.monotonic() + 30
    assert chain_lessons(("n1",), queue.deployment, queue.policy, deadline) == {
        "notes": 1,
        "placed": False,
        "reason": "no memory service deployed",
    }
    assert chain_lessons((), queue.deployment, queue.policy, deadline)["notes"] == 0
    assert chain_lessons(("n1",), deployed, queue.policy, time.monotonic() - 1) == {
        "notes": 1,
        "placed": False,
        "reason": "worker deadline reached",
    }


def test_through_the_service_the_lesson_steps_run_on_its_models(
    event_queue: CaptureQueue, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = tmp_path / "service.json"
    service.write_text("{}", encoding="utf-8")
    deployment = event_queue.deployment.model_copy(update={"service_config": service})
    commands: list[list[str]] = []

    def worker(command: list[str], *_: object) -> str:
        commands.append(command)
        return json.dumps({"status": "success", "lessons": [], "unresolved": []})

    monkeypatch.setattr("anamnema.capture_worker.run_worker", worker)
    report = chain_lessons(("n1",), deployment, event_queue.policy, time.monotonic() + 30)
    assert report["placed"] is True
    assert [c[3] for c in commands] == ["link-concepts", "build-lessons"]
    for command in commands:
        assert command[command.index("--service-config") + 1] == str(service)
        assert "--model-file" not in command and "--lesson-model-file" not in command
