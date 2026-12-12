"""Session paths that reach the memory only through ``anamnema serve``: a failed capture kept
and its local request retired; a compaction snapshot kept, read back and paired; a briefing
subject resolved and a held briefing's selectors read. The client's own settings point the
stores at a port nothing listens on, so only the service can reach them."""

import json
from pathlib import Path
from typing import Any

import pytest
from service_fixtures import free_port
from test_archive_records import client, isolated
from test_capture_queue import job
from test_continuity import snapshot_text
from test_memory_workflow import _cli_options
from test_memory_workflow import memory_workflow as memory_workflow
from test_snapshot_sync import queued

from anamnema.archive_mongo import MongoArchive
from anamnema.capture_archive import (
    FailedCapture,
    MongoCaptureFailures,
    RemoteFailures,
    capture_archive_policy,
)
from anamnema.capture_queue import CaptureQueue
from anamnema.capture_queue_config import CaptureDeployment, capture_queue_policy
from anamnema.cli import main
from anamnema.continuity import Continuity
from anamnema.continuity_config import ContinuityConfig, continuity_policy
from anamnema.memory_client import MemoryClient, Write
from anamnema.remote_cli import resolved_subject, selected_notes
from anamnema.setup_config import SetupError
from anamnema.snapshot_archive import MongoSnapshots, RemoteSnapshots, snapshot_archive_policy

__all__ = ["memory_workflow"]


@pytest.fixture
def served(memory_workflow: Any, tmp_path: Path) -> tuple[str, dict[str, str], Any, MongoArchive]:
    owner, _, engine, encoder, _, _, _, archive = memory_workflow
    options = isolated(
        _cli_options(owner, engine, encoder, archive, tmp_path, typed=True), tmp_path
    )
    return owner, dict(zip(options[0::2], options[1::2], strict=True)), engine, archive


def _queue(owner: str, paths: dict[str, str], tmp_path: Path, service: str | None) -> CaptureQueue:
    deployment = CaptureDeployment(
        instance=owner,
        state_root=tmp_path / "capture-state",
        cwd=tmp_path,
        transcript_roots=(tmp_path / "transcripts",),
        config=Path(paths["--config"]),
        archive_config=Path(paths["--archive-config"]),
        service_config=Path(service) if service else None,
    )
    return CaptureQueue(deployment, capture_queue_policy())


def _failed(queue: CaptureQueue) -> Any:
    request = job(queue)
    queue.enqueue(request)
    queue.failed(request, "configuration_changed")
    return queue.inspect().failed[-1]


def _archive_failure(queue: CaptureQueue, tmp_path: Path, identity: str) -> int:
    path = tmp_path / "capture-deployment.json"
    path.write_text(queue.deployment.model_dump_json(), encoding="utf-8")
    arguments = ["capture-events", "archive-failure", "--deployment", str(path)]
    return main([*arguments, "--job", identity, "--reason", "Investigate the evidence", "--apply"])


def test_a_failed_capture_is_kept_on_the_service_and_its_local_request_retired(
    served: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    owner, paths, _, archive = served
    queue = _queue(owner, paths, tmp_path, paths["--service-config"])
    request = _failed(queue)
    assert _archive_failure(queue, tmp_path, request.id) == 0
    assert json.loads(capsys.readouterr().out)["retired"] is True
    assert not queue.inspect().failed
    kept = MongoCaptureFailures(archive, capture_archive_policy()).get(owner, request.id, request)
    assert kept is not None and kept.job == request
    # Asked again, the service names the archived copy; nothing is kept twice.
    assert _archive_failure(queue, tmp_path, request.id) == 0
    assert json.loads(capsys.readouterr().out)["already_archived"] is True


def test_a_failed_capture_stays_queued_while_the_service_is_down(
    served: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    owner, paths, _, _ = served
    down = json.loads(Path(paths["--service-config"]).read_text(encoding="utf-8"))
    down["bind"]["port"] = free_port()  # nothing listens there
    unreachable = tmp_path / "down-service.json"
    unreachable.write_text(json.dumps(down), encoding="utf-8")
    queue = _queue(owner, paths, tmp_path, str(unreachable))
    request = _failed(queue)
    assert _archive_failure(queue, tmp_path, request.id) == 2
    assert "error" in json.loads(capsys.readouterr().err)
    inspected = queue.inspect()
    # The request is kept as it was, and its own delivery failure queued nothing new.
    assert inspected.failed == (request,)
    assert not inspected.pending and not inspected.history


def test_a_capture_archive_without_the_memory_service_is_refused_before_any_send(
    served: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    owner, paths, _, _ = served
    queue = _queue(owner, paths, tmp_path, None)
    request = _failed(queue)
    assert _archive_failure(queue, tmp_path, request.id) == 2
    assert "needs the deployment's memory service" in capsys.readouterr().err
    assert queue.inspect().failed == (request,)


def test_the_capture_failure_route_keeps_only_the_bearers_own_failure(
    served: Any, tmp_path: Path
) -> None:
    owner, paths, _, _ = served
    remote = client(_options(paths))
    foreign = _queue(owner + "-other", paths, tmp_path, None)
    stranger = _failed(foreign)
    body = {
        "operation": "keep",
        "job_id": stranger.id,
        "job": stranger.model_dump(mode="json"),
        "reason": "not mine",
    }
    with pytest.raises(SetupError, match="HTTP 403"):
        remote.write(remote.service.capture_failure_path, body, Write("foreign1"))
    with pytest.raises(SetupError, match="HTTP 422"):
        remote.write(
            remote.service.capture_failure_path,
            {"operation": "keep", "job_id": stranger.id},
            Write("foreign2"),
        )
    assert RemoteFailures(remote).get(owner, stranger.id, stranger.model_copy()) is None


class Fixed:
    """A client whose every write answers ``answer``: what a service that kept something else,
    or answered something else, would send back."""

    def __init__(self, real: MemoryClient, answer: dict[str, Any]) -> None:
        self.service, self.answer = real.service, answer

    def write(self, *_a: Any) -> dict[str, Any]:
        return self.answer


def test_a_capture_failure_kept_differently_leaves_the_local_request(
    served: Any, tmp_path: Path
) -> None:
    owner, paths, _, _ = served
    failure = FailedCapture(
        instance=owner, job=_failed(_queue(owner, paths, tmp_path, None)), reason="kept elsewhere"
    )
    other: Any = Fixed(client(_options(paths)), {"archived": True, "checksum": "0" * 64})
    with pytest.raises(SetupError, match="kept a different capture failure"):
        RemoteFailures(other).keep(failure)


def _options(paths: dict[str, str]) -> list[str]:
    return [item for pair in paths.items() for item in pair]


def _continuity(owner: str, tmp_path: Path) -> tuple[Continuity, Path]:
    identity = tmp_path / "identity.md"
    identity.write_text("Synthetic assistant. Verify before claiming success.\n", encoding="utf-8")
    config = ContinuityConfig(
        instance=owner, state_root=tmp_path / "managed", identity_files=(identity,)
    )
    path = tmp_path / "continuity.json"
    path.write_text(config.model_dump_json(), encoding="utf-8")
    return Continuity(config, continuity_policy()), path


def _sync(paths: dict[str, str], config: Path) -> int:
    return main(
        [
            "continuity",
            "sync",
            "--session",
            "session-one",
            "--continuity-config",
            str(config),
            "--config",
            paths["--config"],
            "--archive-config",
            paths["--archive-config"],
            "--service-config",
            paths["--service-config"],
            "--apply",
        ]
    )


def test_a_snapshot_is_kept_read_back_and_paired_on_the_service(
    served: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    owner, paths, _, archive = served
    core, config = _continuity(owner, tmp_path)
    spooled = queued(core)
    assert _sync(paths, config) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["inserted"] == 1 and report["removed"] == 1
    assert report["pairing_error"] is None and report["pairs"]["pending"] == 1
    assert not spooled.exists()
    text = snapshot_text(core, body="First state")
    document = MongoSnapshots.document(owner, "session-one", text, "2023-11-14T22:13:20+00:00")
    stored = archive.database[snapshot_archive_policy().collection].find_one(
        {"_id": document["_id"]}
    )
    assert stored is not None and stored["instance"] == owner and stored["text"] == text
    # Sent again under its own id, the same snapshot is not kept twice.
    remote = client(_options(paths))
    body = {k: stored[k] for k in ("session", "text", "written_at")}
    again = remote.write(
        remote.service.snapshot_archive_path,
        {"id": stored["_id"], **body},
        Write("again" + str(stored["_id"])[:8]),
    )
    assert again["inserted"] is False and again["verified"] is True


def test_a_snapshot_under_another_assistants_id_is_refused(served: Any) -> None:
    owner, paths, _, _ = served
    remote = client(_options(paths))
    text = "a snapshot of another assistant"
    other = MongoSnapshots.document(owner + "-other", "s1", text, "2026-01-01T00:00:00+00:00")
    body = {"id": other["_id"], "session": "s1", "text": text, "written_at": other["written_at"]}
    with pytest.raises(SetupError, match="HTTP 403"):
        remote.write(remote.service.snapshot_archive_path, body, Write("othersnap1"))


def test_a_snapshot_answer_that_does_not_match_keeps_the_local_file(served: Any) -> None:
    owner, paths, _, _ = served
    real = client(_options(paths))
    document = MongoSnapshots.document(owner, "s1", "text", "2026-01-01T00:00:00+00:00")
    wrong: Any = Fixed(real, {"id": "0" * 64, "inserted": True, "verified": True})
    with pytest.raises(SetupError, match="kept a different snapshot"):
        RemoteSnapshots(wrong, snapshot_archive_policy()).keep(document)
    with pytest.raises(SetupError, match="no verified answer"):
        RemoteSnapshots(wrong, snapshot_archive_policy()).verify(document, True)
    garbled: Any = Fixed(real, {"unexpected": True})
    with pytest.raises(SetupError, match="not a pairing report"):
        RemoteSnapshots(garbled, snapshot_archive_policy()).pair(owner, "s1")


def test_a_briefing_subject_is_resolved_and_its_selectors_read_on_the_service(
    served: Any,
) -> None:
    owner, paths, engine, _ = served
    remote: MemoryClient = client(_options(paths))
    identity = engine.search(owner, "retention")["notes"][0]["id"]
    found = resolved_subject(remote, "retention")
    assert found.notes == [identity] and found.selectors
    keys = [selector.key for selector in found.selectors]
    assert identity in [note["id"] for note in selected_notes(remote, keys)]
    for wrong in ({}, {"subject": "retention", "selectors": keys}):
        with pytest.raises(SetupError, match="HTTP 422"):
            remote.read(remote.service.brief_resolve_path, wrong)


def test_lesson_and_card_reads_and_a_counterexample_go_to_the_service(
    served: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    _, paths, _, _ = served
    options = _options(paths)
    # Nothing of these is stored for the assistant: each is answered by the service, refused.
    assert main(["lesson", "--lesson", "no-such-lesson", *options]) == 2
    assert main(["card", "--entity", "Nobody Known", *options]) == 2
    against = ["lesson-against", "--lesson", "no-such-lesson", "--note", "no-such-note"]
    against += ["--condition", "when it rains", "--reason", "It held there.", *options]
    assert main(against) == 2  # sent once, refused by the nomination on the service
    errors = capsys.readouterr().err
    assert errors.count("HTTP 403") == 3  # all three were answered over the service


def test_a_snapshot_time_without_its_zone_keeps_nothing_and_the_corrected_one_is_kept(
    served: Any,
) -> None:
    owner, paths, _, archive = served
    remote = client(_options(paths))
    text = "a snapshot first sent with a bad time"
    good = MongoSnapshots.document(owner, "s-time", text, "2026-01-01T10:00:00+00:00")
    body = {"id": good["_id"], "session": "s-time", "text": text}
    for wrong in ("2026-01-01T10:00:00", "yesterday"):
        with pytest.raises(SetupError, match="HTTP 422"):
            remote.write(
                remote.service.snapshot_archive_path,
                {**body, "written_at": wrong},
                Write("badtime" + str(len(wrong))),
            )
    collection = archive.database[snapshot_archive_policy().collection]
    assert collection.find_one({"_id": good["_id"]}) is None
    kept = remote.write(
        remote.service.snapshot_archive_path,
        {**body, "written_at": good["written_at"]},
        Write("goodtime1"),
    )
    assert kept["inserted"] is True and kept["verified"] is True
    stored = collection.find_one({"_id": good["_id"]})
    assert stored is not None and stored["written_at"] == good["written_at"]
