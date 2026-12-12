"""Capture deployment and queue policy refuse unsafe paths, modes, names and protocols."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from anamnema.capture_queue_config import (
    CaptureDeployment,
    CaptureQueuePolicy,
    capture_deployment,
    capture_queue_policy,
)
from anamnema.setup_config import SetupError


def deployment(tmp_path: Path, **changes: Any) -> CaptureDeployment:
    values: dict[str, Any] = {
        "instance": "fixture",
        "state_root": tmp_path / "state",
        "cwd": tmp_path,
        "transcript_roots": (tmp_path / "transcripts",),
        "config": tmp_path / "setup.json",
    }
    return CaptureDeployment(**{**values, **changes})


@pytest.mark.parametrize(
    "changes",
    [
        {"transcript_roots": ()},
        {"config": Path("setup.json")},
        {"state_root": Path("/")},
        {"transcript_roots": (Path("/"),)},
    ],
)
def test_capture_paths_must_be_explicit_absolute_and_not_the_root(tmp_path, changes):
    with pytest.raises(ValidationError, match="explicit absolute non-root paths"):
        deployment(tmp_path, **changes)


def test_a_path_holding_a_line_break_is_refused(tmp_path):
    with pytest.raises(ValidationError, match="fit single lines"):
        deployment(tmp_path, archive_config=tmp_path / "archive\nconfig.json")


def test_a_path_below_a_symlink_is_refused(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(ValidationError, match="symlink ancestors"):
        deployment(tmp_path, archive_config=link / "archive.json")


def test_a_transcript_below_a_symlink_inside_a_root_is_refused_at_every_read(tmp_path):
    roots = tmp_path / "transcripts"
    roots.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (roots / "linked").symlink_to(elsewhere, target_is_directory=True)
    configured = deployment(tmp_path)
    with pytest.raises(SetupError, match="symlink ancestors"):
        configured.check_transcript(roots / "linked" / "session.jsonl")
    configured.check_transcript(roots / "session.jsonl")
    with pytest.raises(SetupError, match="outside configured roots"):
        configured.check_transcript(tmp_path / "session.jsonl")


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"directory_mode": 0o755}, "owner-only"),
        ({"file_mode": 0o644}, "owner-only"),
        ({"temporary_prefix": "tmp"}, "reserved local name"),
        ({"state_file": "../state.json"}, "distinct safe basenames"),
        ({"native_events": {"stop": "Stop"}}, "incomplete"),
        ({"poll_seconds": 1000.0}, "incomplete"),
        ({"lock_poll_seconds": 1000.0}, "incomplete"),
    ],
)
def test_an_unsafe_queue_policy_is_refused(changes, message):
    data = capture_queue_policy().model_dump(mode="json")
    with pytest.raises(ValidationError, match=message):
        CaptureQueuePolicy.model_validate({**data, **changes})


def test_journal_and_lock_names_must_be_distinct_and_outside_the_temporary_prefix():
    data = capture_queue_policy().model_dump(mode="json")
    same = {**data, "lock_file": data["state_file"]}
    with pytest.raises(ValidationError, match="distinct safe basenames"):
        CaptureQueuePolicy.model_validate(same)
    reserved = {**data, "worker_lock_file": data["temporary_prefix"] + "-worker.lock"}
    with pytest.raises(ValidationError, match="distinct safe basenames"):
        CaptureQueuePolicy.model_validate(reserved)


def test_the_queue_policy_reports_the_job_deadline_as_its_transport_timeout():
    policy = capture_queue_policy()
    assert policy.timeout_seconds == policy.job_timeout_seconds


@pytest.mark.parametrize("content", [None, b"\xff\xfe", b'{"unknown": 1}'])
def test_unreadable_policy_and_deployment_files_are_refused(tmp_path, content):
    path = tmp_path / "file.json"
    if content is not None:
        path.write_bytes(content)
    with pytest.raises(SetupError, match="invalid capture queue policy"):
        capture_queue_policy(path)
    with pytest.raises(SetupError, match="invalid capture deployment"):
        capture_deployment(path)


def test_a_capture_deployment_naming_a_local_lesson_model_is_refused(tmp_path):
    with pytest.raises(ValidationError, match="lesson_model_file"):
        deployment(tmp_path, lesson_model_file=tmp_path / "model.json")
