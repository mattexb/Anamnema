"""The loop-check command and its detached start at a compaction."""

import argparse
import json
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from service_fixtures import remote
from test_graph import note

from anamnema.loop_cli import add_loop_arguments
from anamnema.loop_start import start_loop_check
from anamnema.recall_hook import RecallDeployment
from anamnema.setup_config import SetupError


def _deployment_file(tmp_path: Path, owner: str, **changes: Any) -> Path:
    deployment = RecallDeployment(
        instance=owner, cwd=tmp_path, config=tmp_path / "setup.json", **changes
    )
    path = tmp_path / "recall.json"
    path.write_text(deployment.model_dump_json(), encoding="utf-8")
    return path


def _args(**values: Any) -> argparse.Namespace:
    base: dict[str, Any] = {"command": "loop-check", "day": None, "session": None}
    return argparse.Namespace(**{**base, "transcript": None, **values})


def run_loop_check(args: argparse.Namespace, graph: Any) -> dict[str, Any]:
    """``anamnema loop-check`` as the command line runs it: its reads go through the service."""
    return remote(graph, args)


def test_arguments_require_the_deployment_and_the_reports_folder() -> None:
    parser = argparse.ArgumentParser()
    add_loop_arguments(parser)
    parsed = parser.parse_args(
        ["--deployment", "/d.json", "--reports", "/r", "--day", "2026-11-28", "--session", "s"]
    )
    assert parsed.deployment == Path("/d.json")
    assert parsed.day == "2026-11-28"
    with pytest.raises(SystemExit):
        parser.parse_args(["--deployment", "/d.json"])


def test_a_deployment_of_another_instance_or_without_state_is_refused(
    graph: Any, tmp_path: Path
) -> None:
    other = _deployment_file(tmp_path, "someone-else", state_dir=tmp_path)
    args = _args(instance="owner", deployment=other, reports=tmp_path / "r", day="2026-11-28")
    with pytest.raises(SetupError, match="state_dir"):
        run_loop_check(args, graph)
    stateless = _deployment_file(tmp_path, "owner")
    args = _args(instance="owner", deployment=stateless, reports=tmp_path / "r", day="2026-11-28")
    with pytest.raises(SetupError, match="state_dir"):
        run_loop_check(args, graph)


def test_neither_a_day_nor_a_session_with_its_transcript_is_refused(
    graph: Any, tmp_path: Path
) -> None:
    deployment = _deployment_file(tmp_path, "owner", state_dir=tmp_path)
    for extra in ({}, {"session": "s1"}, {"transcript": tmp_path / "t.jsonl"}):
        args = _args(instance="owner", deployment=deployment, reports=tmp_path / "r", **extra)
        with pytest.raises(SetupError, match="--day, or --session"):
            run_loop_check(args, graph)


def test_a_day_is_recorded_and_written_to_the_reports(graph: Any, tmp_path: Path) -> None:
    owner = "loopcli-" + uuid.uuid4().hex[:12]
    graph.put(owner, (note(owner, "n1", kind="failure", text="The gate ran twice."),))
    deployment = _deployment_file(tmp_path, owner, state_dir=tmp_path)
    reports = tmp_path / "reports"
    today = datetime.now().astimezone().date()
    args = _args(instance=owner, deployment=deployment, reports=reports, day=today.isoformat())
    result = run_loop_check(args, graph)
    written = Path(result["written_to"])
    assert written.parent == reports
    assert written.exists()
    assert json.loads(written.read_text())["label"] == result["label"]


def test_a_session_window_is_recorded_from_its_transcript(graph: Any, tmp_path: Path) -> None:
    owner = "loopcli-" + uuid.uuid4().hex[:12]
    transcript = tmp_path / "t.jsonl"
    transcript.write_text(
        json.dumps({"timestamp": "2026-01-01T08:00:00Z"}) + "\n", encoding="utf-8"
    )
    deployment = _deployment_file(tmp_path, owner, state_dir=tmp_path)
    args = _args(
        instance=owner,
        deployment=deployment,
        reports=tmp_path / "reports",
        session="s1",
        transcript=transcript,
    )
    result = run_loop_check(args, graph)
    assert Path(result["written_to"]).exists()


def test_no_reports_folder_means_no_start(tmp_path: Path) -> None:
    deployment = RecallDeployment(instance="o", cwd=tmp_path, config=tmp_path / "s.json")
    assert not start_loop_check(deployment, tmp_path / "d.json", "s1", tmp_path / "t.jsonl")
    assert not (tmp_path / "s1.loop-check.log").exists()


def test_a_compaction_starts_the_check_detached_with_the_store_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[dict[str, Any]] = []
    real = subprocess.Popen

    def record_start(command: list[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        started.append({"command": command, **kwargs})
        return real(
            [sys.executable, "-c", "pass"], stdin=subprocess.DEVNULL, stdout=kwargs["stdout"]
        )

    monkeypatch.setattr(subprocess, "Popen", record_start)
    reports = tmp_path / "reports"
    deployment = RecallDeployment(
        instance="owner",
        cwd=tmp_path,
        config=tmp_path / "setup.json",
        archive_config=tmp_path / "archive.json",
        memory_config=tmp_path / "memory.json",
        loop_reports=reports,
    )
    assert start_loop_check(deployment, tmp_path / "d.json", "s1", tmp_path / "t.jsonl")
    command = started[0]["command"]
    assert command[:4] == [sys.executable, "-m", "anamnema", "loop-check"]
    for flag, value in (
        ("--archive-config", tmp_path / "archive.json"),
        ("--memory-config", tmp_path / "memory.json"),
        ("--reports", reports),
        ("--session", "s1"),
    ):
        assert command[command.index(flag) + 1] == str(value)
    assert started[0]["start_new_session"] is True
    log = reports / "s1.loop-check.log"
    assert log.exists()
    assert log.stat().st_mode & 0o777 == 0o600


def test_the_start_omits_the_archive_config_a_deployment_lacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[list[str]] = []

    def record_start(command: list[str], **kwargs: Any) -> None:
        started.append(command)

    monkeypatch.setattr(subprocess, "Popen", record_start)
    deployment = RecallDeployment(
        instance="owner",
        cwd=tmp_path,
        config=tmp_path / "s.json",
        memory_config=tmp_path / "m.json",
        loop_reports=tmp_path / "r",
    )
    assert start_loop_check(deployment, tmp_path / "d.json", "s2", tmp_path / "t.jsonl")
    assert "--archive-config" not in started[0]
    assert "--memory-config" in started[0]
