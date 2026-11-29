"""The day's hook runs from the memory log (the source project usage port, alignment feature 14)."""

import argparse
import io
import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from anamnema.recall_hook import RecallDeployment
from anamnema.usage import hook_line, usage_record
from anamnema.usage_cli import run_usage, timed_hook


def test_a_day_of_hook_runs_is_counted(tmp_path: Path) -> None:
    log = tmp_path / "logs" / "memory.log"
    hook_line(log, "prompt", "s1", (1200, 40, ""))
    hook_line(log, "prompt", "s1", (0, 10, ""))
    hook_line(log, "pre-tool", "s1", (0, 0, "Lessons before this action skipped: timed out"))
    hook_line(log, "stop", "s1", (0, 0, "Memory turn review failed: no service"))
    found = usage_record(log.read_text().splitlines(), date.today())
    assert found["hooks"]["prompt"]["done"] == 2
    assert found["hooks"]["prompt"]["context_chars"] == 1200
    assert found["hooks"]["prompt"]["ms"] == {"median": 25.0, "p90": 40, "max": 40}
    assert found["hooks"]["pre-tool"]["skipped"] == 1
    assert found["hooks"]["stop"]["failed"] == 1
    args = argparse.Namespace(log_file=log, day=None)
    assert run_usage(args)["line"].endswith("1200 characters of context added")
    assert usage_record(log.read_text().splitlines(), date(2020, 1, 1))["hooks"] == {}


def test_a_hook_run_is_timed_and_logged_without_changing_its_answer(tmp_path: Path) -> None:
    log = tmp_path / "memory.log"
    deployment = tmp_path / "recall.json"
    deployment.write_text(
        RecallDeployment(
            instance="aura", cwd=tmp_path, config=tmp_path / "setup.json", log_file=log
        ).model_dump_json()
    )

    def runner(_args: argparse.Namespace, stream: Any) -> dict[str, Any]:
        assert json.loads(stream.read())["session_id"] == "s1"
        context = {"hookEventName": "UserPromptSubmit", "additionalContext": "x" * 30}
        return {"hookSpecificOutput": context, "systemMessage": "memory: 1 note"}

    args = argparse.Namespace(deployment=deployment)
    stream = io.StringIO(json.dumps({"session_id": "s1"}))
    answer = timed_hook(args, "prompt", runner, stream, 1000)
    assert answer["systemMessage"] == "memory: 1 note"  # a turn line is not a problem
    line = log.read_text().splitlines()[0]
    assert " [INFO] hook prompt session=s1 context_chars=30 ms=" in line
    assert log.stat().st_mode & 0o777 == 0o600


def test_the_wrapper_reads_within_the_hooks_bound(tmp_path: Path) -> None:
    """The hook still sees an overlong input and refuses it."""
    seen: list[int] = []

    def runner(_args: argparse.Namespace, stream: Any) -> dict[str, Any]:
        seen.append(len(stream.read()))
        return {}

    args = argparse.Namespace(deployment=tmp_path / "absent.json")
    timed_hook(args, "prompt", runner, io.StringIO("x" * 5000), 100)
    assert seen == [101]


def test_the_loop_check_starts_with_the_stores_memory_config(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """The store's own labels and bounds, and a private log."""
    from anamnema import loop_start

    started: list[list[str]] = []

    class Job:
        def __init__(self, command: list[str], **_kwargs: Any) -> None:
            started.append(command)

    monkeypatch.setattr(loop_start.subprocess, "Popen", Job)
    deployment = RecallDeployment(
        instance="aura",
        cwd=tmp_path,
        config=tmp_path / "setup.json",
        memory_config=tmp_path / "memory.json",
        loop_reports=tmp_path / "loops",
    )
    assert loop_start.start_loop_check(deployment, tmp_path / "recall.json", "s1", tmp_path / "t")
    command = started[0]
    assert command[command.index("--memory-config") + 1] == str(tmp_path / "memory.json")
    log = tmp_path / "loops" / "s1.loop-check.log"
    assert log.stat().st_mode & 0o777 == 0o600


def test_loop_reports_without_the_memory_config_is_refused(tmp_path: Path) -> None:
    """The loop check never reads the packaged memory configuration."""
    with pytest.raises(ValidationError, match="loop_reports needs memory_config"):
        RecallDeployment(
            instance="aura", cwd=tmp_path, config=tmp_path / "s.json", loop_reports=tmp_path
        )
