"""Result hook: refused policies and input, branches of the failure text, and the command."""

import argparse
import io
import json
from pathlib import Path
from typing import Any

import pytest
from test_result_hook import NOTES, _asked, _deployment, _event, bearer

from anamnema.hook_session import SessionState, save_session, state_path
from anamnema.result_hook import (
    result_hook_policy,
    result_lines,
    run_result,
    run_result_hook,
)
from anamnema.setup_config import SetupError

__all__ = ["bearer"]


@pytest.mark.parametrize("change", ["timing", "absent", "garbled"])
def test_a_policy_that_is_unreadable_or_whose_request_outlasts_the_hook_is_refused(
    tmp_path: Path, change: str
) -> None:
    path = tmp_path / "result.json"
    if change == "timing":
        data = result_hook_policy().model_dump(mode="json")
        data["request_timeout_seconds"] = data["hook_timeout_seconds"]
        path.write_text(json.dumps(data), encoding="utf-8")
    elif change == "garbled":
        path.write_bytes(b"\xff\xfe")
    with pytest.raises(SetupError, match="invalid result hook policy"):
        result_hook_policy(path)


def test_a_success_whose_stderr_is_not_text_has_no_failure_line() -> None:
    event = {
        "hook_event_name": "PostToolUse",
        "tool_name": "Bash",
        "tool_response": {"stderr": 5},
    }
    assert result_lines(event, result_hook_policy()) == []


@pytest.mark.parametrize("response", [None, ["error: in a list"], 7])
def test_a_failure_whose_output_is_neither_text_nor_an_object_still_reads_its_error(
    response: object,
) -> None:
    event = {
        "hook_event_name": "PostToolUseFailure",
        "tool_name": "Bash",
        "tool_response": response,
        "error": "permission denied",
    }
    assert result_lines(event, result_hook_policy()) == ["permission denied"]


@pytest.mark.parametrize(
    "raw,message",
    [
        (json.dumps(["not", "an", "object"]), "must be an object"),
        (json.dumps({"hook_event_name": "PreToolUse"}), "does not match the result handler"),
        ("x" * 200_000, "exceeds configured bound"),
        ("{not json", "Expecting"),
    ],
)
def test_input_that_is_not_a_tool_result_is_a_visible_notice(
    tmp_path: Path, bearer: None, raw: str, message: str
) -> None:
    asked: list[dict[str, Any]] = []
    policy = result_hook_policy().model_copy(update={"max_input_bytes": 100_000})
    out = run_result(io.StringIO(raw), _deployment(tmp_path), policy, _asked(asked))
    assert message in out["systemMessage"]
    assert asked == []


def test_notes_already_brought_leave_the_failure_without_context(
    tmp_path: Path, bearer: None
) -> None:
    path = state_path(tmp_path / "s", "s1")
    assert path is not None
    save_session(path, SessionState(pushed=("n1", "n2", "n3")))
    asked: list[dict[str, Any]] = []
    out = run_result(
        _event(tmp_path, "PostToolUseFailure", "permission denied"),
        _deployment(tmp_path),
        result_hook_policy(),
        _asked(asked, NOTES),
    )
    assert out == {}
    assert len(asked) == 1


def test_the_command_reports_a_deployment_that_cannot_be_read(tmp_path: Path) -> None:
    args = argparse.Namespace(deployment=tmp_path / "absent.json", result_policy=None)
    out = run_result_hook(args, io.StringIO("{}"))
    assert out["systemMessage"].startswith("Memory notes after this tool skipped:")


def test_the_command_runs_the_hook_on_its_own_deployment(tmp_path: Path) -> None:
    deployment = tmp_path / "deployment.json"
    deployment.write_text(_deployment(tmp_path).model_dump_json(), encoding="utf-8")
    args = argparse.Namespace(deployment=deployment, result_policy=None)
    quiet = _event(tmp_path, "PostToolUse", {"stdout": "all fine", "stderr": ""})
    assert run_result_hook(args, quiet) == {}
