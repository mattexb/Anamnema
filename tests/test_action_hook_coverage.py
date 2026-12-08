"""The action hook's policy file, odd payloads, non-shell tools, odd answers and bad deployment."""

import argparse
import io
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from test_action_hook import _deployment, _payload
from test_action_hook import bearer as bearer

from anamnema.action_hook import (
    ActionHookPolicy,
    action_hook_policy,
    action_of,
    run_action,
    run_action_hook,
)
from anamnema.hook_session import load_session
from anamnema.recall_hook import RecallDeployment
from anamnema.setup_config import SetupError


def policy_json(**changes: Any) -> str:
    return json.dumps({**json.loads(action_hook_policy().model_dump_json()), **changes})


def test_the_service_request_must_end_before_the_hook_does() -> None:
    policy = action_hook_policy()
    slow_policy_json = policy_json(request_timeout_seconds=policy.hook_timeout_seconds)
    with pytest.raises(ValidationError, match="must end before the hook timeout"):
        ActionHookPolicy.model_validate_json(slow_policy_json)


def test_a_policy_file_that_is_missing_or_invalid_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SetupError, match=r"invalid action hook policy \(FileNotFoundError\)"):
        action_hook_policy(tmp_path / "absent.json")
    path = tmp_path / "policy.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(SetupError, match=r"invalid action hook policy \(ValidationError\)"):
        action_hook_policy(path)
    path.write_text(policy_json(max_context_bytes=1234), encoding="utf-8")
    assert action_hook_policy(path).max_context_bytes == 1234


def test_a_hook_input_that_is_not_an_object_is_refused(tmp_path: Path) -> None:
    hook_deployment = _deployment(tmp_path)
    hook_rules = action_hook_policy()
    with pytest.raises(SetupError, match="hook input must be an object"):
        action_of(["PreToolUse"], hook_deployment, hook_rules)


def test_a_tool_that_is_not_the_shell_never_gets_a_gate_warning(
    tmp_path: Path, bearer: None
) -> None:
    def ask(*_args: Any) -> dict[str, Any]:
        return {"lessons": []}

    stream = _payload(tmp_path, "Edit", {"file_path": "/src/a.py", "new_string": "x"})
    assert run_action(stream, _deployment(tmp_path), action_hook_policy(), ask) == {}


def test_an_answer_whose_lists_are_not_lists_records_no_concepts(
    tmp_path: Path, bearer: None
) -> None:
    deployment = RecallDeployment(
        instance="owner", cwd=tmp_path, config=tmp_path / "setup.json", state_dir=tmp_path / "s"
    )

    def ask(*_args: Any) -> dict[str, Any]:
        return {"lessons": [], "advised": "write-code", "fired": {"write-code": 1}}

    stream = _payload(tmp_path, "Bash", {"command": "uv run pytest -q"}, session_id="s1")
    out = run_action(stream, deployment, action_hook_policy(), ask)
    assert out["hookSpecificOutput"]["additionalContext"].startswith("Foreground gate")
    state = load_session(tmp_path / "s" / "s1.recall.json")
    assert state.advised == {}
    assert state.components


def test_a_deployment_that_cannot_be_read_is_a_visible_notice_never_a_failure(
    tmp_path: Path,
) -> None:
    args = argparse.Namespace(deployment=tmp_path / "absent.json", action_policy=None)
    out = run_action_hook(args, io.StringIO("{}"))
    assert out["systemMessage"].startswith("Lessons before this action skipped: invalid recall")
    bad_policy = tmp_path / "policy.json"
    bad_policy.write_text("{}", encoding="utf-8")
    args = argparse.Namespace(deployment=tmp_path / "absent.json", action_policy=bad_policy)
    assert "invalid action hook policy" in run_action_hook(args, io.StringIO("{}"))["systemMessage"]


def test_a_readable_deployment_runs_the_hook(tmp_path: Path) -> None:
    deployment = tmp_path / "recall.json"
    deployment.write_text(_deployment(tmp_path).model_dump_json(), encoding="utf-8")
    args = argparse.Namespace(deployment=deployment, action_policy=None)
    skipped = _payload(tmp_path, "Read", {"file_path": "/x"})
    assert run_action_hook(args, skipped) == {}
