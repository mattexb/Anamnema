"""The compaction hook's policy, binding, refusals and notices; the usage timing wrapper."""

import argparse
import io
import json
from pathlib import Path
from typing import Any

import pytest

from anamnema.action_hook import action_hook_policy
from anamnema.recall_hook import RecallDeployment, recall_policy
from anamnema.result_hook import result_hook_policy
from anamnema.setup_config import SetupError
from anamnema.turn_review import turn_review_policy
from anamnema.usage_cli import hook_bound, run_usage, timed_hook
from anamnema.window_hook import (
    run_window,
    run_window_hook,
    window_binding,
    window_hook_policy,
)


def _deployment(tmp_path: Path, **changes: Any) -> RecallDeployment:
    values: dict[str, Any] = {
        "instance": "aura",
        "cwd": tmp_path,
        "config": tmp_path / "setup.json",
        "state_dir": tmp_path / "state",
    }
    return RecallDeployment(**(values | changes))


def _event(tmp_path: Path, **fields: Any) -> io.StringIO:
    payload = {"source": "compact", "cwd": str(tmp_path), "session_id": "s1"} | fields
    return io.StringIO(json.dumps(payload))


def test_a_window_policy_that_is_missing_or_wrong_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SetupError, match=r"invalid window hook policy \(FileNotFoundError\)"):
        window_hook_policy(tmp_path / "absent.json")
    wrong = tmp_path / "wrong.json"
    wrong.write_text("{}", encoding="utf-8")
    with pytest.raises(SetupError, match=r"invalid window hook policy \(ValidationError\)"):
        window_hook_policy(wrong)


def test_the_binding_is_one_compaction_only_session_start_group(tmp_path: Path) -> None:
    policy = window_hook_policy()
    binding = window_binding(tmp_path / "anamnema", tmp_path / "recall.json", policy)
    assert binding.event == policy.native_event
    assert binding.matcher == policy.compact_source
    assert binding.command == (
        str(tmp_path / "anamnema"),
        "window-hook",
        "--deployment",
        str(tmp_path / "recall.json"),
    )
    relative_executable = Path("anamnema")
    with pytest.raises(SetupError, match="must be absolute"):
        window_binding(relative_executable, tmp_path / "recall.json", policy)
    relative_recall_file = Path("recall.json")
    with pytest.raises(SetupError, match="must be absolute"):
        window_binding(tmp_path / "anamnema", relative_recall_file, policy)


def test_an_event_that_asks_nothing_of_the_hook_changes_nothing(tmp_path: Path) -> None:
    policy = window_hook_policy()
    assert run_window(io.StringIO("[]"), _deployment(tmp_path), policy) == {}
    assert run_window(_event(tmp_path), _deployment(tmp_path, state_dir=None), policy) == {}
    assert run_window(_event(tmp_path, source="startup"), _deployment(tmp_path), policy) == {}
    assert run_window(_event(tmp_path, cwd="elsewhere"), _deployment(tmp_path), policy) == {}
    assert not (tmp_path / "state").exists()


def test_a_compaction_starts_the_windows_loop_check_when_its_transcript_exists(
    tmp_path: Path,
) -> None:
    transcript = tmp_path / "t.jsonl"
    transcript.write_text("", encoding="utf-8")
    event = _event(tmp_path, transcript_path=str(transcript))
    answer = run_window(event, _deployment(tmp_path), window_hook_policy(), tmp_path / "r.json")
    assert answer == {}
    assert not (tmp_path / "loop").exists()


def test_a_bad_event_is_a_visible_notice_and_never_a_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    policy = window_hook_policy()
    huge = io.StringIO("x" * (policy.max_input_bytes + 1))
    answer = run_window(huge, _deployment(tmp_path), policy)
    assert "exceeds configured bound" in answer["systemMessage"]
    assert answer["systemMessage"].startswith("Memory hook state not reset after the compaction")
    broken = run_window(io.StringIO("{not json"), _deployment(tmp_path), policy)
    assert "Memory hook state not reset" in broken["systemMessage"]
    assert "window ERROR" in capsys.readouterr().err


def test_the_command_reports_a_bad_deployment_and_runs_a_good_one(tmp_path: Path) -> None:
    args = argparse.Namespace(window_policy=None, deployment=tmp_path / "absent.json")
    answer = run_window_hook(args, _event(tmp_path))
    assert answer["systemMessage"].startswith("Memory hook state not reset")
    path = tmp_path / "recall.json"
    path.write_text(_deployment(tmp_path).model_dump_json(), encoding="utf-8")
    args = argparse.Namespace(window_policy=None, deployment=path)
    assert run_window_hook(args, _event(tmp_path)) == {}
    assert (tmp_path / "state").is_dir()
    bad_policy = tmp_path / "policy.json"
    bad_policy.write_text("{}", encoding="utf-8")
    args = argparse.Namespace(window_policy=bad_policy, deployment=path)
    assert "invalid window hook policy" in run_window_hook(args, _event(tmp_path))["systemMessage"]


def test_a_log_that_cannot_be_read_is_a_setup_error(tmp_path: Path) -> None:
    args = argparse.Namespace(log_file=tmp_path / "absent.log", day=None)
    with pytest.raises(SetupError, match="the log cannot be read"):
        run_usage(args)


def _timed(tmp_path: Path, deployment: RecallDeployment, raw: str) -> dict[str, Any]:
    path = tmp_path / "recall.json"
    path.write_text(deployment.model_dump_json(), encoding="utf-8")
    args = argparse.Namespace(deployment=path)
    return timed_hook(args, "prompt", lambda _a, _s: {"reason": "held"}, io.StringIO(raw), 1000)


def test_a_deployment_without_a_log_file_logs_nothing(tmp_path: Path) -> None:
    assert _timed(tmp_path, _deployment(tmp_path), "{}") == {"reason": "held"}
    assert list(tmp_path.glob("*.log")) == []


def test_input_that_is_not_json_is_logged_without_a_session(tmp_path: Path) -> None:
    log = tmp_path / "memory.log"
    answer = _timed(tmp_path, _deployment(tmp_path, log_file=log), "not json at all")
    assert answer == {"reason": "held"}
    assert " hook prompt session=- context_chars=4 ms=" in log.read_text(encoding="utf-8")


def test_a_log_that_cannot_be_written_is_reported_and_keeps_the_answer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("a file, not a folder", encoding="utf-8")
    deployment = _deployment(tmp_path, log_file=blocker / "memory.log")
    assert _timed(tmp_path, deployment, "{}") == {"reason": "held"}
    assert "usage log not written" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("command", "option", "loader"),
    [
        ("recall-hook", "recall_policy", recall_policy),
        ("action-hook", "action_policy", action_hook_policy),
        ("result-hook", "result_policy", result_hook_policy),
        ("window-hook", "window_policy", window_hook_policy),
        ("review-hook", "review_policy", turn_review_policy),
    ],
)
def test_each_hook_reads_up_to_its_own_bound_or_the_packaged_one(
    tmp_path: Path, command: str, option: str, loader: Any
) -> None:
    packaged = loader(None).max_input_bytes
    assert hook_bound(argparse.Namespace(command=command)) == packaged
    custom = tmp_path / "policy.json"
    custom.write_text(loader(None).model_copy(update={"max_input_bytes": 77}).model_dump_json())
    assert hook_bound(argparse.Namespace(command=command, **{option: custom})) == 77
    broken = tmp_path / "broken.json"
    broken.write_text("{}", encoding="utf-8")
    assert hook_bound(argparse.Namespace(command=command, **{option: broken})) == packaged


def test_a_compaction_without_a_usable_session_id_changes_no_state(tmp_path: Path) -> None:
    for session in (None, "../escape", ""):
        event = _event(tmp_path, session_id=session)
        assert run_window(event, _deployment(tmp_path), window_hook_policy()) == {}
    assert not (tmp_path / "state").exists()


def test_a_start_says_the_projects_open_items_and_a_placement_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Asked once at any start; the items count as brought, so a prompt does not repeat them."""
    from anamnema import recall_hook
    from anamnema.hook_session import load_session, state_path

    monkeypatch.setattr(recall_hook, "service_bearer", lambda _d, _s: "fixture-bearer")
    asked: list[tuple[str, dict[str, Any]]] = []
    answer = {
        "notes": [{"id": "n1", "text": "Finish the export.", "kind": "open", "said_at": "x"}],
        "unplaced": ["a", "b"],
    }

    def ask(url: str, body: dict[str, Any], _token: str, _policy: Any) -> dict[str, Any]:
        asked.append((url, body))
        return answer

    policy = window_hook_policy().model_copy(
        update={
            "start_kinds": ("open",),
            "placement_kinds": ("failure",),
            "placement_hours": 24.0,
        }
    )
    project = tmp_path / "shop"
    project.mkdir()
    out = run_window(_event(project, source="startup"), _deployment(tmp_path), policy, None, ask)
    context = out["hookSpecificOutput"]["additionalContext"]
    assert context.startswith("Memory placement fault: 2 advice notes")
    assert "Finish the export. (x) [n1]" in context
    assert asked[0][0].endswith("/v1/start")
    assert asked[0][1]["project"] == "shop"
    path = state_path(tmp_path / "state", "s1")
    assert path is not None
    assert load_session(path).pushed == ("n1",)
    again = run_window(_event(project, source="resume"), _deployment(tmp_path), policy, None, ask)
    assert "[n1]" not in again["hookSpecificOutput"]["additionalContext"]
    binding = window_binding(tmp_path / "anamnema", tmp_path / "recall.json", policy)
    assert binding.matcher is None


def test_a_start_the_service_cannot_answer_is_a_visible_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anamnema import recall_hook

    monkeypatch.setattr(recall_hook, "service_bearer", lambda _d, _s: "fixture-bearer")

    def ask(*_args: Any) -> dict[str, Any]:
        raise SetupError("memory service unreachable")

    policy = window_hook_policy().model_copy(update={"start_kinds": ("open",)})
    out = run_window(_event(tmp_path, source="startup"), _deployment(tmp_path), policy, None, ask)
    assert out == {"systemMessage": "Memory open items skipped: memory service unreachable"}


def test_a_start_with_nothing_open_and_no_session_says_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anamnema import recall_hook

    monkeypatch.setattr(recall_hook, "service_bearer", lambda _d, _s: "fixture-bearer")
    answers = [
        {"notes": [], "unplaced": []},
        {"notes": [{"id": "n1", "text": "Open.", "kind": "open", "said_at": "x"}]},
    ]

    def ask(*_args: Any) -> dict[str, Any]:
        answer = answers[0]
        del answers[0]
        return answer

    policy = window_hook_policy().model_copy(
        update={"start_kinds": ("open",), "placement_kinds": ("failure",), "placement_hours": 24.0}
    )
    assert (
        run_window(_event(tmp_path, source="startup"), _deployment(tmp_path), policy, None, ask)
        == {}
    )
    odd = run_window(
        _event(tmp_path, source="startup", session_id="../bad"),
        _deployment(tmp_path),
        policy,
        None,
        ask,
    )
    assert "[n1]" in odd["hookSpecificOutput"]["additionalContext"]
