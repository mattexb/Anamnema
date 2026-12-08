"""The dispatcher: each command reaches its own runner and exits by what the runner returned."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from anamnema import cli

HOOKS = {
    "recall-hook": "prompt",
    "action-hook": "pre-tool",
    "result-hook": "post-tool",
    "window-hook": "session-start",
    "review-hook": "stop",
}


def recording(answer: Any, seen: list[Any]) -> Callable[..., Any]:
    def run(*arguments: Any) -> Any:
        seen.append(arguments)
        return answer

    return run


def commands(folder: Path) -> dict[str, list[str]]:
    config, deployment = str(folder / "config.json"), str(folder / "deployment.json")
    return {
        "web-run": ["web-run", "--web-dir", str(folder / "web")],
        "web-rescue": ["web-rescue", "--web-dir", str(folder / "web")],
        "link-entities": ["link-entities", "--instance", "fixture"],
        "rebuild-session": [
            "rebuild-session",
            "--finish-config",
            config,
            "--generation",
            "7",
            "--session",
            "s1",
        ],
        "usage": ["usage", "--log-file", str(folder / "hooks.log")],
        "flag": ["flag", "--deployment", deployment, "--note", "n1", "--reason", "Looks wrong"],
        "install": ["install"],
        "web-extract": [
            "web-extract",
            "--web-dir",
            str(folder / "web"),
            "--facts-dir",
            str(folder / "facts"),
            "--judge-config",
            config,
        ],
        "nightly": ["nightly", "--finish-config", config],
        "briefing-refresh": ["briefing-refresh", "--deployment", deployment],
        "web-capture": ["web-capture", "--web-dir", str(folder / "web")],
    }


@pytest.mark.parametrize(
    ("command", "runner", "answer", "code"),
    [
        ("web-run", "run_web_run", {"stored": 2}, 0),
        ("web-rescue", "run_web_rescue", {"failed": []}, 0),
        ("link-entities", "run_link_entities", {"linked": 3}, 0),
        ("rebuild-session", "run_rebuild_session", {"rebuilt": 1}, 0),
        ("usage", "run_usage", {"hooks": {}}, 0),
        ("flag", "run_flag", {"flagged": True}, 0),
        ("install", "run_install", {"changed": False}, 0),
        ("web-extract", "run_web_extract", {"failed": 0}, 0),
        ("web-extract", "run_web_extract", {"failed": 2}, 2),
        ("nightly", "run_nightly", {"failed": []}, 0),
        ("nightly", "run_nightly", {"failed": ["link"]}, 2),
    ],
)
def test_a_command_prints_what_its_runner_returned_and_exits_by_its_failures(
    command: str,
    runner: str,
    answer: dict[str, Any],
    code: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: list[Any] = []
    monkeypatch.setattr(cli, runner, recording(answer, seen))
    assert cli.main(commands(tmp_path)[command]) == code
    assert json.loads(capsys.readouterr().out) == answer
    assert len(seen) == 1
    assert seen[0][0].command == command


@pytest.mark.parametrize("command", sorted(HOOKS))
def test_each_hook_runs_under_its_own_event_and_time_bound(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: list[Any] = []
    monkeypatch.setattr(cli, "hook_bound", lambda args: 2.5)
    monkeypatch.setattr(cli, "timed_hook", recording({"hook": command}, seen))
    assert cli.main([command, "--deployment", str(tmp_path / "deployment.json")]) == 0
    assert json.loads(capsys.readouterr().out) == {"hook": command}
    arguments = seen[0]
    assert arguments[1] == HOOKS[command]
    assert arguments[4] == 2.5


def test_the_web_capture_hook_reads_the_session_input_and_starts_its_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[Any] = []
    monkeypatch.setattr(cli, "run_web_capture", recording({}, seen))
    assert cli.main(commands(tmp_path)["web-capture"]) == 0
    assert json.loads(capsys.readouterr().out) == {}
    assert seen[0][0].web_dir == tmp_path / "web"


def test_the_briefing_refresh_hook_receives_the_hook_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[Any] = []
    monkeypatch.setattr(cli, "run_briefing_refresh", recording({"delivered": 0}, seen))
    assert cli.main(commands(tmp_path)["briefing-refresh"]) == 0
    assert json.loads(capsys.readouterr().out) == {"delivered": 0}
    assert len(seen[0]) == 2


def test_a_declined_wizard_review_saves_no_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "collect", lambda config, questions: config)
    monkeypatch.setattr(cli.assistant_questions, "ask", lambda questions: {})
    monkeypatch.setattr(cli, "review", lambda config, questions, save: False)
    target = tmp_path / "answers.json"
    code = cli.main(["setup", "--wizard", "--save", str(target)])
    assert code in (0, 2)
    assert json.loads(capsys.readouterr().out)["answers_saved"] is False
    assert not target.exists()
