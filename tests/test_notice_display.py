"""The memory's lines in one colour on the owner's screen, and nothing else touched."""

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from anamnema import oddities, process_start
from anamnema.entrypoint import main
from anamnema.notice_display import (
    HOUSEKEEPING,
    ODDITIES,
    RESET,
    YELLOW,
    Open,
    coloured,
    display,
    paint,
    redraw,
    run_display_hook,
)
from anamnema.setup_config import SetupError
from anamnema.turn_review import display_binding, turn_review_policy

TERMINAL = {"CLAUDE_CODE_ENTRYPOINT": "cli"}
REPLY = (
    "Before, as usual.\n\n",
    "Memory oddities:\n\n",
    "- The note `n_1*` came twice, and **late**.\n",
    "- A card about the wrong person.\n  Its second row.\n\n",
    "memory housekeeping performed\n\nAfter, with `code`.\n- an ordinary item\n",
)


def _batch(delta: str, index: int = 0, final: bool = False, **given: Any) -> dict[str, Any]:
    return {
        "hook_event_name": "MessageDisplay",
        "session_id": "s-1",
        "message_id": "m-1",
        "index": index,
        "final": final,
        "delta": delta,
        **given,
    }


def _shown(payload: dict[str, Any], folder: Path) -> str:
    answer = display(payload, folder, TERMINAL)
    return answer.get("hookSpecificOutput", {}).get("displayContent", payload["delta"])


def test_a_streamed_review_reply_is_coloured_line_by_line_and_ends_with_the_list(
    tmp_path: Path,
) -> None:
    last = len(REPLY) - 1
    shown = [_shown(_batch(d, i, i == last), tmp_path) for i, d in enumerate(REPLY)]
    assert shown == [
        "Before, as usual.\n\n",
        paint("Memory oddities:") + "\n\n",
        "- " + paint("The note n\\_1\\* came twice, and late.") + "\n",
        "- " + paint("A card about the wrong person.") + "\n  " + paint("Its second row.") + "\n\n",
        paint("memory housekeeping performed") + "\n\nAfter, with `code`.\n- an ordinary item\n",
    ]
    assert list(tmp_path.iterdir()) == []


def test_one_whole_message_is_drawn_as_its_batches_are() -> None:
    whole, left = redraw("".join(REPLY), Open("m-1"))
    parts, state = [], Open("m-1")
    for delta in REPLY:
        drawn, state = redraw(delta, state)
        parts.append(drawn)
    assert whole == "".join(parts)
    assert left == state == Open("m-1")


@pytest.mark.parametrize(
    "text",
    [
        "I logged three memory oddities today.\n- one\n",
        "The line `memory housekeeping performed` is the review's.\n",
        "```\nMemory oddities:\n- one\nmemory housekeeping performed\n```\nAfter.\n",
        "~~~~\nmemory housekeeping performed\n~~~\nstill code\n~~~~\n",
        "",
    ],
)
def test_ordinary_text_and_code_are_never_coloured(text: str, tmp_path: Path) -> None:
    assert redraw(text, Open())[0] == text
    assert display(_batch(text, final=True), tmp_path, TERMINAL) == {}


@pytest.mark.parametrize(
    ("line", "shown"),
    [
        ("**Memory oddities:**", paint("Memory oddities:")),
        ("## Memory oddities", "## " + paint("Memory oddities")),
        ("Memory housekeeping performed.", paint("Memory housekeeping performed.")),
    ],
)
def test_markdown_around_a_notice_does_not_hide_it(line: str, shown: str) -> None:
    assert redraw(line, Open())[0] == shown


def test_an_open_fence_is_kept_for_the_next_batch(tmp_path: Path) -> None:
    _shown(_batch("```\n"), tmp_path)
    assert _shown(_batch("memory housekeeping performed\n", 1), tmp_path) == (
        "memory housekeeping performed\n"
    )
    _shown(_batch("```\n", 2), tmp_path)
    assert _shown(_batch("memory housekeeping performed", 3, True), tmp_path) == paint(
        "memory housekeeping performed"
    )


def test_an_open_list_is_private_and_never_reaches_another_message(tmp_path: Path) -> None:
    folder = tmp_path / "display"
    _shown(_batch("Memory oddities:\n"), folder)
    kept = folder / "s-1.display.json"
    assert oct(kept.stat().st_mode & 0o777) == "0o600"
    assert oct(folder.stat().st_mode & 0o777) == "0o700"
    assert "oddities:" not in kept.read_text(encoding="utf-8")
    assert _shown(_batch("- an ordinary item\n", message_id="m-2"), folder) == (
        "- an ordinary item\n"
    )


@pytest.mark.parametrize(
    ("changed", "environment"),
    [
        ({}, {"CLAUDE_CODE_ENTRYPOINT": "sdk-cli"}),
        ({}, {}),
        ({"hook_event_name": "Stop"}, TERMINAL),
        ({"session_id": "../s"}, TERMINAL),
        ({"delta": None}, TERMINAL),
    ],
)
def test_only_the_interactive_terminal_is_coloured(
    changed: dict[str, Any], environment: dict[str, str], tmp_path: Path
) -> None:
    payload = {**_batch("memory housekeeping performed\n"), **changed}
    assert display(payload, tmp_path, environment) == {}


def test_a_problem_leaves_the_original_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "cli")
    blocked = tmp_path / "file"
    blocked.write_text("", encoding="utf-8")
    args = argparse.Namespace(state_dir=blocked)
    assert run_display_hook(args, io.StringIO("not json")) == {}
    assert run_display_hook(args, io.StringIO("[]")) == {}
    assert run_display_hook(args, io.StringIO(json.dumps(_batch("Memory oddities:\n")))) == {}
    assert capsys.readouterr().err.count("display ERROR") == 2


def test_a_hooks_own_message_is_coloured_once_and_line_by_line() -> None:
    told = {"systemMessage": "Recall skipped: x\n\n" + paint("memory: brought 1 note"), "k": 1}
    assert coloured(told) == {
        "systemMessage": paint("Recall skipped: x") + "\n\n" + paint("memory: brought 1 note"),
        "k": 1,
    }
    assert coloured(coloured(told)) == coloured(told)
    for other in ({}, {"reason": "r"}, {"systemMessage": ""}, {"systemMessage": 3}, [1], "x"):
        assert coloured(other) == other


def test_the_review_asks_for_the_lines_the_display_knows() -> None:
    assert f"`{ODDITIES}:`" in oddities.prompt().casefold()
    assert f'"{HOUSEKEEPING}"' in turn_review_policy().housekeeping_reply


def test_the_hook_starts_without_the_rest_of_the_package(tmp_path: Path) -> None:
    probe = (
        "import sys; from anamnema.entrypoint import main; "
        f"main(['display-hook','--state-dir',{str(tmp_path)!r}]); "
        "assert not {'pydantic','anamnema.cli','anamnema.setup_config'} & set(sys.modules)"
    )
    run = process_start.run(
        [sys.executable, "-c", probe],
        input=json.dumps(_batch("memory housekeeping performed\n", final=True)),
        cwd=tmp_path,
        env=TERMINAL,
        text=True,
        capture_output=True,
        check=True,
    )
    shown = json.loads(run.stdout)["hookSpecificOutput"]["displayContent"]
    assert shown == YELLOW + "memory housekeeping performed" + RESET + "\n"


def test_the_fast_action_hook_colours_its_warning_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO("{}"))
    assert main(["action-hook", "--deployment", str(tmp_path / "missing.json")]) == 0
    warning = json.loads(capsys.readouterr().out)["systemMessage"]
    assert warning.startswith(YELLOW + "Lessons before this action skipped")
    assert warning.endswith(RESET)
    assert warning.count(YELLOW) == warning.count(RESET) == 1


def test_both_dispatchers_know_the_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from anamnema import cli

    for run in (main, cli.main):
        monkeypatch.setattr("sys.stdin", io.StringIO("{}"))
        assert run(["display-hook", "--state-dir", str(tmp_path)]) == 0
        assert capsys.readouterr().out == "{}\n"


def test_the_hook_is_bound_to_the_display_event(tmp_path: Path) -> None:
    policy = turn_review_policy()
    binding = display_binding(tmp_path / "anamnema", tmp_path / "display", policy)
    assert binding.event == "MessageDisplay"
    assert binding.command[1:] == ("display-hook", "--state-dir", str(tmp_path / "display"))
    with pytest.raises(SetupError, match="absolute"):
        display_binding(Path("anamnema"), tmp_path, policy)
