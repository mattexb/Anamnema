"""Notes after a tool's failure: only lines naming a failure choose the search, none of their text
reaches the context, and the prompt hook's session state is shared."""

import io
import json
from pathlib import Path
from typing import Any

import pytest

from anamnema import recall_hook
from anamnema.hook_session import SessionState, load_session, save_session, state_path
from anamnema.recall_hook import RecallDeployment
from anamnema.result_hook import result_bindings, result_hook_policy, result_lines, run_result

NOTES = {
    "notes": [
        {"id": "n1", "text": "A host's ufw drops new ports.", "kind": "failure", "said_at": "x"},
        {"id": "n2", "text": "Second note.", "kind": "fact", "said_at": "y"},
        {"id": "n3", "text": "Third note.", "kind": "fact", "said_at": "z"},
    ],
    "query_vector": [1.0, 0.0],
}


@pytest.fixture
def bearer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recall_hook, "service_bearer", lambda _d, _s: "fixture-bearer")


def _deployment(tmp_path: Path) -> RecallDeployment:
    return RecallDeployment(
        instance="aura", cwd=tmp_path, config=tmp_path / "setup.json", state_dir=tmp_path / "s"
    )


def _event(tmp_path: Path, event: str, response: object, **extra: Any) -> io.StringIO:
    data = {
        "hook_event_name": event,
        "tool_name": "Bash",
        "tool_response": response,
        "cwd": str(tmp_path),
        "session_id": "s1",
        **extra,
    }
    return io.StringIO(json.dumps(data))


def _asked(asked: list[dict[str, Any]], answer: dict[str, Any] = NOTES) -> Any:
    def ask(_url: str, body: dict[str, Any], _token: str, _policy: Any) -> dict[str, Any]:
        asked.append(body)
        return answer

    return ask


def test_a_failure_brings_its_notes_never_its_text(tmp_path: Path, bearer: None) -> None:
    asked: list[dict[str, Any]] = []
    out = run_result(
        _event(
            tmp_path,
            "PostToolUseFailure",
            {"stderr": "ssh: connect timed out\nok line"},
            error="exit 255",
        ),
        _deployment(tmp_path),
        result_hook_policy(),
        _asked(asked),
    )
    context = out["hookSpecificOutput"]["additionalContext"]
    assert out["hookSpecificOutput"]["hookEventName"] == "PostToolUseFailure"
    assert context.startswith("After this tool failed:")
    assert "[n1]" in context
    assert "[n2]" in context
    assert "[n3]" not in context  # two at most
    assert "timed out" not in context
    assert asked == [
        {"question": "ssh: connect timed out", "with_vector": True, "min_similarity": 0.85}
    ]


def test_after_a_success_only_a_commands_stderr_is_read(tmp_path: Path, bearer: None) -> None:
    policy = result_hook_policy()
    ok = {
        "hook_event_name": "PostToolUse",
        "tool_name": "Bash",
        "tool_response": {"stdout": "error in the data", "stderr": "warning: cannot open cache"},
    }
    assert result_lines(ok, policy) == ["warning: cannot open cache"]
    read = {**ok, "tool_name": "Read", "tool_response": {"stderr": "error"}}
    assert result_lines(read, policy) == []
    out = run_result(
        _event(tmp_path, "PostToolUse", {"stdout": "x", "stderr": "unable to resolve host"}),
        _deployment(tmp_path),
        policy,
        _asked([]),
    )
    assert out["hookSpecificOutput"]["additionalContext"].startswith(
        "Possible issue in this command's stderr:"
    )


def test_the_session_state_is_shared_with_the_prompt_hook(tmp_path: Path, bearer: None) -> None:
    path = state_path(tmp_path / "s", "s1")
    assert path is not None
    save_session(path, SessionState(pushed=("n1",)))
    out = run_result(
        _event(tmp_path, "PostToolUseFailure", "permission denied"),
        _deployment(tmp_path),
        result_hook_policy(),
        _asked([]),
    )
    context = out["hookSpecificOutput"]["additionalContext"]
    assert "[n1]" not in context
    assert "[n2]" in context
    assert "[n3]" in context
    assert load_session(path).pushed == ("n1", "n2", "n3")
    again = run_result(
        _event(tmp_path, "PostToolUseFailure", "permission denied"),
        _deployment(tmp_path),
        result_hook_policy(),
        _asked([]),
    )
    assert again == {}  # the same failure again brings nothing


@pytest.mark.parametrize(
    ("response", "extra"),
    [
        ("all fine", {}),
        ("timed out", {"cwd": "elsewhere"}),
        ("timed out", {"session_id": "../x"}),
        ("timed out", {"tool_name": "WebFetch"}),
    ],
)
def test_no_failure_line_or_no_session_asks_nothing(
    tmp_path: Path, bearer: None, response: str, extra: dict[str, Any]
) -> None:
    def ask(*_args: Any) -> dict[str, Any]:
        raise AssertionError("no search expected")

    stream = _event(tmp_path, "PostToolUseFailure", response, **extra)
    assert run_result(stream, _deployment(tmp_path), result_hook_policy(), ask) == {}
    without_state = RecallDeployment(instance="aura", cwd=tmp_path, config=tmp_path / "x.json")
    stream = _event(tmp_path, "PostToolUseFailure", "timed out")
    assert run_result(stream, without_state, result_hook_policy(), ask) == {}


def test_a_sub_agents_failure_brings_nothing(tmp_path: Path, bearer: None) -> None:
    asked: list[dict[str, Any]] = []
    out = run_result(
        _event(tmp_path, "PostToolUseFailure", "permission denied", agent_id="a1"),
        _deployment(tmp_path),
        result_hook_policy(),
        _asked(asked),
    )
    assert (out, asked) == ({}, [])


def test_an_outage_is_a_visible_notice(tmp_path: Path, bearer: None) -> None:
    def ask(*_args: Any) -> dict[str, Any]:
        raise recall_hook.SetupError("memory service unreachable (URLError)")

    out = run_result(
        _event(tmp_path, "PostToolUseFailure", "timed out"),
        _deployment(tmp_path),
        result_hook_policy(),
        ask,
    )
    assert out == {
        "systemMessage": "Memory notes after this tool skipped: memory service "
        "unreachable (URLError)"
    }


def test_both_result_events_are_bound(tmp_path: Path) -> None:
    bindings = result_bindings(tmp_path / "anamnema", tmp_path / "r.json", result_hook_policy())
    assert [b.event for b in bindings] == ["PostToolUse", "PostToolUseFailure"]
    assert all(b.command[1] == "result-hook" for b in bindings)
    relative_executable = Path("anamnema")
    hook_policy = result_hook_policy()
    with pytest.raises(recall_hook.SetupError, match="absolute"):
        result_bindings(relative_executable, tmp_path / "r.json", hook_policy)


def test_after_an_outage_the_tool_hooks_rest(tmp_path: Path, bearer: None) -> None:
    """One wait per outage, not one per tool call."""
    calls: list[int] = []

    def down(*_args: Any) -> dict[str, Any]:
        calls.append(1)
        raise recall_hook.SetupError("memory service unreachable (TimeoutError)")

    def stream() -> io.StringIO:
        return _event(tmp_path, "PostToolUseFailure", "timed out")

    first = run_result(stream(), _deployment(tmp_path), result_hook_policy(), down)
    assert "skipped" in first["systemMessage"]
    assert run_result(stream(), _deployment(tmp_path), result_hook_policy(), down) == {}
    assert calls == [1]


def test_any_project_folder_is_answered(tmp_path: Path, bearer: None) -> None:
    """A subfolder and another project alike: the memory follows the user (VM test of 0.3.0)."""
    inside = tmp_path / "src" / "pkg"
    stream = _event(tmp_path, "PostToolUseFailure", "timed out", cwd=str(inside))
    out = run_result(stream, _deployment(tmp_path), result_hook_policy(), _asked([]))
    assert "[n1]" in out["hookSpecificOutput"]["additionalContext"]
    beside = _event(
        tmp_path, "PostToolUseFailure", "timed out", cwd=str(tmp_path) + "-other", session_id="s2"
    )
    out = run_result(beside, _deployment(tmp_path), result_hook_policy(), _asked([]))
    assert "[n1]" in out["hookSpecificOutput"]["additionalContext"]


def test_two_hooks_writing_at_once_keep_both_deliveries(tmp_path: Path) -> None:
    """The shared state is added to under a lock, never overwritten."""
    from anamnema.hook_session import record_session

    path = state_path(tmp_path / "s", "s1")
    assert path is not None
    record_session(path, ["n1"], 50, result_vector=(1.0,))
    record_session(path, ["n2", "n1"], 40, last_vector=(0.5,))
    saved = load_session(path)
    assert saved.pushed == ("n1", "n2")
    assert saved.injected == 90
    assert saved.result_vector == (1.0,)
    assert saved.last_vector == (0.5,)


LESSONS = {
    "lessons": [{"id": "lesson-1", "statement": "Read the gate's own report first.", "routes": []}],
    "always": [],
    "named": ["code-quality-gate"],
    "advised": ["code-quality-gate"],
}


def test_failure_advice_brings_named_lessons_first_and_once_per_activity(
    tmp_path: Path, bearer: None
) -> None:
    """The lessons take the first places; the same failure again brings no notes, and the
    activity it named is sent back as met."""
    asked: list[dict[str, Any]] = []

    def ask(_url: str, body: dict[str, Any], _token: str, _policy: Any) -> dict[str, Any]:
        asked.append(body)
        return LESSONS if body.get("failure") else NOTES

    policy = result_hook_policy().model_copy(update={"failure_advice": True})
    failure = {"stderr": "pyright: 3 errors"}
    out = run_result(
        _event(tmp_path, "PostToolUseFailure", failure), _deployment(tmp_path), policy, ask
    )
    context = out["hookSpecificOutput"]["additionalContext"]
    assert context.index("[lesson-1]") < context.index("[n1]")
    assert "[n2]" not in context  # the lesson took one of the two places
    assert asked[0]["failure"] is True
    assert asked[0]["spent"] == []
    state = load_session(state_path(tmp_path / "s", "s1") or tmp_path)
    assert state.named == ("code-quality-gate",)
    assert "lesson-1" in state.pushed
    asked.clear()
    again = run_result(
        _event(tmp_path, "PostToolUseFailure", failure), _deployment(tmp_path), policy, ask
    )
    assert asked[0]["spent"] == ["code-quality-gate"]
    assert again == {}  # the lesson was brought, and the same failure brings no notes


def test_a_failure_on_another_subject_brings_its_notes(tmp_path: Path, bearer: None) -> None:
    """The last failure's vector stops only a failure close to it."""
    path = state_path(tmp_path / "s", "s1")
    assert path is not None
    path.parent.mkdir(parents=True)
    save_session(path, SessionState(result_vector=(0.0, 1.0)))
    out = run_result(
        _event(tmp_path, "PostToolUseFailure", {"stderr": "connection refused"}),
        _deployment(tmp_path),
        result_hook_policy(),
        _asked([]),
    )
    assert "[n1]" in out["hookSpecificOutput"]["additionalContext"]
