"""The receipt under the message or action that triggered a delivery: counts by kind from what the
hook run recorded, never the content; nothing for an empty or failed recall; a partial failure
keeps its notice beside what did arrive."""

import io
import json
import threading
from pathlib import Path
from typing import Any

import pytest

from anamnema import delivery_receipt, recall_hook
from anamnema.action_hook import action_hook_policy, run_action
from anamnema.delivery_log import (
    ACTION_CHANNEL,
    BRIEFING_CHANNEL,
    PROMPT_CHANNEL,
    RUN,
    RUN_CARDS,
    record_delivery,
)
from anamnema.delivery_receipt import Delivered, receipt, since, with_receipt
from anamnema.hook_session import record_cards
from anamnema.notice_display import paint
from anamnema.recall_hook import Carried, RecallDeployment, recall_policy, run_recall
from anamnema.result_hook import result_hook_policy, run_result
from anamnema.setup_config import SetupError

FIRST = "Who set up the cluster in the server room last week?"
SECOND = "Which port does the reranker service listen on these days?"
NOTE_TEXT = "Andie set up the cluster."


def _note(identity: str, text: str = NOTE_TEXT) -> dict[str, Any]:
    return {"id": identity, "text": text, "kind": "fact", "said_at": "2026-11-01"}


ANSWERS = {
    FIRST: {
        "notes": [_note("n1"), _note("n2", "The rack is in room four.")],
        "query_vector": [1.0, 0.0],
    },
    SECOND: {
        "notes": [_note("n1"), _note("n3", "The reranker listens on its own port.")],
        "query_vector": [0.0, 1.0],
    },
}
CARDS = {FIRST: ["Andie"], SECOND: ["Andie", "Bo"]}


@pytest.fixture
def deployment(tmp_path: Path) -> RecallDeployment:
    """A deployment with a session state folder, so every delivery is logged."""
    return RecallDeployment(
        instance="owner", cwd=tmp_path, config=tmp_path / "setup.json", state_dir=tmp_path / "s"
    )


def _prompt(tmp_path: Path, prompt: str, session: str = "s1") -> io.StringIO:
    data = {
        "hook_event_name": "UserPromptSubmit",
        "prompt": prompt,
        "cwd": str(tmp_path),
        "session_id": session,
    }
    return io.StringIO(json.dumps(data))


def _ask(answers: dict[str, dict[str, Any]]) -> Any:
    def ask(_url: str, body: dict[str, Any], _token: str, _policy: Any) -> dict[str, Any]:
        return answers[str(body["question"])]

    return ask


class Returns:
    """A stand-in for a hook part that always answers ``value``, whatever it is given."""

    def __init__(self, value: object) -> None:
        self.value = value

    def __call__(self, *_args: object, **_kw: object) -> object:
        return self.value


def _cards_from(cards: dict[str, list[str]]) -> Any:
    """First-mention cards recorded through the session's own card record, by prompt."""

    def first_mentions(text: str, path: Path, _service: Any, _budget: Any) -> str | None:
        before = len(recall_hook.load_session(path).entity_cards)
        state = record_cards(path, cards.get(text, []), [], False)
        return "card context" if len(state.entity_cards) > before else None

    return first_mentions


@pytest.fixture(autouse=True)
def service(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bearer, and first-mention cards recorded through the session's own card record."""
    monkeypatch.setattr(recall_hook, "service_bearer", Returns("fixture-bearer"))
    monkeypatch.setattr(recall_hook, "first_mentions", _cards_from(CARDS))


def test_two_prompts_each_show_their_own_counts_and_nothing_is_counted_twice(
    tmp_path: Path, deployment: RecallDeployment
) -> None:
    ask = _ask(ANSWERS)
    first = run_recall(_prompt(tmp_path, FIRST), deployment, recall_policy(), ask)
    assert first.get("systemMessage") == paint("memory: brought 2 notes, 1 card")
    # The second prompt finds n1 and Andie again: both came already, only n3 and Bo are new.
    second = run_recall(_prompt(tmp_path, SECOND), deployment, recall_policy(), ask)
    assert second.get("systemMessage") == paint("memory: brought 1 note, 1 card")
    # The same prompt again brings nothing new: no receipt, no context.
    again = run_recall(_prompt(tmp_path, SECOND), deployment, recall_policy(), ask)
    assert again == {}


def test_the_receipt_discloses_no_content(tmp_path: Path, deployment: RecallDeployment) -> None:
    out = run_recall(_prompt(tmp_path, FIRST), deployment, recall_policy(), _ask(ANSWERS))
    told = str(out["systemMessage"])
    context = out["hookSpecificOutput"]["additionalContext"]
    assert NOTE_TEXT in context and "card context" in context
    assert NOTE_TEXT not in told and "Andie" not in told and "n1" not in told


def test_a_recall_that_finds_nothing_shows_no_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, deployment: RecallDeployment
) -> None:
    monkeypatch.setitem(CARDS, FIRST, [])
    empty = {FIRST: {"notes": [], "query_vector": [1.0, 0.0]}}
    out = run_recall(_prompt(tmp_path, FIRST), deployment, recall_policy(), _ask(empty))
    assert "systemMessage" not in out


def test_a_failed_recall_keeps_its_notice_and_claims_nothing(
    tmp_path: Path, deployment: RecallDeployment
) -> None:
    def ask(*_args: Any) -> dict[str, Any]:
        raise SetupError("memory service unreachable (URLError)")

    out = run_recall(_prompt(tmp_path, FIRST), deployment, recall_policy(), ask)
    assert out == {"systemMessage": "Memory recall skipped: memory service unreachable (URLError)"}


def test_a_partial_failure_shows_its_notice_beside_what_did_arrive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, deployment: RecallDeployment
) -> None:
    failed = Carried("Briefing carry-over skipped: the stack is unreadable", failed=True)
    monkeypatch.setattr(recall_hook, "carry_part", Returns(failed))
    out = run_recall(_prompt(tmp_path, FIRST), deployment, recall_policy(), _ask(ANSWERS))
    assert out.get("systemMessage") == (
        "Briefing carry-over skipped: the stack is unreadable\n"
        + paint("memory: brought 2 notes, 1 card")
    )


def test_a_failed_carry_over_alone_is_a_notice_without_a_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, deployment: RecallDeployment
) -> None:
    failed = Carried("Briefing carry-over skipped: the stack is unreadable", failed=True)
    monkeypatch.setattr(recall_hook, "carry_part", Returns(failed))
    empty = {FIRST: {"notes": [], "query_vector": [1.0, 0.0]}}
    monkeypatch.setitem(CARDS, FIRST, [])
    out = run_recall(_prompt(tmp_path, FIRST), deployment, recall_policy(), _ask(empty))
    assert out.get("systemMessage") == "Briefing carry-over skipped: the stack is unreadable"


def test_held_briefing_titles_count_and_the_subject_check_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, deployment: RecallDeployment
) -> None:
    monkeypatch.setattr(
        recall_hook, "carry_part", Returns(Carried("Briefing x is held.", titles=2))
    )
    monkeypatch.setattr(recall_hook, "subject_reminder", Returns("Memory subject check."))
    empty = {FIRST: {"notes": [], "query_vector": [1.0, 0.0]}}
    monkeypatch.setitem(CARDS, FIRST, [])
    out = run_recall(_prompt(tmp_path, FIRST), deployment, recall_policy(), _ask(empty))
    assert "Memory subject check." in out["hookSpecificOutput"]["additionalContext"]
    assert out.get("systemMessage") == paint("memory: brought 2 briefing titles")


def test_the_subject_check_alone_is_no_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, deployment: RecallDeployment
) -> None:
    monkeypatch.setattr(recall_hook, "subject_reminder", Returns("Memory subject check."))
    empty = {FIRST: {"notes": [], "query_vector": [1.0, 0.0]}}
    monkeypatch.setitem(CARDS, FIRST, [])
    out = run_recall(_prompt(tmp_path, FIRST), deployment, recall_policy(), _ask(empty))
    assert "systemMessage" not in out


def test_a_prompt_without_session_state_counts_the_note_lines_it_shows(tmp_path: Path) -> None:
    deployment = RecallDeployment(instance="owner", cwd=tmp_path, config=tmp_path / "setup.json")

    def ask(*_args: Any) -> dict[str, Any]:
        return {"notes": [_note("n1"), _note("n2", "Other.")]}

    out = run_recall(_prompt(tmp_path, FIRST), deployment, recall_policy(), ask)
    assert out.get("systemMessage") == paint("memory: brought 2 notes")


def test_lessons_before_an_action_show_under_that_action(
    tmp_path: Path, deployment: RecallDeployment
) -> None:
    lesson = {
        "id": "lesson-1",
        "similarity": 0.9,
        "statement": "Run the gate in the background.",
        "severity": "normal",
        "routes": [{"condition": "Before the gate", "correction": "Background it"}],
    }
    data = {
        "hook_event_name": "PreToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": "./check"},
        "cwd": str(tmp_path),
        "session_id": "s1",
    }

    def ask(*_args: Any) -> dict[str, Any]:
        return {"lessons": [lesson]}

    policy = action_hook_policy()
    out = run_action(io.StringIO(json.dumps(data)), deployment, policy, ask)
    assert "Run the gate in the background." in out["hookSpecificOutput"]["additionalContext"]
    assert out.get("systemMessage") == paint("memory: brought 1 lesson")
    # The service decides whether a lesson comes again; when it does, the receipt says so.
    again = run_action(io.StringIO(json.dumps(data)), deployment, policy, ask)
    assert "Run the gate in the background." in again["hookSpecificOutput"]["additionalContext"]
    assert again.get("systemMessage") == paint("memory: brought 1 lesson")

    def nothing(*_args: Any) -> dict[str, Any]:
        return {"lessons": []}

    none = run_action(io.StringIO(json.dumps(data)), deployment, policy, nothing)
    assert none == {}


def test_a_failed_carry_over_before_an_action_is_told_beside_its_lesson(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, deployment: RecallDeployment
) -> None:
    failed = Carried("Briefing carry-over skipped: the stack is unreadable", failed=True)
    monkeypatch.setattr(recall_hook, "carry_part", Returns(failed))
    data = {
        "hook_event_name": "PreToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": "./check", "description": "run the gate"},
        "cwd": str(tmp_path),
        "session_id": "s1",
    }
    lesson = {
        "id": "lesson-1",
        "similarity": 0.9,
        "statement": "Run the gate in the background.",
        "severity": "normal",
        "routes": [{"condition": "Before the gate", "correction": "Background it"}],
    }

    def ask(*_args: Any) -> dict[str, Any]:
        return {"lessons": [lesson]}

    out = run_action(io.StringIO(json.dumps(data)), deployment, action_hook_policy(), ask)
    assert out.get("systemMessage") == (
        "Briefing carry-over skipped: the stack is unreadable\n" + paint("memory: brought 1 lesson")
    )


def _tool_call(tmp_path: Path, event: str, **extra: Any) -> io.StringIO:
    data = {
        "hook_event_name": event,
        "tool_name": "Bash",
        "tool_input": {"command": "./check"},
        "cwd": str(tmp_path),
        "session_id": "s1",
        "tool_use_id": "call-1",
        **extra,
    }
    return io.StringIO(json.dumps(data))


def test_lessons_before_a_call_with_an_id_are_shown_by_the_hook_after_it(
    tmp_path: Path, deployment: RecallDeployment
) -> None:
    lesson = {
        "id": "lesson-1",
        "similarity": 0.9,
        "statement": "Run the gate in the background.",
        "severity": "normal",
        "routes": [{"condition": "Before the gate", "correction": "Background it"}],
    }

    def ask(*_args: Any) -> dict[str, Any]:
        return {"lessons": [lesson]}

    before = run_action(_tool_call(tmp_path, "PreToolUse"), deployment, action_hook_policy(), ask)
    # The lesson goes to the assistant now; the client would drop a message here, so none.
    assert "Run the gate in the background." in before["hookSpecificOutput"]["additionalContext"]
    assert "systemMessage" not in before
    after = run_result(
        _tool_call(tmp_path, "PostToolUse", tool_response={"stdout": "ok", "stderr": ""}),
        deployment,
        result_hook_policy(),
    )
    assert after == {"systemMessage": paint("memory: brought 1 lesson")}
    # Shown once: the same call's hook again has nothing held.
    again = run_result(
        _tool_call(tmp_path, "PostToolUse", tool_response={"stdout": "ok", "stderr": ""}),
        deployment,
        result_hook_policy(),
    )
    assert again == {}


def test_a_held_receipt_comes_before_the_after_hooks_own_notice(
    tmp_path: Path, deployment: RecallDeployment
) -> None:
    # The hook before the call has written the session's folder by the time it holds.
    (tmp_path / "s").mkdir()
    path = recall_hook.state_path(tmp_path / "s", "s1")
    assert delivery_receipt.hold(path, "call-1", paint("memory: brought 2 lessons"))

    def ask(*_args: Any) -> dict[str, Any]:
        raise SetupError("memory service unreachable (URLError)")

    out = run_result(
        _tool_call(tmp_path, "PostToolUseFailure", error="Exit code 1\nfatal: gate failed"),
        deployment,
        result_hook_policy(),
        ask,
    )
    assert out == {
        "systemMessage": paint("memory: brought 2 lessons") + "\n"
        "Memory notes after this tool skipped: memory service unreachable (URLError)"
    }


def test_held_receipts_survive_a_bad_file_and_keep_only_the_newest(tmp_path: Path) -> None:
    fresh = tmp_path / "fresh.recall.json"
    assert delivery_receipt.hold(fresh, "call-0", paint("memory: brought 1 card"))
    assert (tmp_path / "fresh.receipts.json").stat().st_mode & 0o777 == 0o600
    path = tmp_path / "s1.recall.json"
    (tmp_path / "s1.receipts.json").write_text("not json")
    assert delivery_receipt.hold(path, "call-0", paint("memory: brought 1 card"))
    for number in range(1, delivery_receipt.HELD_KEPT + 1):
        assert delivery_receipt.hold(path, f"call-{number}", paint("memory: brought 1 lesson"))
    assert delivery_receipt.release(path, "call-0") is None  # the oldest was dropped
    assert delivery_receipt.release(path, "call-1") == paint("memory: brought 1 lesson")
    assert not delivery_receipt.hold(path, "", paint("memory: brought 1 lesson"))
    assert not delivery_receipt.hold(None, "call-9", paint("memory: brought 1 lesson"))
    assert not delivery_receipt.hold(path, "call-9", None)
    assert delivery_receipt.release(None, "call-1") is None
    # Taking from a session that never held one makes no file.
    assert delivery_receipt.release(tmp_path / "quiet.recall.json", "call-1") is None
    assert not (tmp_path / "quiet.receipts.json").exists()
    assert not delivery_receipt.hold(tmp_path / "missing" / "s1.recall.json", "c", "line")
    assert delivery_receipt.release(tmp_path / "missing" / "s1.recall.json", "c") is None


def test_two_overlapping_prompt_runs_of_one_session_count_only_their_own(
    tmp_path: Path, deployment: RecallDeployment
) -> None:
    """A starts and waits in its search until B has delivered its note and card; then A
    delivers its own. Each receipt counts what that run brought, never the other's."""
    answers = {
        FIRST: {"notes": [_note("n1")], "query_vector": [1.0, 0.0]},
        SECOND: {
            "notes": [_note("n2", "The reranker has its own port.")],
            "query_vector": [0.0, 1.0],
        },
    }
    cards = {FIRST: ["Andie"], SECOND: ["Bo"]}
    a_waiting, b_done = threading.Event(), threading.Event()

    def ask(_url: str, body: dict[str, Any], _token: str, _policy: Any) -> dict[str, Any]:
        if body["question"] == FIRST:
            a_waiting.set()
            assert b_done.wait(10)
        return answers[str(body["question"])]

    results: dict[str, dict[str, Any]] = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(recall_hook, "first_mentions", _cards_from(cards))
        first = threading.Thread(
            target=lambda: results.update(
                a=run_recall(_prompt(tmp_path, FIRST), deployment, recall_policy(), ask)
            )
        )
        first.start()
        assert a_waiting.wait(10)
        results["b"] = run_recall(_prompt(tmp_path, SECOND), deployment, recall_policy(), ask)
        b_done.set()
        first.join(10)
    assert results["b"].get("systemMessage") == paint("memory: brought 1 note, 1 card")
    assert results["a"].get("systemMessage") == paint("memory: brought 1 note, 1 card")


def test_rows_of_another_run_in_the_same_log_are_not_counted(tmp_path: Path) -> None:
    path = tmp_path / "x.recall.json"
    mine = delivery_receipt.mark(path)
    record_delivery(path, PROMPT_CHANNEL, (2, 0), ["a"])
    RUN.set("another-run")
    record_delivery(path, PROMPT_CHANNEL, (2, 0), ["b", "c"], lessons=["l9"])
    RUN.set(mine.run)
    record_delivery(path, ACTION_CHANNEL, (2, 0), [], lessons=["l1"])
    assert since(path, mine) == Delivered(notes=1, lessons=1)
    assert since(path, delivery_receipt.Mark()) == Delivered()


def test_cards_brought_outside_a_counted_run_are_recorded_and_counted_by_no_run(
    tmp_path: Path,
) -> None:
    path = tmp_path / "x.recall.json"
    mine = delivery_receipt.mark(path)
    RUN_CARDS.set(None)  # another tool, not a counting hook run, brings a card
    assert record_cards(path, ["Andie"], [], False).entity_cards == ("Andie",)
    assert since(path, mine) == Delivered()


def test_counts_come_from_the_rows_the_run_appended(tmp_path: Path) -> None:
    path = tmp_path / "x.recall.json"
    record_delivery(path, PROMPT_CHANNEL, (1, 0), ["old"])
    mark = delivery_receipt.mark(path)
    record_delivery(path, PROMPT_CHANNEL, (2, 0), ["a", "b"], omitted_for_budget=["c"])
    record_delivery(path, ACTION_CHANNEL, (2, 0), [], lessons=["l1", "l2"])
    record_delivery(path, BRIEFING_CHANNEL, (2, 0), ["cited"], briefing="b1")
    record_delivery(path, PROMPT_CHANNEL, (2, 0), [], ["faded"])
    found = since(path, mark, {"subject check": 1, "briefing title": 0})
    assert found == Delivered(notes=2, lessons=2, briefings=1, other=(("subject check", 1),))
    assert receipt(found) == paint(
        "memory: brought 2 notes, 2 lessons, 1 briefing, 1 subject check"
    )


def test_nothing_brought_is_no_line_and_a_notice_is_kept_before_the_receipt() -> None:
    assert receipt(Delivered()) is None
    assert since(None, delivery_receipt.mark(None)) == Delivered()
    assert with_receipt({"a": 1}, None) == {"a": 1}
    assert with_receipt({}, paint("memory: brought 1 card")) == {
        "systemMessage": paint("memory: brought 1 card")
    }
    told = with_receipt({"systemMessage": "Lessons skipped: x"}, paint("memory: brought 1 card"))
    assert told == {"systemMessage": "Lessons skipped: x\n" + paint("memory: brought 1 card")}
