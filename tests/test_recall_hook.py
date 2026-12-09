"""The prompt hook adds bounded source-linked notes, skips what asks for no recall, never blocks."""

import argparse
import io
import json
import threading
from pathlib import Path
from typing import Any
from wsgiref.simple_server import WSGIRequestHandler, make_server

import pytest

from anamnema import recall_hook
from anamnema.hook_session import (
    MissedSearch,
    SessionState,
    load_session,
    save_session,
    state_path,
)
from anamnema.recall_hook import (
    RecallDeployment,
    note_lines,
    own_words,
    recall_binding,
    recall_policy,
    render,
    run_recall,
)
from anamnema.setup_config import SetupError

NOTES = {
    "notes": [
        {
            "id": "n1",
            "text": "Andie  set up\nthe cluster.",
            "kind": "fact",
            "said_at": "2026-11-01",
        },
        {"id": "n2", "text": "Old port.", "kind": "fact", "status": "outdated", "said_at": None},
    ]
}


def _deployment(tmp_path: Path) -> RecallDeployment:
    return RecallDeployment(instance="aura", cwd=tmp_path, config=tmp_path / "setup.json")


def _payload(tmp_path: Path, prompt: str, **extra: Any) -> io.StringIO:
    data = {"hook_event_name": "UserPromptSubmit", "prompt": prompt, "cwd": str(tmp_path), **extra}
    return io.StringIO(json.dumps(data))


@pytest.fixture
def bearer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recall_hook, "service_bearer", lambda _d, _s: "fixture-bearer")


@pytest.fixture(autouse=True)
def no_cards(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests are about notes; first-mention cards have their own (test_mention_cards)."""
    monkeypatch.setattr(recall_hook, "first_mentions", lambda *_args: None)


def test_notes_become_bounded_context_with_kind_date_and_id(tmp_path: Path, bearer: None) -> None:
    asked: list[dict[str, Any]] = []

    def ask(url: str, body: dict[str, Any], token: str, _policy: Any) -> dict[str, Any]:
        asked.append({"url": url, "body": body, "token": token})
        return NOTES

    out = run_recall(
        _payload(tmp_path, "Who set up the cluster in the server room last week?"),
        _deployment(tmp_path),
        recall_policy(),
        ask,
    )
    context = out["hookSpecificOutput"]["additionalContext"]
    assert out["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"
    assert "- [fact] Andie set up the cluster. (2026-11-01) [n1]" in context
    assert "- [fact, outdated] Old port. (date unknown) [n2]" in context
    assert asked == [
        {
            "url": "http://127.0.0.1:8095/v1/search",
            "body": {"question": "Who set up the cluster in the server room last week?"},
            "token": "fixture-bearer",
        }
    ]


@pytest.mark.parametrize(
    ("prompt", "cwd_ok"),
    [("/compact", True), ("ok", True), ("A real question about the cluster?", False)],
)
def test_commands_short_prompts_and_other_projects_ask_nothing(
    tmp_path: Path, bearer: None, prompt: str, cwd_ok: bool
) -> None:
    def ask(*_args: Any) -> dict[str, Any]:
        raise AssertionError("no search expected")

    stream = _payload(tmp_path, prompt) if cwd_ok else _payload(tmp_path, prompt, cwd="/elsewhere")
    assert run_recall(stream, _deployment(tmp_path), recall_policy(), ask) == {}


def test_an_outage_is_a_visible_notice_never_a_block(tmp_path: Path, bearer: None) -> None:
    def ask(*_args: Any) -> dict[str, Any]:
        raise SetupError("memory service unreachable (URLError)")

    out = run_recall(
        _payload(tmp_path, "Who set up the cluster in the server room last week?"),
        _deployment(tmp_path),
        recall_policy(),
        ask,
    )
    assert out == {"systemMessage": "Memory recall skipped: memory service unreachable (URLError)"}
    wrong_event = io.StringIO(json.dumps({"hook_event_name": "Stop", "prompt": "x" * 40}))
    assert "decision" not in run_recall(wrong_event, _deployment(tmp_path), recall_policy())


def test_context_stops_at_its_byte_bound(tmp_path: Path) -> None:
    policy = recall_policy().model_copy(
        update={"max_context_bytes": 300, "max_note_characters": 50}
    )
    many = {"notes": [{"id": f"n{i}", "text": "word " * 40, "kind": "fact"} for i in range(20)]}
    context = render(many, policy)
    assert len(context.encode("utf-8")) <= 300
    assert context.count("\n- [fact]") >= 1
    assert render({"notes": []}, policy) == ""


def test_the_real_http_path_sends_the_bearer_and_reads_the_answer(tmp_path: Path) -> None:
    seen: dict[str, Any] = {}

    def app(environ: dict[str, Any], start_response: Any) -> list[bytes]:
        seen["auth"] = environ["HTTP_AUTHORIZATION"]
        seen["body"] = json.loads(environ["wsgi.input"].read(int(environ["CONTENT_LENGTH"])))
        data = json.dumps(NOTES).encode("utf-8")
        start_response("200 OK", [("Content-Length", str(len(data)))])
        return [data]

    class Quiet(WSGIRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

    server = make_server("127.0.0.1", 0, app, handler_class=Quiet)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/v1/search"
        answer = recall_hook.fetch(url, {"question": "q"}, "secret-x", recall_policy())
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert answer == NOTES
    assert seen == {"auth": "Bearer secret-x", "body": {"question": "q"}}
    unreachable_policy = recall_policy()
    with pytest.raises(SetupError, match="unreachable"):
        recall_hook.fetch(url, {"question": "q"}, "secret-x", unreachable_policy)


def test_the_command_reports_a_bad_deployment_without_raising(tmp_path: Path) -> None:
    parser = argparse.ArgumentParser()
    recall_hook.add_recall_hook(parser)
    args = parser.parse_args(["--deployment", str(tmp_path / "missing.json")])
    out = recall_hook.run_recall_hook(args, io.StringIO("{}"))
    assert out["systemMessage"].startswith("Memory recall skipped: invalid recall deployment")


def test_binding_uses_the_policy_timeout_and_absolute_paths(tmp_path: Path) -> None:
    binding = recall_binding(tmp_path / "anamnema", tmp_path / "recall.json", recall_policy())
    assert binding.event == "UserPromptSubmit"
    assert binding.timeout_seconds == recall_policy().hook_timeout_seconds
    assert binding.command[1] == "recall-hook"
    relative_executable = Path("anamnema")
    binding_policy = recall_policy()
    with pytest.raises(SetupError, match="absolute"):
        recall_binding(relative_executable, tmp_path / "recall.json", binding_policy)
    timeout_policy = recall_policy()
    model_dump = recall_policy().model_dump()
    with pytest.raises(ValueError, match="before the hook timeout"):
        timeout_policy.model_validate({**model_dump, "request_timeout_seconds": 20.0})


# Session state.

QUESTION = "Who set up the cluster in the server room last week?"
OTHER = "Which port does the reranker service listen on these days?"


def _session(tmp_path: Path) -> RecallDeployment:
    return RecallDeployment(
        instance="aura", cwd=tmp_path, config=tmp_path / "setup.json", state_dir=tmp_path / "s"
    )


def _asker(answers: dict[str, dict[str, Any]], asked: list[str]) -> Any:
    def ask(_url: str, body: dict[str, Any], _token: str, _policy: Any) -> dict[str, Any]:
        asked.append(str(body["question"]))
        assert body["with_vector"] is True
        return answers[str(body["question"])]

    return ask


def _context(out: dict[str, Any]) -> str:
    return out.get("hookSpecificOutput", {}).get("additionalContext", "")


def test_a_note_is_never_brought_twice_in_a_session(tmp_path: Path, bearer: None) -> None:
    answers = {
        QUESTION: {**NOTES, "query_vector": [1.0, 0.0]},
        OTHER: {"notes": [NOTES["notes"][0]], "query_vector": [0.0, 1.0]},
    }
    asked: list[str] = []
    ask = _asker(answers, asked)
    first = run_recall(
        _payload(tmp_path, QUESTION, session_id="s1"), _session(tmp_path), recall_policy(), ask
    )
    assert "[n1]" in _context(first)
    assert "[n2]" in _context(first)
    again = run_recall(
        _payload(tmp_path, OTHER, session_id="s1"), _session(tmp_path), recall_policy(), ask
    )
    assert again == {}  # n1 came already in this session
    other_session = run_recall(
        _payload(tmp_path, OTHER, session_id="s2"), _session(tmp_path), recall_policy(), ask
    )
    assert "[n1]" in _context(other_session)


def test_the_same_subject_brings_nothing(tmp_path: Path, bearer: None) -> None:
    near = {"notes": [{"id": "n9", "text": "New.", "kind": "fact"}], "query_vector": [1.0, 0.01]}
    answers = {QUESTION: {**NOTES, "query_vector": [1.0, 0.0]}, OTHER: near}
    ask = _asker(answers, [])
    run_recall(
        _payload(tmp_path, QUESTION, session_id="s1"), _session(tmp_path), recall_policy(), ask
    )
    out = run_recall(
        _payload(tmp_path, OTHER, session_id="s1"), _session(tmp_path), recall_policy(), ask
    )
    assert out == {}


def test_the_session_budget_is_shared_by_every_prompt(tmp_path: Path, bearer: None) -> None:
    policy = recall_policy().model_copy(update={"session_characters": 60})
    answers = {
        QUESTION: {**NOTES, "query_vector": [1.0, 0.0]},
        OTHER: {
            "notes": [{"id": "n3", "text": "Port 8093.", "kind": "fact"}],
            "query_vector": [0.0, 1.0],
        },
    }
    ask = _asker(answers, [])
    first = run_recall(
        _payload(tmp_path, QUESTION, session_id="s1"), _session(tmp_path), policy, ask
    )
    assert "[n1]" in _context(first)
    assert (
        run_recall(_payload(tmp_path, OTHER, session_id="s1"), _session(tmp_path), policy, ask)
        == {}
    )


def test_a_search_with_no_answer_is_retried_on_its_subject(tmp_path: Path, bearer: None) -> None:
    state: dict[str, Any] = {"down": True}
    asked: list[str] = []

    def ask(_url: str, body: dict[str, Any], _token: str, _policy: Any) -> dict[str, Any]:
        asked.append(str(body["question"]))
        if state["down"]:
            raise SetupError("memory service unreachable (TimeoutError)")
        if body["question"] == QUESTION:
            return {**NOTES, "query_vector": [1.0, 0.0]}
        return {"notes": [], "query_vector": [0.99, 0.05]}

    missed = run_recall(
        _payload(tmp_path, QUESTION, session_id="s1"), _session(tmp_path), recall_policy(), ask
    )
    assert missed["systemMessage"].startswith("Memory recall skipped: memory service unreachable")
    state["down"] = False
    later = run_recall(
        _payload(tmp_path, OTHER, session_id="s1"), _session(tmp_path), recall_policy(), ask
    )
    assert asked == [QUESTION, OTHER, QUESTION]
    assert "[n1]" in _context(later)


def test_a_session_id_that_cannot_name_a_file_keeps_no_state(tmp_path: Path, bearer: None) -> None:
    seen: list[dict[str, Any]] = []

    def plain(_url: str, body: dict[str, Any], _token: str, _policy: Any) -> dict[str, Any]:
        seen.append(body)
        return NOTES

    out = run_recall(
        _payload(tmp_path, QUESTION, session_id="../x"), _session(tmp_path), recall_policy(), plain
    )
    assert "[n1]" in _context(out)
    assert seen == [{"question": QUESTION}]
    assert not (tmp_path / "s").exists()


def test_a_failed_retry_never_costs_the_answered_prompt(tmp_path: Path, bearer: None) -> None:
    """The answered prompt's notes and state must survive."""
    path = state_path(tmp_path / "s", "s1")
    assert path is not None
    save_session(path, SessionState(missed=(MissedSearch(question=QUESTION, tries=0, at=0.0),)))

    def ask(_url: str, body: dict[str, Any], _token: str, _policy: Any) -> dict[str, Any]:
        if body["question"] == QUESTION:
            raise SetupError("memory service unreachable (TimeoutError)")
        return {"notes": [NOTES["notes"][0]], "query_vector": [0.0, 1.0]}

    out = run_recall(
        _payload(tmp_path, OTHER, session_id="s1"), _session(tmp_path), recall_policy(), ask
    )
    assert "[n1]" in _context(out)
    saved = load_session(path)
    assert saved.last_vector == (0.0, 1.0)
    assert saved.pushed == ("n1",)
    assert [m.tries for m in saved.missed] == [1]


def test_every_waiting_search_is_tried_then_the_queue_empties(tmp_path: Path, bearer: None) -> None:
    """The tries all, same-subject prompts included, then empties it."""
    path = state_path(tmp_path / "s", "s1")
    assert path is not None
    first, second = "first missed question here", "second missed question here"
    save_session(
        path,
        SessionState(
            last_vector=(1.0, 0.0),
            missed=(
                MissedSearch(question=first, tries=0, at=0.0),
                MissedSearch(question=second, tries=1, at=0.0),
            ),
        ),
    )
    answers = {
        QUESTION: {
            "notes": [{"id": "q", "text": "Same subject.", "kind": "fact"}],
            "query_vector": [1.0, 0.0],
        },
        first: {
            "notes": [{"id": "f", "text": "On subject.", "kind": "fact"}],
            "query_vector": [0.99, 0.05],
        },
        second: {
            "notes": [{"id": "x", "text": "Off subject.", "kind": "fact"}],
            "query_vector": [0.0, 1.0],
        },
    }
    asked: list[str] = []
    out = run_recall(
        _payload(tmp_path, QUESTION, session_id="s1"),
        _session(tmp_path),
        recall_policy(),
        _asker(answers, asked),
    )
    context = _context(out)
    assert asked == [QUESTION, first, second]
    assert "[f]" in context
    assert "[q]" not in context
    assert "[x]" not in context
    assert load_session(path).missed == ()


def test_the_session_budget_counts_lines_only(tmp_path: Path) -> None:
    """Checked and spent on the same thing, the header in neither."""
    policy = recall_policy()
    line = "- [fact] Port 8093. (date unknown) [n3]"
    size = len(line.encode("utf-8")) + 1
    lines, ids = note_lines([{"id": "n3", "text": "Port 8093.", "kind": "fact"}], policy, size)
    assert ids == ["n3"]
    assert lines == [line]


def test_a_note_waiting_on_the_check_queue_is_delivered_in_doubt(tmp_path: Path) -> None:
    """A suspect note came worded like a fact and was acted on as one."""
    from anamnema import check_queue
    from anamnema.turn_review import turn_review_policy

    queue = tmp_path / turn_review_policy().check_queue_file
    check_queue.save(queue, [check_queue.Entry("n3", "contradicts a newer note", "review")])
    suspected = recall_hook.suspected_notes(tmp_path / "s.recall.json")
    assert suspected == {"n3": "contradicts a newer note"}
    note = {"id": "n3", "text": "Port 8093.", "kind": "fact"}
    lines, _ = note_lines([note], recall_policy(), 10_000, suspected)
    assert lines[0].startswith("- IN DOUBT, not checked yet (contradicts a newer note): ")
    assert note_lines([note], recall_policy(), 10_000, {})[0] == [
        "- [fact] Port 8093. (date unknown) [n3]"
    ]


def test_quoted_text_is_not_counted_as_the_requests_words(tmp_path: Path, bearer: None) -> None:
    """A pasted quote plus 'fix this' is a short request."""

    def ask(*_args: Any) -> dict[str, Any]:
        raise AssertionError("no search expected")

    pasted = "fix this\n> Traceback: the service on port 8093 refused every new connection\n"
    assert run_recall(_payload(tmp_path, pasted), _deployment(tmp_path), recall_policy(), ask) == {}
    assert own_words('see "a long quoted sentence here" ok') == "see   ok"


def test_the_session_state_file_is_private(tmp_path: Path) -> None:
    """It holds prompt text."""
    path = state_path(tmp_path / "s", "s1")
    assert path is not None
    save_session(path, SessionState(pushed=("n1",)))
    assert path.stat().st_mode & 0o777 == 0o600


def test_the_hook_floor_goes_with_every_search(tmp_path: Path, bearer: None) -> None:
    """The pushes only notes at push_similarity 0.85, not the 0.78 floor."""
    seen: list[dict[str, Any]] = []

    def ask(_url: str, body: dict[str, Any], _token: str, _policy: Any) -> dict[str, Any]:
        seen.append(body)
        return {**NOTES, "query_vector": [1.0, 0.0]}

    run_recall(
        _payload(tmp_path, QUESTION, session_id="s1"), _session(tmp_path), recall_policy(), ask
    )
    assert seen == [{"question": QUESTION, "with_vector": True, "min_similarity": 0.85}]


def test_a_retry_answer_without_a_vector_costs_a_try(tmp_path: Path, bearer: None) -> None:
    """An answer with no vector is a failed retry, never a lost prompt."""
    path = state_path(tmp_path / "s", "s1")
    assert path is not None
    save_session(path, SessionState(missed=(MissedSearch(question=QUESTION, tries=0, at=0.0),)))

    def ask(_url: str, body: dict[str, Any], _token: str, _policy: Any) -> dict[str, Any]:
        if body["question"] == QUESTION:
            return {"notes": []}
        return {"notes": [NOTES["notes"][0]], "query_vector": [0.0, 1.0]}

    out = run_recall(
        _payload(tmp_path, OTHER, session_id="s1"), _session(tmp_path), recall_policy(), ask
    )
    assert "[n1]" in _context(out)
    assert [m.tries for m in load_session(path).missed] == [1]


def test_held_briefings_above_their_aim_take_the_place_of_notes(
    tmp_path: Path, bearer: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While the briefings held fill their share of the context, a prompt searches no notes."""
    searched: list[str] = []

    def ask(url: str, body: dict[str, Any], _token: str, _policy: Any) -> dict[str, Any]:
        searched.append(url)
        return {**NOTES, "query_vector": [1.0, 0.0]}

    deployment = RecallDeployment(
        instance="aura",
        cwd=tmp_path,
        config=tmp_path / "setup.json",
        state_dir=tmp_path / "s",
        stack_root=tmp_path / "stack",
    )
    question = "Who set up the cluster in the server room last week?"
    monkeypatch.setattr(recall_hook, "over_aim", lambda *_args: True)
    run_recall(_payload(tmp_path, question, session_id="s1"), deployment, recall_policy(), ask)
    assert not [url for url in searched if url.endswith("/v1/search")]
    monkeypatch.setattr(recall_hook, "over_aim", lambda *_args: False)
    run_recall(_payload(tmp_path, question, session_id="s1"), deployment, recall_policy(), ask)
    assert [url for url in searched if url.endswith("/v1/search")]


@pytest.mark.parametrize(
    "notice",
    [
        "Base directory for this skill: /skills/example",
        "[Image: source: /tmp/picture.png]",
        "This session is being continued from a previous conversation that ran out of context.",
    ],
)
def test_harness_notices_are_no_ones_message(tmp_path: Path, bearer: None, notice: str) -> None:
    def ask(*_args: Any) -> dict[str, Any]:
        raise AssertionError("no search expected")

    assert run_recall(_payload(tmp_path, notice), _deployment(tmp_path), recall_policy(), ask) == {}
