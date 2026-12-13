"""Recall hook: policy and payload refusals, the real service call, access, retries, carry-over."""

import argparse
import io
import json
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from test_carryover import HEARING, RETENTION
from test_carryover import carry as carry
from test_continuity import continuity as continuity
from test_recall_hook import _deployment, _payload
from test_recall_hook import no_cards as no_cards

from anamnema import recall_hook
from anamnema.hook_session import MissedSearch, SessionState, load_session, new_window, save_session
from anamnema.recall_hook import (
    RecallDeployment,
    Search,
    carry_part,
    fetch,
    in_session_folder,
    note_lines,
    prompt_of,
    recall_policy,
    retry_missed,
    run_recall,
    run_recall_hook,
    service_bearer,
    session_context,
)
from anamnema.service_config import Access, load_service
from anamnema.setup_config import SetupError, load_config


@contextmanager
def serving(status: int, body: bytes) -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1/search"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_deployment_paths_must_be_absolute() -> None:
    relative_cwd = Path("project")
    setup_file = Path("/setup.json")
    with pytest.raises(ValueError, match="paths must be absolute"):
        RecallDeployment(instance="aura", cwd=relative_cwd, config=setup_file)


def test_a_policy_file_that_is_missing_or_invalid_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SetupError, match=r"invalid recall hook policy \(FileNotFoundError\)"):
        recall_policy(tmp_path / "absent.json")
    invalid = tmp_path / "policy.json"
    invalid.write_text("{}", encoding="utf-8")
    with pytest.raises(SetupError, match=r"invalid recall hook policy \(ValidationError\)"):
        recall_policy(invalid)


def test_a_working_folder_that_is_not_absolute_text_is_no_session_folder(tmp_path: Path) -> None:
    assert in_session_folder(str(tmp_path / "sub")) is True
    for cwd in (None, "", 7, ["x"], "relative/folder"):
        assert in_session_folder(cwd) is False


def test_a_hook_input_that_is_not_an_object_or_has_no_prompt_text_is_refused(
    tmp_path: Path,
) -> None:
    policy = recall_policy()
    array_deployment = _deployment(tmp_path)
    with pytest.raises(SetupError, match="hook input must be an object"):
        prompt_of(["UserPromptSubmit"], array_deployment, policy)
    payload = {"hook_event_name": "UserPromptSubmit", "prompt": 7, "cwd": str(tmp_path)}
    numeric_prompt_deployment = _deployment(tmp_path)
    with pytest.raises(SetupError, match="requires prompt text"):
        prompt_of(payload, numeric_prompt_deployment, policy)


def test_a_web_note_comes_as_a_line_that_says_where_it_was_read(tmp_path: Path) -> None:
    web = {
        "id": "w1",
        "kind": "web",
        "text": "Tea is a drink.",
        "web_source": "https://example.org/tea",
        "web_basis": "stated",
        "web_searched_at": "2026-11-20T10:00:00Z",
    }
    lines, ids = note_lines([web], recall_policy(), 10_000)
    assert ids == ["w1"]
    assert "source: https://example.org/tea" in lines[0]
    assert lines[0].startswith("- [web, stated")


def test_the_real_call_refuses_a_refusal_an_oversize_a_non_json_and_a_non_object_answer() -> None:
    policy = recall_policy()
    with serving(403, b"{}") as url:
        with pytest.raises(SetupError, match=r"refused the search \(HTTP 403\)"):
            fetch(url, {"question": "q"}, "fixture-bearer", policy)
    with serving(200, b"{" + b" " * 100 + b"}") as url:
        small = policy.model_copy(update={"max_response_bytes": 10})
        with pytest.raises(SetupError, match="answer exceeds configured bound"):
            fetch(url, {"question": "q"}, "fixture-bearer", small)
    with serving(200, b"not json at all") as url:
        with pytest.raises(SetupError, match="answer is not JSON"):
            fetch(url, {"question": "q"}, "fixture-bearer", policy)
    with serving(200, b"[1, 2]") as url:
        with pytest.raises(SetupError, match="answer is not an object"):
            fetch(url, {"question": "q"}, "fixture-bearer", policy)


def keyring(tmp_path: Path) -> Path:
    script = tmp_path / "fixture-keyring"
    script.write_text(f"#!{sys.executable}\nimport sys\nsys.stdout.write('fixture-bearer')\n")
    script.chmod(0o700)
    setup = load_config().model_dump(mode="json")
    setup["keyring"]["executable"] = str(script)
    path = tmp_path / "setup.json"
    path.write_text(json.dumps(setup), encoding="utf-8")
    return path


def test_the_bearer_comes_from_the_keyring_entry_named_for_the_instance(tmp_path: Path) -> None:
    deployment = RecallDeployment(instance="aura", cwd=tmp_path, config=keyring(tmp_path))
    access = Access(instance="aura", entry="memory/local", field="token")
    service = load_service().model_copy(update={"access": (access,)})
    assert service_bearer(deployment, service) == "fixture-bearer"
    for entries in ((), (access, access.model_copy(update={"instance": "aura"}))):
        model_copy = load_service().model_copy(update={"access": entries})
        with pytest.raises(SetupError, match="no access entry for this instance"):
            service_bearer(deployment, model_copy)
    other = load_service().model_copy(
        update={"access": (access.model_copy(update={"instance": "elian"}),)}
    )
    with pytest.raises(SetupError, match="no access entry for this instance"):
        service_bearer(deployment, other)


def fixed(answer: dict[str, Any]) -> Any:
    def ask(url: str, body: dict[str, Any], token: str, policy: Any) -> dict[str, Any]:
        return answer

    return ask


def test_a_search_that_cannot_be_reached_is_kept_but_a_refused_one_is_not(tmp_path: Path) -> None:
    policy = recall_policy()
    path = tmp_path / "s1.recall.json"

    def down(url: str, body: dict[str, Any], token: str, bounds: Any) -> dict[str, Any]:
        raise SetupError(f"{recall_hook.UNREACHABLE} (URLError)")

    def refused(url: str, body: dict[str, Any], token: str, bounds: Any) -> dict[str, Any]:
        raise SetupError("memory service refused the search (HTTP 403)")

    down_search = Search("u", "t", down, 0.0)
    with pytest.raises(SetupError, match="unreachable"):
        session_context("what is the rack", path, down_search, policy)
    assert [m.question for m in load_session(path).missed] == ["what is the rack"]
    other = tmp_path / "s2.recall.json"
    refusing_search = Search("u", "t", refused, 0.0)
    with pytest.raises(SetupError, match="refused the search"):
        session_context("what is the rack", other, refusing_search, policy)
    assert load_session(other).missed == ()


def test_a_waiting_search_the_hook_has_no_time_for_waits_untried(tmp_path: Path) -> None:
    policy = recall_policy()
    waiting = (MissedSearch(question="earlier question", at=1.0, tries=0),)
    calls: list[str] = []

    def ask(url: str, body: dict[str, Any], token: str, bounds: Any) -> dict[str, Any]:
        calls.append(body["question"])
        return {}

    spent = Search("u", "t", ask, started=-10_000.0)
    notes, kept = retry_missed(waiting, (1.0, 0.0), spent, policy)
    assert notes == []
    assert kept == waiting
    assert calls == []


def test_a_waiting_search_that_fails_for_the_last_time_leaves_the_queue(tmp_path: Path) -> None:
    policy = recall_policy()
    last = (MissedSearch(question="earlier question", at=1.0, tries=policy.missed_retries - 1),)

    def failing(url: str, body: dict[str, Any], token: str, bounds: Any) -> dict[str, Any]:
        raise SetupError("unreachable")

    notes, kept = retry_missed(
        last, (1.0, 0.0), Search("u", "t", failing, time.monotonic()), policy
    )
    assert notes == []
    assert kept == ()


def test_a_hook_input_over_its_bound_is_a_notice_not_a_failure(tmp_path: Path) -> None:
    policy = recall_policy()
    big = io.StringIO("x" * (policy.max_input_bytes + 1))
    out = run_recall(big, _deployment(tmp_path), policy, fixed({}))
    assert "exceeds configured bound" in out["systemMessage"]


def test_the_command_runs_a_readable_deployment(tmp_path: Path) -> None:
    deployment = tmp_path / "recall.json"
    deployment.write_text(_deployment(tmp_path).model_dump_json(), encoding="utf-8")
    args = argparse.Namespace(deployment=deployment, recall_policy=None)
    no_folder = _payload(tmp_path, "A long enough prompt about the server room.", cwd="else")
    assert run_recall_hook(args, no_folder) == {}


def roots_for(found: Any, tmp_path: Path) -> RecallDeployment:
    config = tmp_path / "continuity.json"
    config.write_text(found.stack.continuity.config.model_dump_json(), encoding="utf-8")
    return RecallDeployment(
        instance=found.instance,
        cwd=tmp_path,
        config=tmp_path / "setup.json",
        briefing_root=found.files.root,
        stack_root=found.stack_root,
        continuity_config=config,
        memory_config=tmp_path / "memory.json",
    )


def embed_with(ask: Any) -> tuple[str, str, Any, Any]:
    return ("http://127.0.0.1:1/v1/embed", "fixture-bearer", ask, recall_policy())


def after_compaction(found: Any, path: Path) -> None:
    save_session(path, SessionState(last_vector=tuple(RETENTION)))
    new_window(path)


def test_carry_over_asks_the_service_for_one_vector_per_question(
    carry: Any, tmp_path: Path
) -> None:
    found, path = carry
    after_compaction(found, path)
    by_text = {"retention": RETENTION, "hearing": HEARING}
    asked: list[list[str]] = []

    def ask(url: str, body: dict[str, Any], token: str, policy: Any) -> dict[str, Any]:
        asked.append(body["texts"])
        return {"vectors": [by_text[text] for text in body["texts"]]}

    carried = carry_part(
        path, roots_for(found, tmp_path), "session-one", embed_with(ask), ("go", set())
    )
    told = carried.text
    assert "(retention) came back after the compaction" in told
    assert "is held, not loaded: hearing" in told
    # The briefing left held is told as a title line: context the delivery log has no row for.
    assert (carried.titles, carried.failed) == (1, False)
    assert len(asked) == 1
    assert sorted(asked[0]) == ["hearing", "retention"]


def test_a_carry_over_answer_that_is_not_one_vector_per_question_loads_everything(
    carry: Any, tmp_path: Path
) -> None:
    found, path = carry
    deployment = roots_for(found, tmp_path)
    for answer in ({"vectors": "none"}, {"vectors": [RETENTION]}, {"vectors": [RETENTION, 7]}):
        after_compaction(found, path)
        told = carry_part(path, deployment, "session-one", embed_with(fixed(answer)), ("go", set()))
        assert told.text.count("came back after the compaction") == 2
        assert told.titles == 0


def test_a_carry_over_that_cannot_be_built_is_a_notice_on_the_prompt(
    carry: Any, tmp_path: Path
) -> None:
    found, path = carry
    wrong = roots_for(found, tmp_path).model_copy(update={"instance": "someone-else"})
    carried = carry_part(path, wrong, "session-one", embed_with(fixed({})), ("go", set()))
    assert carried.failed and carried.titles == 0
    assert carried.text.startswith("Briefing carry-over skipped:")
    assert "differs from the continuity deployment" in carried.text


def test_the_loop_reports_folder_needs_the_stores_memory_configuration(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="loop_reports needs memory_config"):
        RecallDeployment(
            instance="aura",
            cwd=tmp_path,
            config=tmp_path / "setup.json",
            loop_reports=tmp_path / "reports",
        )


def test_a_harness_notice_is_no_prompt(tmp_path: Path) -> None:
    """a background task's notice or a hook's feedback is no one's message."""
    policy = recall_policy()
    for text in ("<task-notification>\n<task-id>x</task-id>", "Stop hook feedback:\nread it"):
        payload = {"hook_event_name": "UserPromptSubmit", "prompt": text, "cwd": str(tmp_path)}
        assert prompt_of(payload, _deployment(tmp_path), policy) is None
    assert policy.peer_prefix == "Another Claude session sent a message:"
