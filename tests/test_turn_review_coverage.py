"""Turn review: refused policies, the note budget, a failed use judgement and the commands."""

import argparse
import io
import json
import urllib.error
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from test_check_trigger import _launch, _owner, _write

from anamnema import check_queue
from anamnema.archive_models import digest
from anamnema.briefing_refresh import RefreshDeployment
from anamnema.briefing_stack import HeldBrief, StackState, stack_policy
from anamnema.delivery_log import PROMPT_CHANNEL, record_delivery
from anamnema.hook_session import SessionState, save_session, state_path
from anamnema.recall_hook import RecallDeployment
from anamnema.setup_config import SetupError
from anamnema.turn_review import (
    ServiceNotes,
    ServiceRoutes,
    check_page,
    held_reviews,
    judge_use,
    review_binding,
    run_flag,
    run_review,
    run_review_hook,
    turn_end,
    turn_review_policy,
    turn_told,
)

ROUTES = ServiceRoutes(
    "http://x/notes",
    "http://x/c",
    "http://x/questions",
    "http://x/conflicts",
    "http://x/use",
    "http://x/card",
)


def deployment(tmp_path: Path, **changes: Any) -> RecallDeployment:
    values: dict[str, Any] = {
        "instance": "aura",
        "cwd": tmp_path,
        "config": tmp_path / "setup.json",
        "state_dir": tmp_path / "s",
    }
    return RecallDeployment(**{**values, **changes})


def refresh_for(tmp_path: Path) -> RefreshDeployment:
    return RefreshDeployment(
        instance="aura",
        briefing_root=tmp_path / "briefings",
        stack_root=tmp_path / "stacks",
        state_directory=tmp_path / "finishing",
        continuity_config=tmp_path / "continuity.json",
    )


def notes_asking(answer: dict[str, Any], seen: list[dict[str, Any]] | None = None):
    def ask(_url: str, body: dict[str, Any], _bearer: str, _policy: Any) -> dict[str, Any]:
        if seen is not None:
            seen.append(body)
        return answer

    return ask


@pytest.mark.parametrize("change", ["timing", "absent", "garbled"])
def test_a_review_policy_that_cannot_be_read_or_outlasts_its_hook_is_refused(
    tmp_path: Path, change: str
) -> None:
    path = tmp_path / "review.json"
    if change == "timing":
        data = turn_review_policy().model_dump(mode="json")
        data["request_timeout_seconds"] = data["hook_timeout_seconds"]
        path.write_text(json.dumps(data), encoding="utf-8")
    elif change == "garbled":
        path.write_bytes(b"\xff\xfe")
    with pytest.raises(SetupError, match="invalid turn review policy"):
        turn_review_policy(path)


def test_the_review_binding_needs_absolute_paths(tmp_path: Path) -> None:
    absolute = tmp_path / "x"
    relative_executable = Path("anamnema")
    review_policy = turn_review_policy()
    with pytest.raises(SetupError, match="paths must be absolute"):
        review_binding(relative_executable, absolute, absolute, review_policy)
    binding = review_binding(absolute, absolute, absolute, turn_review_policy())
    assert binding.command[1] == "review-hook"


def test_the_use_judgement_and_entity_questions_go_through_their_routes() -> None:
    seen: list[dict[str, Any]] = []
    store = ServiceNotes(ROUTES, "b", notes_asking({"ok": True}, seen), turn_review_policy())
    assert store.usefulness("it used n1", ["n1"], True) == {"ok": True}
    assert seen[0] == {"answer": "it used n1", "notes": ["n1"], "first": True}
    assert store.entity_questions() == {"ambiguous": [], "unconfirmed": [], "moves": []}


def test_the_unconfirmed_proposals_are_read_once_per_turn_end() -> None:
    seen: list[dict[str, Any]] = []
    answer = {"concepts": [{"name": "schema-migration"}]}
    store = ServiceNotes(ROUTES, "b", notes_asking(answer, seen), turn_review_policy())
    assert store.unconfirmed() == store.unconfirmed() == [{"name": "schema-migration"}]
    assert seen == [{"unconfirmed_only": True}]


def test_notes_past_the_call_budget_are_left_out_and_not_judged() -> None:
    policy = turn_review_policy().model_copy(update={"max_notes_read": 1, "max_note_calls": 1})
    seen: list[dict[str, Any]] = []
    answer = {"notes": [{"id": "a", "checked_at": "2026-11-01T10:00:00Z"}]}
    store = ServiceNotes(ROUTES, "b", notes_asking(answer, seen), policy)
    assert [n["id"] for n in store.notes(["a", "b"])] == ["a"]
    assert len(seen) == 1
    assert store.judged_at(["a", "b"]) == {"a": "2026-11-01T10:00:00Z"}
    assert len(seen) == 1


def test_a_session_without_a_stack_or_with_one_holds_only_its_undropped_reviews(
    tmp_path: Path,
) -> None:
    refresh = refresh_for(tmp_path)
    assert held_reviews(refresh, "s1") == []
    folder = refresh.stack_root / digest(["aura", "s1"])
    folder.mkdir(parents=True, mode=0o700)
    refresh.stack_root.chmod(0o700)
    state = StackState(
        instance="aura",
        session="s1",
        held={
            "a": HeldBrief(briefing="kept", page=1, content_bytes=5),
            "b": HeldBrief(briefing="gone", page=1, content_bytes=5, dropped=True),
        },
    )
    target = folder / stack_policy().state_file
    target.write_text(state.model_dump_json(), encoding="utf-8")
    target.chmod(0o600)
    reviews = held_reviews(refresh, "s1")
    assert [path.parent.name for path in reviews] == ["kept"]


def test_a_turn_end_without_a_plain_session_or_state_asks_nothing(tmp_path: Path) -> None:
    store = ServiceNotes(ROUTES, "b", notes_asking({}), turn_review_policy())
    stateless = deployment(tmp_path, state_dir=None)
    assert turn_end({"session_id": "s1"}, stateless, None, turn_review_policy(), store) is None
    named = deployment(tmp_path)
    assert turn_end({"session_id": "../x"}, named, None, turn_review_policy(), store) is None


def test_a_job_launched_long_ago_is_listed_as_unreconciled_on_the_check_page(
    tmp_path: Path,
) -> None:
    policy = turn_review_policy()
    state_dir = tmp_path / "s"
    state_dir.mkdir()
    long_ago = datetime.now(UTC) - timedelta(hours=policy.check_task_stale_hours + 1)
    transcript = tmp_path / "t.jsonl"
    _write(transcript, [_owner("hello"), _launch("old", long_ago)])
    queue = state_dir / policy.check_queue_file
    check_queue.save(queue, [check_queue.Entry("n1", "looks stale", check_queue.SOURCE_FLAG)])
    store = ServiceNotes(ROUTES, "b", notes_asking({"notes": [{"id": "n1"}]}), policy)
    turn = {
        "instance": "assistant",
        "session": "s1",
        "due": True,
        "pushed": [],
        "reviews": [],
        "transcript": transcript,
    }
    line = check_page(store, policy, state_dir, turn)
    assert line is not None
    assert "1 note(s) to check" in line
    page = (state_dir / "s1.check-review.md").read_text(encoding="utf-8")
    assert "Unreconciled jobs (no end notice): old" in page
    # The command it prints runs as written, and keeps the verdict's turn.
    assert "anamnema check --file <check.json>" in page


@pytest.mark.parametrize("failure", [SetupError("service down"), urllib.error.URLError("refused")])
def test_a_use_judgement_that_fails_never_blocks_the_turn(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], failure: Exception
) -> None:
    path = state_path(tmp_path / "s", "s1")
    assert path is not None
    save_session(path, SessionState(messages=4, windows=1))
    record_delivery(path, PROMPT_CHANNEL, (4, 1), ["n1"])

    def failing(*_args: Any) -> dict[str, Any]:
        raise failure

    store = ServiceNotes(ROUTES, "b", failing, turn_review_policy())
    judge_use(path, {"last_assistant_message": "It used n1."}, store)
    assert "use not judged" in capsys.readouterr().err


@pytest.mark.parametrize(
    "raw,message",
    [("x" * 200_000, "exceeds configured bound"), ("{not json", "Expecting")],
)
def test_input_that_is_not_a_stop_event_is_a_visible_notice(
    tmp_path: Path, raw: str, message: str
) -> None:
    policy = turn_review_policy().model_copy(update={"max_input_bytes": 100_000})
    out = run_review(io.StringIO(raw), deployment(tmp_path), None, policy)
    assert message in out["systemMessage"]


@pytest.mark.parametrize("payload", [["not", "an", "object"], {"cwd": "somewhere/else"}])
def test_an_event_without_a_usable_folder_is_ignored(tmp_path: Path, payload: object) -> None:
    out = run_review(
        io.StringIO(json.dumps(payload)), deployment(tmp_path), None, turn_review_policy()
    )
    assert out == {}


def test_the_owner_line_needs_a_state_folder_and_a_plain_session(tmp_path: Path) -> None:
    assert turn_told({"session_id": "s1"}, deployment(tmp_path, state_dir=None), None) is None
    assert turn_told({"session_id": "../x"}, deployment(tmp_path), None) is None


def test_the_command_reports_a_deployment_or_a_refresh_file_it_cannot_read(
    tmp_path: Path,
) -> None:
    args = argparse.Namespace(
        deployment=tmp_path / "absent.json", briefings=None, review_policy=None
    )
    assert run_review_hook(args, io.StringIO("{}"))["systemMessage"].startswith(
        "Memory turn review deferred:"
    )
    path = tmp_path / "deployment.json"
    path.write_text(deployment(tmp_path).model_dump_json(), encoding="utf-8")
    args = argparse.Namespace(
        deployment=path, briefings=tmp_path / "absent-refresh.json", review_policy=None
    )
    shown = run_review_hook(args, io.StringIO("{}"))["systemMessage"]
    assert "Memory turn review deferred" in shown


def test_the_command_runs_the_review_with_the_briefings_it_was_given(tmp_path: Path) -> None:
    path = tmp_path / "deployment.json"
    path.write_text(deployment(tmp_path).model_dump_json(), encoding="utf-8")
    briefings = tmp_path / "refresh.json"
    briefings.write_text(refresh_for(tmp_path).model_dump_json(), encoding="utf-8")
    args = argparse.Namespace(deployment=path, briefings=briefings, review_policy=None)
    elsewhere = io.StringIO(json.dumps({"cwd": "somewhere/else"}))
    assert run_review_hook(args, elsewhere) == {}


def test_a_flag_needs_a_reason_and_a_state_folder(tmp_path: Path) -> None:
    path = tmp_path / "deployment.json"
    path.write_text(deployment(tmp_path).model_dump_json(), encoding="utf-8")
    args = argparse.Namespace(
        deployment=path, note="n1", reason="  ", defer=False, review_policy=None
    )
    with pytest.raises(SetupError, match="needs the deployment's state_dir and a reason"):
        run_flag(args)
    stateless = tmp_path / "stateless.json"
    stateless.write_text(deployment(tmp_path, state_dir=None).model_dump_json(), encoding="utf-8")
    args = argparse.Namespace(
        deployment=stateless, note="n1", reason="stale", defer=False, review_policy=None
    )
    with pytest.raises(SetupError, match="needs the deployment's state_dir and a reason"):
        run_flag(args)


def test_the_stale_check_reads_the_latest_cards_and_passes_over_an_unreadable_one() -> None:
    policy = turn_review_policy().model_copy(update={"stale_card_reads": 2})
    asked: list[str] = []

    def ask(url: str, body: dict[str, Any], _token: str, _policy: Any) -> dict[str, Any]:
        assert url == ROUTES.card
        asked.append(str(body["name"]))
        if body["name"] == "pending":
            raise SetupError("card rebuild is pending")
        return {"statements": [{"text": f"{body['name']} line", "notes": ["n1"]}]}

    store = ServiceNotes(ROUTES, "b", ask, policy)
    lines = store.card_lines(["oldest", "pending", "newest"])
    assert asked == ["pending", "newest"]
    assert lines == [("newest", {"text": "newest line", "notes": ["n1"]})]
    off = turn_review_policy().model_copy(update={"stale_card_reads": 0})
    assert ServiceNotes(ROUTES, "b", ask, off).card_lines(["newest"]) == []
