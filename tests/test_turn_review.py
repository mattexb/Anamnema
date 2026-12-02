"""The Stop hook's turn-end review (the source project stop port, alignment feature 3, 2026-11-28)."""

import argparse
import io
import json
from pathlib import Path
from typing import Any

import pytest

from anamnema import check_queue, recall_hook, turn_review
from anamnema.hook_session import SessionState, load_session, save_session, state_path
from anamnema.recall_hook import RecallDeployment
from anamnema.setup_config import SetupError

RULE = {"id": "r1", "kind": "principle", "status": "active", "text": "Run the gate once."}
FACT = {
    "id": "f1",
    "kind": "fact",
    "status": "active",
    "text": "The reranker port is 8095 on the laptop since November.",
}


@pytest.fixture
def bearer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recall_hook, "_bearer", lambda _d, _s: "fixture-bearer")


def _deployment(tmp_path: Path) -> RecallDeployment:
    return RecallDeployment(
        instance="aura", cwd=tmp_path, config=tmp_path / "setup.json", state_dir=tmp_path / "s"
    )


def _notes(
    checked: dict[str, str] | None = None,
    calls: list[list[str]] | None = None,
    extra: tuple[dict[str, Any], ...] = (),
) -> Any:
    known = {n["id"]: n for n in (RULE, FACT, *extra)}

    def ask(_url: str, body: dict[str, Any], _token: str, _policy: Any) -> dict[str, Any]:
        ids = [str(i) for i in body["notes"]]
        if calls is not None:
            calls.append(ids)
        found = [{**known[i], "checked_at": (checked or {}).get(i)} for i in ids if i in known]
        return {"notes": found, "absent": [i for i in ids if i not in known]}

    return ask


def _stop(tmp_path: Path, message: str = "Done.", **extra: Any) -> io.StringIO:
    data = {
        "hook_event_name": "Stop",
        "session_id": "s1",
        "cwd": str(tmp_path),
        "transcript_path": str(tmp_path / "t.jsonl"),
        "last_assistant_message": message,
        **extra,
    }
    return io.StringIO(json.dumps(data))


def _session(tmp_path: Path, **fields: Any) -> Path:
    path = state_path(tmp_path / "s", "s1")
    assert path is not None
    save_session(path, SessionState(**fields))
    return path


def test_a_review_stop_holds_the_turn_with_the_notes_to_check(tmp_path: Path, bearer: None) -> None:
    policy = turn_review.turn_review_policy().model_copy(update={"review_every_turns": 2})
    _session(tmp_path, pushed=("r1", "f1"))
    first = turn_review.run_review(_stop(tmp_path), _deployment(tmp_path), None, policy, _notes())
    assert first == {}  # not a review stop yet
    held = turn_review.run_review(_stop(tmp_path), _deployment(tmp_path), None, policy, _notes())
    assert held["decision"] == "block"
    assert "1 note(s) to check" in held["reason"]
    assert "memory housekeeping performed" in held["reason"]
    page = (tmp_path / "s" / "s1.check-review.md").read_text(encoding="utf-8")
    assert "## r1" in page
    assert "## f1" not in page  # only a note that never fades is read anew
    state = load_session(tmp_path / "s" / "s1.recall.json")
    assert state.review_turns == 0


def test_a_turn_already_held_is_never_held_again(tmp_path: Path, bearer: None) -> None:
    policy = turn_review.turn_review_policy().model_copy(update={"review_every_turns": 1})
    _session(tmp_path, pushed=("r1",))
    again = _stop(tmp_path, stop_hook_active=True)
    assert turn_review.run_review(again, _deployment(tmp_path), None, policy, _notes()) == {}


def test_a_line_called_stale_is_settled_at_once(tmp_path: Path, bearer: None) -> None:
    _session(tmp_path, pushed=("f1",))
    reply = "That note is outdated: the reranker port on the laptop moved since November."
    out = turn_review.run_review(
        _stop(tmp_path, reply),
        _deployment(tmp_path),
        None,
        turn_review.turn_review_policy(),
        _notes(),
    )
    assert "called a memory line stale or wrong" in out["reason"]
    page = (tmp_path / "s" / "s1.stale-review.md").read_text(encoding="utf-8")
    assert "f1" in page


def test_a_checked_note_settles_its_entry_and_a_gone_note_too(tmp_path: Path, bearer: None) -> None:
    deployment = _deployment(tmp_path)
    queue = tmp_path / "s" / "check-queue.json"
    entries = [
        check_queue.Entry(
            "f1", "two ports", check_queue.SOURCE_FLAG, queued_at="2026-11-28T10:00:00+00:00"
        ),
        check_queue.Entry(
            "gone", "deleted", check_queue.SOURCE_FLAG, queued_at="2026-11-28T10:00:00+00:00"
        ),
    ]
    check_queue.save(queue, entries)
    _session(tmp_path)
    turn_review.run_review(
        _stop(tmp_path),
        deployment,
        None,
        turn_review.turn_review_policy(),
        _notes({"f1": "2026-11-28T11:00:00Z"}),
    )
    assert [e.state for e in check_queue.load(queue)] == [check_queue.CHECKED] * 2


def test_the_suspects_of_held_briefings_join_the_list(tmp_path: Path) -> None:
    from anamnema.archive_models import digest
    from anamnema.briefing_refresh import RefreshDeployment
    from anamnema.briefing_stack import HeldBrief, StackState, stack_policy

    refresh = RefreshDeployment(
        instance="aura",
        briefing_root=tmp_path / "b",
        stack_root=tmp_path / "st",
        state_directory=tmp_path / "n",
        continuity_config=tmp_path / "c.json",
    )
    folder = tmp_path / "st" / digest(["aura", "s1"])
    folder.mkdir(parents=True)
    held = {"k": HeldBrief(briefing="brief-1", page=1, content_bytes=10)}
    state = StackState(instance="aura", session="s1", held=held)
    stack_file = folder / stack_policy().state_file
    stack_file.write_text(state.model_dump_json(), encoding="utf-8")
    stack_file.chmod(0o600)
    review = tmp_path / "b" / digest("aura") / "brief-1" / "review.md"
    review.parent.mkdir(parents=True)
    review.write_text("## Suspect\n\n- n9: two dates\n", encoding="utf-8")
    assert turn_review.held_reviews(refresh, "s1") == [review]
    found = check_queue.review_suspects(turn_review.held_reviews(refresh, "s1"), "s1")
    assert [(e.note, e.reason) for e in found] == [("n9", "two dates")]


def test_flag_queues_and_defers(tmp_path: Path) -> None:
    deployment_file = tmp_path / "recall.json"
    deployment_file.write_text(_deployment(tmp_path).model_dump_json(), encoding="utf-8")

    def args(**given: Any) -> argparse.Namespace:
        values = {
            "deployment": deployment_file,
            "note": "n1",
            "reason": "two values",
            "defer": False,
            "review_policy": None,
        }
        return argparse.Namespace(**{**values, **given})

    assert turn_review.run_flag(args())["changed"] == 1
    deferred = turn_review.run_flag(args(defer=True, reason="archive unreachable"))
    assert deferred["counts"][check_queue.DEFERRED] == 1


def test_an_outage_is_a_visible_notice(tmp_path: Path, bearer: None) -> None:
    def down(*_args: Any) -> dict[str, Any]:
        raise SetupError("memory service unreachable (URLError)")

    _session(tmp_path, pushed=("r1",))
    policy = turn_review.turn_review_policy().model_copy(update={"review_every_turns": 1})
    out = turn_review.run_review(_stop(tmp_path), _deployment(tmp_path), None, policy, down)
    assert out["systemMessage"].startswith("Memory turn review skipped")


def test_the_review_is_bound_to_stop(tmp_path: Path) -> None:
    binding = turn_review.review_binding(
        tmp_path / "anamnema",
        tmp_path / "r.json",
        tmp_path / "b.json",
        turn_review.turn_review_policy(),
    )
    assert binding.event == "Stop"
    assert binding.command[1] == "review-hook"


def test_the_review_reads_its_notes_in_one_call(tmp_path: Path, bearer: None) -> None:
    """One batch call, never one per note against the shared rate limit."""
    policy = turn_review.turn_review_policy().model_copy(update={"review_every_turns": 1})
    _session(tmp_path, pushed=("r1", "f1"))
    calls: list[list[str]] = []
    turn_review.run_review(
        _stop(tmp_path), _deployment(tmp_path), None, policy, _notes(calls=calls)
    )
    assert calls == [["r1", "f1"]]


def test_the_newest_notes_brought_are_read_and_repeats_never_read_anew(
    tmp_path: Path, bearer: None
) -> None:
    """The cap keeps the newest; a merged repeat is no reading."""
    repeat = {"id": "r2", "kind": "principle", "status": "active", "repeat_of": "r1"}
    policy = turn_review.turn_review_policy().model_copy(
        update={"review_every_turns": 1, "max_notes_read": 2}
    )
    _session(tmp_path, pushed=("old1", "old2", "r2", "r1"))
    calls: list[list[str]] = []
    turn_review.run_review(
        _stop(tmp_path),
        _deployment(tmp_path),
        None,
        policy,
        _notes(calls=calls, extra=(repeat,)),
    )
    assert calls[0] == ["r2", "r1"]
    page = (tmp_path / "s" / "s1.check-review.md").read_text(encoding="utf-8")
    assert "## r1" in page
    assert "## r2" not in page


def test_a_folder_climbing_out_of_the_project_is_not_the_project(tmp_path: Path) -> None:
    """Compared normalised, "<project>/../elsewhere" is outside."""
    deployment = _deployment(tmp_path)
    assert recall_hook.in_project(str(tmp_path / "src"), deployment)
    assert not recall_hook.in_project(str(tmp_path / ".." / "elsewhere"), deployment)
    assert not recall_hook.in_project(str(tmp_path / "src" / ".." / ".." / "x"), deployment)


def test_the_batch_route_lists_absent_notes() -> None:
    from anamnema.graph_store import GraphStore, MemoryDenied
    from anamnema.memory_service import NotesBatchRequest, notes_batch

    class Store(GraphStore):
        def __init__(self) -> None:
            pass

        def note(self, instance: str, identity: str) -> dict[str, Any]:
            if identity == "gone":
                raise MemoryDenied("absent")
            return {"id": identity}

    found = notes_batch(Store(), "aura", NotesBatchRequest(notes=("a", "gone", "a")))
    assert found == {"notes": [{"id": "a"}], "absent": ["gone"]}
