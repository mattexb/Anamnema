"""The open activity list: proposals, their guard, firings, review and the owed review page.

the source project port, alignment feature 4 second half (2026-11-28).
"""

import argparse
import io
import json
from pathlib import Path
from typing import Any

import pytest
from extraction_fixtures import completion
from test_action_lessons import Encoder
from test_action_roads import save
from test_lesson_graph import lessons as lessons
from test_lesson_writer import notes, output
from test_lesson_writer import writer as writer

from anamnema import recall_hook, turn_review
from anamnema.action_hook import action_hook_policy, run_action
from anamnema.action_lessons import ActionLessons
from anamnema.concept_cli import run_concept
from anamnema.concept_store import ConceptStore
from anamnema.concepts import MEMORY_ORIGIN, UNCONFIRMED, Concept, load_vocabulary
from anamnema.hook_session import SessionState, load_session, save_session, state_path
from anamnema.lesson_policy import lesson_policy
from anamnema.lesson_writer import ProposedConcept, checked_proposals
from anamnema.recall_hook import RecallDeployment
from anamnema.setup_config import SetupError
from anamnema.window_hook import run_window, window_hook_policy

NAME = "schema-migration"
PROPOSAL = {
    "definition": "Changing a database schema with a migration tool.",
    "aliases": ["alembic upgrade"],
    "fires_on": {"tool": "Bash", "command": "alembic upgrade head"},
    "not_on": {"tool": "Bash", "command": "alembic history"},
}
MIGRATE = {"command": "alembic upgrade head"}
CONCEPT = Concept(
    id=NAME,
    definition=str(PROPOSAL["definition"]),
    aliases=("alembic upgrade",),
    status=UNCONFIRMED,
    origin=MEMORY_ORIGIN,
)


def _propose(graph: Any, owner: str) -> ConceptStore:
    store = ConceptStore(graph.store)
    examples = ({"tool": "Bash", "command": "alembic upgrade head"}, {"tool": "Bash"})
    store.write_proposed(owner, CONCEPT, examples, "proposed while writing lessons", "fixture")
    return store


def test_the_lesson_writer_proposes_nothing_and_a_made_up_name_is_left_off(writer: Any) -> None:
    """Only the note-to-concept linker proposes (the source project): the writer is asked for none, and a
    name it makes up anyway is refused and left off its lesson, never stored."""
    generator, model = writer
    body = output()
    body["lessons"]["L1"]["concepts"] = [NAME]
    body["proposed"] = {NAME: PROPOSAL}
    model.chat_replies.append(completion(json.dumps(body)))
    judged = generator.judged("owner", notes(), [], [])
    assert judged.proposals == []
    assert judged.rejected[0]["id"] == NAME
    assert "does not propose" in judged.rejected[0]["problems"][0]
    assert judged.lessons[0].content.concepts == ()
    sent = model.calls[-1]["messages"][0]["content"]
    assert "The concept list is not closed." not in sent


def test_the_guard_keeps_a_good_proposal_and_refuses_a_short_alias() -> None:
    """The guard the linker runs (checked_proposals)."""
    good, _ = checked_proposals(
        {NAME: ProposedConcept.model_validate_json(json.dumps(PROPOSAL))}, load_vocabulary(), {}, 5
    )
    assert [p.concept.id for p in good] == [NAME]
    short = ProposedConcept.model_validate_json(json.dumps({**PROPOSAL, "aliases": ["mig"]}))
    kept, refused = checked_proposals({NAME: short}, load_vocabulary(), {}, 5)
    assert kept == []
    assert any("shorter than" in p for p in refused[0]["problems"])


def test_a_live_proposal_is_offered_and_may_be_named(writer: Any) -> None:
    generator, model = writer
    body = output()
    body["lessons"]["L1"]["concepts"] = [NAME]
    model.chat_replies.append(completion(json.dumps(body)))
    judged = generator.judged("owner", notes(), [], [CONCEPT])
    assert judged.lessons[0].content.concepts == (NAME,)
    assert "(proposed, unconfirmed)" in model.calls[-1]["messages"][0]["content"]


def test_a_proposal_brings_nothing_but_records_its_firing_until_confirmed(lessons: Any) -> None:
    owner, graph = lessons
    store = _propose(graph, owner)
    save(owner, graph, "lesson-migrate", (NAME,))
    finder = ActionLessons(graph.store, Encoder(), lesson_policy())
    found = finder.fitting(owner, "Bash\ncommand: alembic upgrade head", None, "Bash", MIGRATE)
    assert found["lessons"] == []
    assert found["fired"] == [NAME]
    assert found["advised"] == []
    fired = store.proposed(owner)[0]
    assert fired["fired"] == 1
    assert fired["fired_action"] == "Bash: alembic upgrade head"
    store.review(owner, NAME, "confirm", {}, "it fired on a real migration", {NAME})
    found = finder.fitting(owner, "Bash\ncommand: alembic upgrade head", None, "Bash", MIGRATE)
    assert [(i["id"], i["via"]) for i in found["lessons"]] == [("lesson-migrate", [NAME])]
    assert found["fired"] == []
    assert found["advised"] == [NAME]


def test_a_spent_concept_a_met_target_and_the_review_itself_bring_nothing(lessons: Any) -> None:
    owner, graph = lessons
    store = _propose(graph, owner)
    save(owner, graph, "lesson-migrate", (NAME,))
    store.fired(owner, [NAME], "Bash: alembic upgrade head")
    store.review(owner, NAME, "confirm", {}, "it fired on a real migration", {NAME})
    finder = ActionLessons(graph.store, Encoder(), lesson_policy())
    action = "Bash\ncommand: alembic upgrade head"
    spent = finder.fitting(owner, action, None, "Bash", MIGRATE, (True, frozenset({NAME})))
    met = finder.fitting(owner, action, None, "Bash", MIGRATE, (False, frozenset()))
    assert spent["lessons"] == []
    assert met["lessons"] == []
    review = {"command": "anamnema concept --instance x --fix y --aliases alembic upgrade"}
    assert finder.fitting(owner, "Bash\nreview", None, "Bash", review)["lessons"] == []


def test_confirm_needs_a_firing_and_merge_and_drop_move_the_lessons(lessons: Any) -> None:
    owner, graph = lessons
    store = _propose(graph, owner)
    save(owner, graph, "lesson-migrate", (NAME,))
    with pytest.raises(SetupError, match="never fired"):
        store.review(owner, NAME, "confirm", {}, "looks right", {NAME})
    store.review(owner, NAME, "fix", {"aliases": ["alembic migrate"]}, "real word", {NAME})
    assert store.proposed(owner)[0]["aliases"] == ["alembic migrate"]
    with pytest.raises(SetupError, match="exists"):
        store.review(owner, NAME, "merge", {"into": "no-such"}, "dup", {NAME})
    store.review(
        owner, NAME, "merge", {"into": "test-database"}, "same activity", {"test-database"}
    )
    assert store.proposed(owner) == []
    assert [r["id"] for r in store.lessons(owner, "test-database")] == ["lesson-migrate"]
    label = graph.store.settings.lesson_label
    rows = graph.store.read(
        f"MATCH (l:{label} {{lesson_id:'lesson-migrate', instance:$owner}}) "
        "RETURN l.concepts AS concepts",
        owner=owner,
    )
    assert [r["concepts"] for r in rows] == [["test-database"]]
    empty_selection = set()
    with pytest.raises(SetupError, match="no proposed concept"):
        store.review(owner, NAME, "drop", {}, "gone", empty_selection)


def test_drop_takes_the_proposal_off_its_lessons(lessons: Any) -> None:
    owner, graph = lessons
    store = _propose(graph, owner)
    save(owner, graph, "lesson-migrate", (NAME,))
    store.review(owner, NAME, "drop", {}, "too broad", set())
    assert store.lessons(owner, NAME) == []
    assert store.proposed(owner) == []
    status = store.reviews(owner)[0]
    assert status["status"] == "dropped"
    assert json.loads(status["reviews"][0])["decision"] == "drop"


def test_the_review_command_reports_and_decides(lessons: Any) -> None:
    owner, graph = lessons
    _propose(graph, owner)

    def args(**given: Any) -> argparse.Namespace:
        fields = dict.fromkeys(
            ("show", "confirm", "fix", "merge", "drop", "into", "reason", "definition"), None
        )
        fields.update(aliases=None, alias=None, write_suffixes=None, operators=None)
        return argparse.Namespace(instance=owner, **{"status": False, **fields, **given})

    shown = run_concept(args(show=NAME), graph.store)
    assert shown["name"] == NAME
    assert shown["lessons"] == []
    reasonless_args = args(drop=NAME)
    with pytest.raises(SetupError, match="--reason"):
        run_concept(reasonless_args, graph.store)
    fixed = run_concept(args(fix=NAME, alias=["--re-add"], reason="a dash alias"), graph.store)
    assert fixed == {"concept": NAME, "decision": "fix"}
    status = run_concept(args(status=True), graph.store)
    assert status["concepts"] == {"unconfirmed": 1}
    assert status["reviews"] == {"fix": 1}


@pytest.fixture
def bearer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recall_hook, "service_bearer", lambda _d, _s: "fixture-bearer")


def _deployment(tmp_path: Path) -> RecallDeployment:
    return RecallDeployment(
        instance="aura", cwd=tmp_path, config=tmp_path / "setup.json", state_dir=tmp_path / "s"
    )


def _event(tmp_path: Path, **data: Any) -> io.StringIO:
    return io.StringIO(json.dumps({"session_id": "s1", "cwd": str(tmp_path), **data}))


def test_the_hook_keeps_the_window_state_and_spends_a_concept_budget(
    tmp_path: Path, bearer: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anamnema import action_hook

    monkeypatch.setattr(action_hook, "first_mentions", lambda *_args: None)
    sent: list[dict[str, Any]] = []

    def ask(_url: str, body: dict[str, Any], _token: str, _policy: Any) -> dict[str, Any]:
        sent.append(body)
        return {"lessons": [], "always": [], "fired": [NAME], "advised": ["write-code"]}

    policy = action_hook_policy().model_copy(update={"action_concept_budget": 2})
    for _ in range(3):
        stream = _event(
            tmp_path, hook_event_name="PreToolUse", tool_name="Bash", tool_input=MIGRATE
        )
        run_action(stream, _deployment(tmp_path), policy, ask)
    assert [b["new_target"] for b in sent] == [True, False, False]
    assert [b["spent"] for b in sent] == [[], [], ["write-code"]]
    state = load_session(tmp_path / "s" / "s1.recall.json")
    assert state.fired == (NAME,)
    assert state.advised == {"write-code": 3}
    assert len(state.components) == 1


def test_a_compaction_starts_a_new_window_and_keeps_what_is_owed(tmp_path: Path) -> None:
    path = state_path(tmp_path / "s", "s1")
    assert path is not None
    kept = {"fired": (NAME,), "review_owed": {NAME: "{}"}}
    save_session(path, SessionState(pushed=("n1",), components=("k",), advised={"x": 4}, **kept))
    policy = window_hook_policy()
    run_window(_event(tmp_path, source="startup"), _deployment(tmp_path), policy)
    assert load_session(path).pushed == ("n1",)
    run_window(_event(tmp_path, source="compact"), _deployment(tmp_path), policy)
    state = load_session(path)
    assert state.pushed == ()
    assert state.components == ()
    assert state.advised == {}
    assert state.fired == (NAME,)
    assert state.review_owed == {NAME: "{}"}


def test_a_fired_proposal_holds_every_turn_end_until_it_is_decided(
    tmp_path: Path, bearer: None
) -> None:
    proposal = {"name": NAME, "status": UNCONFIRMED, **PROPOSAL, "fired_action": "Bash: x"}
    live = [proposal]

    def ask(url: str, body: dict[str, Any], _token: str, _policy: Any) -> dict[str, Any]:
        if url.endswith("/v1/concepts"):
            return {"concepts": list(live)}
        return {"notes": [], "absent": list(body["notes"])}

    path = state_path(tmp_path / "s", "s1")
    assert path is not None
    save_session(path, SessionState(fired=(NAME,)))
    policy = turn_review.turn_review_policy().model_copy(update={"review_every_turns": 1})
    stop = turn_review.run_review(_event(tmp_path), _deployment(tmp_path), None, policy, ask)
    assert "1 unconfirmed activity concept(s) fired; review 1 of 1" in stop["reason"]
    page = (tmp_path / "s" / "s1.concept-review.md").read_text(encoding="utf-8")
    assert f"## {NAME} (FIRED)" in page
    assert "anamnema concept" in page
    assert load_session(path).fired == ()
    assert NAME in load_session(path).review_owed
    held = _event(tmp_path, stop_hook_active=True)
    again = turn_review.run_review(held, _deployment(tmp_path), None, policy, ask)
    assert again["decision"] == "block"
    assert "still have no decision" in again["reason"]
    live.clear()  # decided: confirmed, merged or dropped
    held = _event(tmp_path, stop_hook_active=True)
    assert turn_review.run_review(held, _deployment(tmp_path), None, policy, ask) == {}
    assert load_session(path).review_owed == {}


def test_a_reviewed_name_stays_decided_when_proposed_again(writer: Any) -> None:
    """A dropped name is refused by the guard; in a lesson a dropped one is left off and a
    merged one becomes its target."""
    proposal = {NAME: ProposedConcept.model_validate_json(json.dumps(PROPOSAL))}
    kept, refused = checked_proposals(proposal, load_vocabulary(), {NAME: ""}, 5)
    assert kept == []
    assert "was reviewed: dropped" in refused[0]["problems"][0]
    generator, model = writer
    body = output()
    body["lessons"]["L1"]["concepts"] = [NAME]
    model.chat_replies.append(completion(json.dumps(body)))
    dropped = generator.judged("owner", notes(), [], [], {NAME: ""})
    assert dropped.lessons[0].content.concepts == ()
    model.chat_replies.append(completion(json.dumps(body)))
    merged = generator.judged("owner", notes(), [], [], {NAME: "test-database"})
    assert merged.lessons[0].content.concepts == ("test-database",)


def test_the_store_lists_the_reviewed_names(lessons: Any) -> None:
    owner, graph = lessons
    store = _propose(graph, owner)
    store.review(owner, NAME, "drop", {}, "too broad", set())
    assert store.closed(owner) == {NAME: ""}
    examples = ({"tool": "Bash", "command": "alembic upgrade head"}, {"tool": "Bash"})
    store.write_proposed(owner, CONCEPT, examples, "again", "fixture")
    assert store.proposed(owner) == []
    assert store.closed(owner) == {NAME: ""}


def test_a_met_target_brings_only_its_rule_lessons(lessons: Any) -> None:
    """the source project returns before its advice for a target met in the window."""
    from test_action_lessons import save as save_near

    owner, graph = lessons
    save_near(owner, graph, "lesson-near")
    finder = ActionLessons(graph.store, Encoder(), lesson_policy())
    action = "Edit retention.py"
    target = {"file_path": "/home/u/p/retention.py"}
    first = finder.fitting(owner, action, None, "Edit", target)
    again = finder.fitting(owner, action, None, "Edit", target, (False, frozenset()))
    assert [i["id"] for i in first["lessons"]] == ["lesson-near"]
    assert again["lessons"] == []


def test_the_page_step_empties_fired_even_with_no_page(tmp_path: Path, bearer: None) -> None:
    """Every fired proposal decided before the stop leaves nothing to ask again."""

    def ask(url: str, body: dict[str, Any], _token: str, _policy: Any) -> dict[str, Any]:
        if url.endswith("/v1/concepts"):
            return {"concepts": []}
        return {"notes": [], "absent": list(body["notes"])}

    path = state_path(tmp_path / "s", "s1")
    assert path is not None
    save_session(path, SessionState(fired=(NAME,)))
    policy = turn_review.turn_review_policy().model_copy(
        update={"review_every_turns": 1, "oddity_report": False}
    )
    assert turn_review.run_review(_event(tmp_path), _deployment(tmp_path), None, policy, ask) == {}
    assert load_session(path).fired == ()
    # With the oddity report on, the same empty review asks that one question.
    save_session(path, SessionState(fired=(NAME,)))
    asking = policy.model_copy(update={"oddity_report": True})
    answer = turn_review.run_review(_event(tmp_path), _deployment(tmp_path), None, asking, ask)
    assert "name anything the memory did oddly" in str(answer)
