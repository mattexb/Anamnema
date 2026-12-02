"""Whether a delivered note was used, and fading (the source project usefulness port, feature 13)."""

import json
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from search_fixtures import SearchHTTP
from test_graph import note

from anamnema.delivery_log import PROMPT_CHANNEL, delivery_path, record_delivery, turn_notes
from anamnema.graph_store import query
from anamnema.hook_session import SessionState, load_session, save_session
from anamnema.retrieval import Retriever
from anamnema.retrieval_config import load_retrieval
from anamnema.search_services import CPUEncoder, LocalJSON, load_search_services
from anamnema.setup_config import Endpoint
from anamnema.turn_review import ServiceNotes, judge_use
from anamnema.usefulness import faded, judge, record_use, usefulness_policy

NEAR = (1.0, 0.0, 0.0, 0.0)


def test_a_note_fades_after_being_judged_often_and_never_used() -> None:
    policy = usefulness_policy()
    worn = {"kind": "fact", "use_judged": 5, "useful": 0}
    assert faded(worn, set(), policy)
    assert not faded({**worn, "useful": 1}, set(), policy)  # one use brings it back
    assert not faded({**worn, "use_judged": 4}, set(), policy)
    assert not faded({**worn, "kind": "principle"}, set(), policy)  # a rule never fades
    assert not faded(worn, {"person"}, policy)  # nor a note about a person
    assert not faded(worn, set(), policy.model_copy(update={"fade_after": None}))
    assert judge({"a": 0.9, "b": 0.85, "c": -1.0}, policy) == (["a"], [])  # misses not counted


def test_the_delivery_log_keeps_windows_apart(tmp_path: Path) -> None:
    path = tmp_path / "s1.recall.json"
    record_delivery(path, PROMPT_CHANNEL, (6, 0), ["a", "b"])
    record_delivery(path, PROMPT_CHANNEL, (6, 1), ["c"])
    record_delivery(path, "action", (6, 1), ["d"])
    record_delivery(path, PROMPT_CHANNEL, (6, 1), [])
    assert turn_notes(path, 6, 0) == ["a", "b"]
    assert turn_notes(path, 6, 1) == ["c"]
    assert turn_notes(path, 7, 1) == []
    # A delivery whose only content is a faded note is still a row.
    record_delivery(path, PROMPT_CHANNEL, (8, 1), [], ["worn"])
    rows = [json.loads(line) for line in delivery_path(path).read_text().splitlines()]
    assert rows[-1]["notes"] == []
    assert rows[-1]["faded"] == ["worn"]
    assert len(rows) == 4
    assert turn_notes(path, 8, 1) == []
    assert delivery_path(path).stat().st_mode & 0o777 == 0o600


@pytest.fixture
def encoder() -> Iterator[CPUEncoder]:
    with SearchHTTP() as server:
        policy = load_search_services().model_copy(update={"dimensions": 4})
        connection = LocalJSON(
            Endpoint(host="127.0.0.1", port=server.server.server_port),
            policy,
            "fixture-search-token",
            policy.timeout_seconds,
        )
        yield CPUEncoder(connection)


def test_an_answer_that_uses_a_note_counts_it_once(graph: Any, encoder: CPUEncoder) -> None:
    owner = "use-" + uuid.uuid4().hex[:12]
    graph.put(owner, (note(owner, "a", passage_vector=NEAR, query_vector=NEAR, pieces=()),))
    policy = usefulness_policy()
    used = record_use(graph, encoder, owner, ("It stays fourteen days.", ["a"], True), policy)
    assert used == {"used": ["a"], "unused": [], "judged": 1}
    again = record_use(graph, encoder, owner, ("Kept fourteen days.", ["a"], False), policy)
    assert again["judged"] == 0  # the same message held open: the delivery counted once
    plain = record_use(graph, encoder, owner, ("Something else.", ["a"], True), policy)
    assert plain == {"used": [], "unused": [], "judged": 1}  # 0.8: neither used nor unused
    stored = graph.note(owner, "a")
    assert stored["useful"] == 2
    assert stored["use_judged"] == 2
    assert stored["not_useful"] == 0


def test_a_faded_note_is_marked_in_the_search_header(graph: Any, encoder: CPUEncoder) -> None:
    owner = "fade-" + uuid.uuid4().hex[:12]
    graph.put(
        owner,
        (
            note(owner, "worn", passage_vector=NEAR, query_vector=NEAR, pieces=()),
            note(
                owner,
                "rule",
                kind="principle",
                text="Check retention against the source before relying on it.",
                passage_vector=NEAR,
                query_vector=NEAR,
                pieces=(),
            ),
        ),
    )
    graph.write(
        lambda tx: query(
            tx,
            f"MATCH (n:{graph.settings.note_label} {{instance:$o}}) SET n.use_judged = 5",
            o=owner,
        )
    )
    settings = load_retrieval().model_copy(update={"rerank_enabled": False})
    found = Retriever(graph, settings).recall(owner, "retention", NEAR, (), None, 1)
    marks = {n["id"]: n.get("faded", False) for n in found["notes"]}
    assert marks == {"worn": True, "rule": False}


class Notes(ServiceNotes):
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str], bool]] = []

    def usefulness(self, answer: str, notes: list[str], first: bool) -> dict[str, Any]:
        self.calls.append((answer, notes, first))
        return {}


def test_the_turn_end_judges_a_message_once(tmp_path: Path) -> None:
    path = tmp_path / "s1.recall.json"
    save_session(path, SessionState(messages=3, windows=1))
    record_delivery(path, PROMPT_CHANNEL, (3, 1), ["a"])
    store = Notes()
    judge_use(path, {"last_assistant_message": "the answer"}, store)
    judge_use(path, {"last_assistant_message": "held, again"}, store)
    assert store.calls == [("the answer", ["a"], True), ("held, again", ["a"], False)]
    assert load_session(path).use_judged == "1:3"
    judge_use(path, {"last_assistant_message": ""}, store)
    assert len(store.calls) == 2


def test_an_incorrect_link_stops_bringing_the_note_and_restore_undoes_it(graph: Any) -> None:
    """the source project fit: one link judged, the note unchanged, the verdict kept with its history."""
    import argparse

    from anamnema.briefing_select import brief_selector, select_briefing
    from anamnema.fit_cli import run_fit, run_rating
    from anamnema.setup_config import SetupError

    owner = "fit-" + uuid.uuid4().hex[:12]
    graph.put(owner, (note(owner, "a", passage_vector=NEAR, query_vector=NEAR, pieces=()),))
    group = "topic-" + owner

    def link(tx: Any) -> None:
        query(
            tx,
            f"CREATE (g:{graph.settings.group_label} {{id:$g, instance:$o, kind:'topic'}}) "
            f"WITH g MATCH (n:{graph.settings.note_label} {{instance:$o, note_id:'a'}}) "
            "CREATE (n)-[:IN_GROUP]->(g)",
            g=group,
            o=owner,
        )

    graph.write(link)
    selector = (brief_selector("group:" + group),)
    assert [n["id"] for n in select_briefing(graph, owner, selector, 10).notes] == ["a"]
    verdict = argparse.Namespace(
        instance=owner,
        note="a",
        subject="group:" + group,
        reason="about another project",
        check_id="fit-1",
        by=None,
        restore=False,
    )
    judged = run_fit(verdict, graph)
    assert judged["fit"] == "incorrect"
    assert judged["judged"] == 1
    assert select_briefing(graph, owner, selector, 10).notes == []
    before = graph.note(owner, "a")
    restored = run_fit(argparse.Namespace(**{**vars(verdict), "restore": True}), graph)
    assert restored["fit"] == "restored"
    assert graph.note(owner, "a") == before
    assert [n["id"] for n in select_briefing(graph, owner, selector, 10).notes] == ["a"]
    group_args = argparse.Namespace(**{**vars(verdict), "subject": "group:none"})
    with pytest.raises(SetupError, match="no link"):
        run_fit(group_args, graph)
    # A concept link is judged too (the linker's); a note without one has nothing to judge.
    concept_args = argparse.Namespace(**{**vars(verdict), "subject": "concept:x"})
    with pytest.raises(SetupError, match="no link to concept:x"):
        run_fit(concept_args, graph)
    topic_args = argparse.Namespace(**{**vars(verdict), "subject": "topic:x"})
    with pytest.raises(SetupError, match="group:<id> or a concept:<name>"):
        run_fit(topic_args, graph)
    rating = run_rating(argparse.Namespace(instance=owner, note="a", history=False), graph)
    assert rating["note"] == "a"
    assert rating["usefulness"] == 0.5
    assert rating["about_now"]


def test_a_faded_note_in_the_search_answer_is_named_in_the_log(tmp_path: Path) -> None:
    """The log is how the fading level is checked (the source project _deliver)."""
    import time

    from anamnema.recall_hook import Search, recall_policy, session_context

    found = {
        "query_vector": [1.0, 0.0, 0.0, 0.0],
        "notes": [{"id": "worn", "kind": "fact", "text": "An old note.", "faded": True}],
    }
    search = Search("http://unused", "bearer", lambda *_a: found, time.monotonic())
    path = tmp_path / "s1.recall.json"
    save_session(path, SessionState(messages=2, windows=1))
    assert session_context("what about the old note", path, search, recall_policy()) == ""
    rows = [json.loads(line) for line in delivery_path(path).read_text().splitlines()]
    assert [(r["notes"], r["faded"], r["message"]) for r in rows] == [([], ["worn"], 2)]


def test_advice_kinds_never_come_with_a_prompt_and_are_never_judged_for_it(
    tmp_path: Path,
) -> None:
    """the source project prompt_skip_kinds: a failure, principle or rule travels on the action road, as a
    lesson or a linked note before its action; a prompt brings only the other kinds, and the
    delivery log (what usefulness judges) names only what was shown."""
    import time

    from anamnema.recall_hook import Search, recall_policy, render, session_context

    found = {
        "query_vector": [1.0, 0.0, 0.0, 0.0],
        "notes": [
            {"id": "plain", "kind": "fact", "text": "The archive keeps fourteen days."},
            {"id": "mistake", "kind": "failure", "text": "A commit went out with a red gate."},
            {"id": "habit", "kind": "rule", "text": "Run the gate before calling work done."},
        ],
    }
    search = Search("http://unused", "bearer", lambda *_a: found, time.monotonic())
    path = tmp_path / "s1.recall.json"
    save_session(path, SessionState(messages=1, windows=1))
    context = session_context("what about the archive", path, search, recall_policy())
    assert "fourteen days" in context
    assert "red gate" not in context
    assert "gate before" not in context
    rows = [json.loads(line) for line in delivery_path(path).read_text().splitlines()]
    assert [r["notes"] for r in rows] == [["plain"]]
    assert "red gate" not in render(found, recall_policy())
