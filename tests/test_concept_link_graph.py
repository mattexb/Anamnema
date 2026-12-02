"""The notes' concept links in an isolated store (the source project graph_lessons linker port)."""

import argparse
import json
import uuid
from typing import Any

import pytest
from test_graph import note
from test_memory_workflow import _cli_options
from test_memory_workflow import memory_workflow as memory_workflow

from anamnema.archive_models import digest
from anamnema.cli import main
from anamnema.concept_link_graph import ConceptLinkGraph
from anamnema.concept_linker import Links
from anamnema.concept_store import ConceptStore
from anamnema.concepts import MEMORY_ORIGIN, UNCONFIRMED, Concept
from anamnema.fit_cli import run_fit
from anamnema.graph_store import query

KINDS = ("rule", "failure")


@pytest.fixture
def owner(graph: Any) -> str:
    name = "links-" + uuid.uuid4().hex
    graph.put(
        name,
        (
            note(name, "rule-one", kind="rule", text="Run the gate before done."),
            note(name, "fail-one", kind="failure", text="A commit went out red."),
            note(name, "fact-one", kind="fact", text="The office is upstairs."),
        ),
    )
    return name


def _links(states: list[tuple[str, str]], bindings: dict[str, list[str]]) -> Links:
    rows = [{"note": n, "state": s, "reason": s} for n, s in states]
    return Links(bindings, rows, model="fixture-model")


TEXTS = {"rule-one": "Run the gate before done.", "fail-one": "A commit went out red."}


def _edges(graph: Any, owner: str, identity: str) -> list[dict[str, Any]]:
    s = graph.settings
    return graph.read(
        f"MATCH (n:{s.note_label} {{instance:$instance, note_id:$note}})"
        f"-[r:APPLIES_WHEN]->(c:{s.concept_label}) "
        "RETURN c.name AS name, r.origin AS origin, r.fit AS fit ORDER BY name",
        instance=owner,
        note=identity,
    )


def test_owed_notes_are_the_unjudged_the_failed_and_the_judged_under_another_version(
    graph: Any, owner: str
) -> None:
    links = ConceptLinkGraph(graph)
    assert [n["id"] for n in links.pending(owner, KINDS, "v1", 10)] == ["fail-one", "rule-one"]
    judged = _links(
        [("rule-one", "linked"), ("fail-one", "failed")], {"rule-one": ["code-quality-gate"]}
    )
    assert links.write(owner, judged, TEXTS, "v1") == 2
    assert [n["id"] for n in links.pending(owner, KINDS, "v1", 10)] == ["fail-one"]
    assert [n["id"] for n in links.pending(owner, KINDS, "v2", 10)] == ["rule-one", "fail-one"]
    assert links.pending(owner, KINDS, "v1", 10, ["rule-one"]) == []
    assert _edges(graph, owner, "rule-one") == [
        {"name": "code-quality-gate", "origin": "model", "fit": None}
    ]
    assert links.counts(owner, KINDS) == {
        "fact": {"not_linkable": 1},
        "failure": {"failed": 1},
        "rule": {"linked": 1},
    }


def test_a_new_judgement_replaces_model_links_but_keeps_an_incorrect_verdict(
    graph: Any, owner: str
) -> None:
    links = ConceptLinkGraph(graph)
    first = _links([("rule-one", "linked")], {"rule-one": ["code-quality-gate", "write-code"]})
    links.write(owner, first, TEXTS, "v1")
    s = graph.settings
    graph.write(
        lambda tx: query(
            tx,
            f"MATCH (n:{s.note_label} {{instance:$i, note_id:'rule-one'}})"
            f"-[r:APPLIES_WHEN]->(:{s.concept_label} {{name:'write-code'}}) SET r.fit='incorrect'",
            i=owner,
        )
    )
    again = _links([("rule-one", "linked")], {"rule-one": ["commit-changes"]})
    links.write(owner, again, TEXTS, "v2")
    assert _edges(graph, owner, "rule-one") == [
        {"name": "commit-changes", "origin": "model", "fit": None},
        {"name": "write-code", "origin": "model", "fit": "incorrect"},
    ]
    left_out = _links([("rule-one", "failed")], {})
    links.write(owner, left_out, TEXTS, "v3")
    assert len(_edges(graph, owner, "rule-one")) == 2  # a left-out note keeps its links


def test_a_note_rewritten_meanwhile_is_not_written(graph: Any, owner: str) -> None:
    links = ConceptLinkGraph(graph)
    stale = {"rule-one": "An older wording."}
    judged = _links([("rule-one", "linked")], {"rule-one": ["x"]})
    assert links.write(owner, judged, stale, "v1") == 0


def test_a_proposed_concept_comes_to_the_lessons_holding_its_linked_notes(
    graph: Any, owner: str
) -> None:
    links = ConceptLinkGraph(graph)
    links.write(owner, _links([("fail-one", "linked")], {"fail-one": ["red-commit"]}), TEXTS, "v1")
    s = graph.settings
    graph.write(
        lambda tx: query(
            tx,
            f"MATCH (n:{s.note_label} {{instance:$i, note_id:'fail-one'}}) "
            f"CREATE (l:{s.lesson_label} {{id:$key, instance:$i, lesson_id:'l1', concepts:[],"
            " revision:0, valid:true}) CREATE (n)-[:EPISODE_OF]->(l)",
            i=owner,
            key=digest([owner, "l1"]),
        )
    )
    assert links.bind_lessons(owner, "red-commit", ["fail-one"]) == 1
    rows = graph.read(
        f"MATCH (l:{s.lesson_label} {{instance:$i}})-[r:APPLIES_WHEN]->(c:{s.concept_label}) "
        "RETURN l.concepts AS concepts, r.origin AS origin, c.name AS name",
        i=owner,
    )
    assert rows == [{"concepts": ["red-commit"], "origin": "proposal", "name": "red-commit"}]
    assert links.bind_lessons(owner, "red-commit", ["rule-one"]) == 0


def _proposed(graph: Any, owner: str, name: str) -> ConceptStore:
    store = ConceptStore(graph)
    concept = Concept(
        id=name,
        definition="Rotating a log by hand.",
        aliases=("logrotate",),
        status=UNCONFIRMED,
        origin=MEMORY_ORIGIN,
    )
    store.write_proposed(owner, concept, ({"tool": "Bash"}, {"tool": "Bash"}), "fixture", "m")
    return store


def test_a_merge_moves_the_note_links_and_a_drop_takes_them_off(graph: Any, owner: str) -> None:
    """the source project review_concept: a merged concept's note links move to the target, keeping their
    origin and where they came from; a dropped one's leave, and the note says why."""
    links = ConceptLinkGraph(graph)
    store = _proposed(graph, owner, "log-rotation")
    _proposed(graph, owner, "log-trim")
    both = {"rule-one": ["log-rotation"], "fail-one": ["log-trim"]}
    links.write(owner, _links([("rule-one", "linked"), ("fail-one", "linked")], both), TEXTS, "v1")
    known = {"log-rotation", "log-trim", "write-code"}
    store.review(owner, "log-rotation", "merge", {"into": "write-code"}, "same work", known)
    moved = graph.read(
        f"MATCH (n:{graph.settings.note_label} {{instance:$i, note_id:'rule-one'}})"
        f"-[r:APPLIES_WHEN]->(c:{graph.settings.concept_label}) "
        "RETURN c.name AS name, r.origin AS origin, r.moved_from AS moved",
        i=owner,
    )
    assert moved == [{"name": "write-code", "origin": "model", "moved": "log-rotation"}]
    store.review(owner, "log-trim", "drop", {}, "not an activity", known)
    assert _edges(graph, owner, "fail-one") == []
    state = graph.read(
        f"MATCH (n:{graph.settings.note_label} {{instance:$i, note_id:'fail-one'}}) "
        "RETURN n.link_state AS state, n.link_reason AS reason",
        i=owner,
    )
    assert state == [{"state": "no_fit", "reason": "its proposed concept was dropped"}]
    assert [n["id"] for n in store.notes(owner, "write-code")] == ["rule-one"]


def test_one_note_link_to_a_concept_is_judged_incorrect_and_restored(
    graph: Any, owner: str
) -> None:
    links = ConceptLinkGraph(graph)
    links.write(owner, _links([("rule-one", "linked")], {"rule-one": ["write-code"]}), TEXTS, "v1")
    args = argparse.Namespace(
        instance=owner,
        note="rule-one",
        subject="concept:write-code",
        reason="the note is about gates, not writing code",
        check_id="fit-1",
        by=None,
        restore=False,
    )
    assert run_fit(args, graph)["judged"] == 1
    assert _edges(graph, owner, "rule-one")[0]["fit"] == "incorrect"
    args.restore, args.check_id = True, "fit-2"
    run_fit(args, graph)
    assert _edges(graph, owner, "rule-one")[0]["fit"] == "restored"


def test_link_concepts_runs_through_the_command_line(
    memory_workflow: Any, tmp_path: Any, capsys: Any
) -> None:
    """``link-concepts --status`` counts through main; judging without a model is refused."""
    instance, _original, engine, server, _, _, _, archive = memory_workflow
    options = _cli_options(instance, engine, server, archive, tmp_path)
    assert main(["link-concepts", "--status", *options]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["vocabulary"]
    assert isinstance(status["counts"], dict)
    assert main(["link-concepts", "--pending", *options]) == 2
    assert "--model-file" in capsys.readouterr().err
