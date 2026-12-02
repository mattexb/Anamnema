"""Entity questions: listed, settled, a wrong link refused for good, brought at the turn end.

KinTools port, alignment feature 6a (2026-11-28), on actual Neo4j.
"""

import io
import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from test_entity_link_graph import TEXT, _link, _links
from test_graph import note

from anamnema import recall_hook, turn_review
from anamnema.card_graph import CardGraph
from anamnema.card_operations import EntityRequest, entity_operation
from anamnema.card_policy import card_policy
from anamnema.entity_link_graph import EntityLinkGraph
from anamnema.entity_link_policy import entity_link_policy
from anamnema.entity_link_writer import EntityAmbiguity, EntityProposal
from anamnema.entity_questions import EntityQuestions
from anamnema.entity_review import entity_review
from anamnema.graph_store import MemoryDenied
from anamnema.hook_session import SessionState, save_session, state_path
from anamnema.recall_hook import RecallDeployment

CAMAGGI = EntityAmbiguity(name="Camaggi", candidates=("Andrea", "Sara"))


@pytest.fixture
def asked(graph: Any) -> tuple[str, Any, EntityLinkGraph, CardGraph]:
    owner = "questions-" + uuid.uuid4().hex
    graph.put(owner, (note(owner, kind="fact"),))
    cards = CardGraph(graph, card_policy())
    cards.create(owner, "Andrea", "person", "fixture person")
    cards.create(owner, "Sara", "person", "fixture person")
    links = EntityLinkGraph(graph, entity_link_policy())
    links.propose(owner, (EntityProposal(name="Office NAS", type="machine"),))
    links.write(owner, (_link(entities=(), ambiguous=(CAMAGGI,)),), "fixture-model")
    return owner, graph, links, cards


def test_the_open_questions_are_listed(asked: Any) -> None:
    owner, graph, _links_graph, _cards = asked
    found = EntityQuestions(graph).questions(owner, 20)
    assert found["ambiguous"] == [
        {"note": "note-one", "text": TEXT, "ambiguous": ["Camaggi -> Andrea | Sara"]}
    ]
    assert found["unconfirmed"] == [{"name": "Office NAS", "type": "machine", "notes": 0}]
    assert found["moves"] == []


def test_settling_links_the_entity_meant_and_closes_the_question(asked: Any) -> None:
    owner, graph, links, cards = asked
    questions = EntityQuestions(graph)
    with pytest.raises(MemoryDenied, match="no open ambiguity for the name 'Andrea'"):
        questions.settle(owner, "note-one", "Andrea", "Andrea", "wrong name")
    with pytest.raises(MemoryDenied, match="no note with the id 'note-x'"):
        questions.settle(owner, "note-x", "Camaggi", "Andrea", "no such note")
    with pytest.raises(MemoryDenied, match="no entity named exactly 'Nobody'"):
        questions.settle(owner, "note-one", "Camaggi", "Nobody", "no such entity")
    request = EntityRequest(
        operation="settle", name="Sara", note="note-one", spoken="Camaggi", reason="source"
    )
    assert entity_operation(cards, owner, request)["settled"] is True
    assert questions.open_ambiguities(owner, "note-one") == []
    assert _links(graph, owner) == [{"name": "Sara", "settled": True}]
    links.write(owner, (_link(entities=("Andrea",)),), "fixture-model")
    assert [r["name"] for r in _links(graph, owner)] == ["Andrea", "Sara"]


def test_a_refused_link_never_comes_back_until_it_is_set_by_hand(asked: Any) -> None:
    owner, graph, links, cards = asked
    links.write(owner, (_link(entities=("Andrea",)),), "fixture-model")
    assert _links(graph, owner) == [{"name": "Andrea", "settled": False}]
    request = EntityRequest(operation="unlink", name="Andrea", note="note-one", reason="not him")
    assert entity_operation(cards, owner, request)["unlinked"] is True
    links.write(owner, (_link(entities=("Andrea",)),), "fixture-model")
    assert _links(graph, owner) == []
    questions = EntityQuestions(graph)
    with pytest.raises(MemoryDenied, match="no entity named exactly 'Nobody'"):
        questions.refuse(owner, "note-one", "Nobody", "x")
    cards.link(owner, "Andrea", "note-one", "it is him after all")
    links.write(owner, (_link(entities=("Andrea",)),), "fixture-model")
    assert _links(graph, owner) == [{"name": "Andrea", "settled": True}]


def test_the_review_comes_once_per_new_set_of_questions(asked: Any, tmp_path: Path) -> None:
    owner, graph, _links_graph, _cards = asked
    questions = EntityQuestions(graph)

    def read() -> dict[str, list[dict[str, Any]]]:
        return questions.questions(owner, 20)

    first = entity_review(read, owner, tmp_path)
    assert first is not None
    assert "1 ambiguous name(s) and 1 proposed entities wait" in first
    page = (tmp_path / f"{owner}.entity-questions.md").read_text(encoding="utf-8")
    assert "- note note-one: Camaggi -> Andrea | Sara" in page
    assert "Office NAS (machine)" in page
    assert entity_review(read, owner, tmp_path) is None

    def broken() -> dict[str, list[dict[str, Any]]]:
        raise RuntimeError("store down")

    assert entity_review(broken, owner, tmp_path / "other") is None


def test_a_review_stop_brings_the_entity_questions(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr(recall_hook, "_bearer", lambda _d, _s: "fixture-bearer")
    questions = {
        "ambiguous": [{"note": "n1", "text": "Camaggi called", "ambiguous": ["Camaggi -> A | B"]}],
        "unconfirmed": [],
        "moves": [],
    }

    def ask(url: str, body: dict[str, Any], _token: str, _policy: Any) -> dict[str, Any]:
        if url.endswith("/v1/entities/questions"):
            return questions
        if url.endswith("/v1/concepts"):
            return {"concepts": []}
        return {"notes": [], "absent": list(body.get("notes") or [])}

    deployment = RecallDeployment(
        instance="aura", cwd=tmp_path, config=tmp_path / "setup.json", state_dir=tmp_path / "s"
    )
    path = state_path(tmp_path / "s", "s1")
    assert path is not None
    save_session(path, SessionState())
    policy = turn_review.turn_review_policy().model_copy(update={"review_every_turns": 1})
    stop = io.StringIO(json.dumps({"session_id": "s1", "cwd": str(tmp_path)}))
    out = turn_review.run_review(stop, deployment, None, policy, ask)
    assert out["decision"] == "block"
    assert "1 ambiguous name(s)" in out["reason"]


def test_a_settle_lifts_a_refusal_with_its_reason(asked: Any) -> None:
    """No reason is left for a refusal that is gone."""
    owner, graph, _links_graph, cards = asked
    questions = EntityQuestions(graph)
    questions.refuse(owner, "note-one", "Sara", "not her")
    questions.settle(owner, "note-one", "Camaggi", "Sara", "the source says Sara")
    rows = graph.read(
        f"MATCH (n:{graph.settings.note_label} {{note_id:'note-one', instance:$owner}}) "
        "RETURN n.entity_refused AS refused, n.entity_refused_why AS why",
        owner=owner,
    )
    assert rows == [{"refused": [], "why": []}]
    del cards
