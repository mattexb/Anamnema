"""Concept links: the notes judged to fit nothing, a named set of notes, and empty writes."""

import uuid
from typing import Any

from test_concept_link_graph import KINDS, TEXTS, _links
from test_concept_link_graph import owner as owner
from test_graph import note

from anamnema.concept_link_graph import ConceptLinkGraph
from anamnema.concept_linker import NO_FIT


def test_notes_judged_to_fit_no_concept_come_back_for_another_pass(graph: Any, owner: str):
    links = ConceptLinkGraph(graph)
    assert links.no_fit(owner, KINDS, 10) == []
    assert links.write(owner, _links([("rule-one", NO_FIT)], {}), TEXTS, "v1") == 1
    assert [n["id"] for n in links.no_fit(owner, KINDS, 10)] == ["rule-one"]
    assert links.no_fit(owner, KINDS, 0) == []


def test_named_notes_come_back_in_any_state_and_only_the_linkable_kinds(graph: Any, owner: str):
    links = ConceptLinkGraph(graph)
    found = links.notes(owner, KINDS, ["rule-one", "fact-one", "absent"])
    assert [n["id"] for n in found] == ["rule-one"]
    assert found[0]["text"] == "Run the gate before done."


def test_a_judgement_of_notes_that_changed_meanwhile_writes_nothing(graph: Any, owner: str):
    links = ConceptLinkGraph(graph)
    assert links.write(owner, _links([("rule-one", "linked")], {}), {}, "v1") == 0


def test_no_notes_means_no_lessons_to_bind(graph: Any):
    name = "links-" + uuid.uuid4().hex
    graph.put(name, (note(name, "rule-one", kind="rule", text="Run the gate."),))
    assert ConceptLinkGraph(graph).bind_lessons(name, "concept", []) == 0
