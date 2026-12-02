"""Entity questions: unreadable stored lines, refusals naming what is missing, bare reasons."""

import json
from pathlib import Path
from typing import Any

import pytest
from test_entity_questions import asked as asked

from anamnema.entity_questions import EntityQuestions, ambiguity_line, check_reason
from anamnema.entity_review import entity_review
from anamnema.graph_store import MemoryDenied
from anamnema.setup_config import SetupError


@pytest.mark.parametrize(
    "raw",
    ["not json at all", json.dumps({"name": "Camaggi"}), json.dumps(["Camaggi"]), json.dumps(7)],
)
def test_a_stored_ambiguity_that_cannot_be_read_is_shown_as_it_is(raw: str) -> None:
    assert ambiguity_line(raw) == (raw, raw)


def test_a_stored_ambiguity_reads_as_name_and_candidates() -> None:
    raw = json.dumps({"name": "Camaggi", "candidates": ["Andrea", "Sara"]})
    assert ambiguity_line(raw) == ("Camaggi", "Camaggi -> Andrea | Sara")


@pytest.mark.parametrize("reason", [None, "", "  \n "])
def test_a_hand_decision_without_a_reason_is_refused(reason: str | None) -> None:
    with pytest.raises(SetupError, match="only with --reason"):
        check_reason(reason)


def test_a_reason_is_kept_without_its_padding() -> None:
    assert check_reason("  the source says so \n") == "the source says so"


def test_a_refusal_on_a_note_that_does_not_exist_says_so(asked: Any) -> None:
    owner, graph, _links, _cards = asked
    questions = EntityQuestions(graph)
    with pytest.raises(MemoryDenied, match="no note with the id 'note-x'"):
        questions.refuse(owner, "note-x", "Andrea", "no such note")


def test_settling_onto_a_dropped_entity_says_what_state_it_is_in(asked: Any) -> None:
    owner, graph, _links, cards = asked
    cards.decide(owner, "Andrea", "drop", "retired")
    questions = EntityQuestions(graph)
    with pytest.raises(MemoryDenied, match="the entity 'Andrea' is dropped"):
        questions.settle(owner, "note-one", "Camaggi", "Andrea", "the source says")
    assert EntityQuestions(graph).open_ambiguities(owner, "note-one") == [
        "Camaggi -> Andrea | Sara"
    ]


def test_nothing_to_ask_means_no_pointer_and_no_page(tmp_path: Path) -> None:
    def nothing() -> dict[str, list[dict[str, Any]]]:
        return {"ambiguous": [], "unconfirmed": [], "moves": []}

    assert entity_review(nothing, "aura", tmp_path) is None
    assert list(tmp_path.iterdir()) == []
