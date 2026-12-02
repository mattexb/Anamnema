"""Card graph refusals: bad input, dropped or missing entities, bounds and unsupported lines."""

from typing import Any

import pytest
from test_card_graph import cards as cards
from test_card_graph import lines
from test_card_moves import ready
from test_graph import check, note

from anamnema.card_graph import CardGraph
from anamnema.card_moves import CardMoves
from anamnema.card_policy import card_policy
from anamnema.graph_corrections import correct
from anamnema.graph_store import GraphStore, MemoryDenied
from anamnema.memory_models import MemoryInputError, Outcome
from anamnema.setup_config import SetupError


def narrow(graph: CardGraph) -> CardGraph:
    store = GraphStore(graph.store.driver, graph.store.settings.model_copy(update={"max_items": 1}))
    return CardGraph(store, card_policy())


def test_an_entity_needs_a_kind_a_name_and_a_reason(cards: Any) -> None:
    owner, graph = cards
    with pytest.raises(MemoryInputError, match="entity type is missing"):
        graph.create(owner, "other", "  ", "A reason")
    for name, reason in (("", "A reason"), ("other", " ")):
        with pytest.raises(MemoryInputError, match="bounded instance, name and reason"):
            graph.create(owner, name, "project", reason)


def test_deciding_on_an_entity_that_does_not_exist_is_denied(cards: Any) -> None:
    owner, graph = cards
    with pytest.raises(MemoryDenied, match="needs an existing owned entity"):
        graph.decide(owner, "absent", "drop", "Never existed")


def test_a_pin_must_be_an_actual_boolean(cards: Any) -> None:
    owner, graph = cards
    not_a_boolean: Any = "yes"
    with pytest.raises(SetupError, match="pin must be a JSON boolean"):
        graph.link(owner, "example", "note-one", "A reason", pinned=not_a_boolean)


def test_a_dropped_entity_has_no_inputs_and_no_commit(cards: Any) -> None:
    owner, graph = cards
    revision = graph.entity(owner, "example")["revision"]
    graph.decide(owner, "example", "drop", "Retired project")
    with pytest.raises(MemoryDenied, match="has no current card; use undrop"):
        graph.inputs(owner, "example")
    late_lines = lines()
    with pytest.raises(MemoryDenied, match="needs a live owned entity"):
        graph.commit(owner, "example", revision, late_lines, "late")
    absent_lines = lines()
    with pytest.raises(MemoryDenied, match="needs a live owned entity"):
        graph.commit(owner, "absent", revision, absent_lines, "late")


def test_more_linked_notes_than_the_graph_bound_are_refused(graph: Any, cards: Any) -> None:
    owner, full = cards
    graph.put(owner, (note(owner, "note-two"),))
    full.link(owner, "example", "note-two", "A second source")
    narrow_graph = narrow(full)
    with pytest.raises(SetupError, match="card source count exceeds configured graph limit"):
        narrow_graph.inputs(owner, "example")


def test_more_moves_than_the_graph_bound_are_refused(cards: Any) -> None:
    owner, full = cards
    target = ready(owner, full)
    moves = CardMoves(full)
    moves.move(owner, "example", target[:16], "Keep this visible", True)
    shown = full.card(owner, "example")["statements"]
    other = next(item["id"] for item in shown if item["id"] != target)
    moves.move(owner, "example", other[:16], "Back to the facts", False)
    narrow_graph = narrow(full)
    with pytest.raises(SetupError, match="card move history exceeds configured graph limit"):
        narrow_graph.moves(owner, "example")


def test_a_card_with_more_lines_than_its_policy_is_refused(cards: Any) -> None:
    owner, graph = cards
    revision = graph.entity(owner, "example")["revision"]
    limit = graph.policy.statements * graph.policy.factor("example")
    too_many = [{**lines()[0], "text": f"Fact {i}"} for i in range(limit + 1)]
    with pytest.raises(SetupError, match="statement count exceeds policy"):
        graph.commit(owner, "example", revision, too_many, "fixture")


def test_a_line_without_support_is_denied(cards: Any) -> None:
    owner, graph = cards
    revision = graph.entity(owner, "example")["revision"]
    unsupported_lines = lines()
    with pytest.raises(MemoryDenied, match="requires known supporting notes"):
        graph.commit(owner, "example", revision, [{**unsupported_lines[0], "notes": []}], "fixture")


def test_a_note_marked_wrong_cannot_support_a_current_card(cards: Any) -> None:
    owner, graph = cards
    assert correct(graph.store, owner, check("wrong-one", outcome=Outcome.WRONG))
    revision = graph.entity(owner, "example")["revision"]
    wrong_note_lines = lines()
    with pytest.raises(MemoryDenied, match="wrong-open notes cannot support"):
        graph.commit(owner, "example", revision, wrong_note_lines, "fixture")


def test_a_card_page_must_be_positive(cards: Any) -> None:
    owner, graph = cards
    revision = graph.entity(owner, "example")["revision"]
    graph.commit(owner, "example", revision, lines(), "fixture")
    with pytest.raises(MemoryInputError, match="page must be positive"):
        graph.card(owner, "example", 0)
