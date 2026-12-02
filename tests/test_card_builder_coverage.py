"""A dropped entity is not rebuilt when a correction replays."""

from test_card_workflow import card_answer, linked_card, rewrite
from test_memory_workflow import memory_workflow as memory_workflow

__all__ = ["linked_card", "memory_workflow"]


def test_a_dropped_entity_is_skipped_by_the_refresh_after_a_correction(linked_card):
    instance, original, engine, _, root, model = linked_card
    card_answer(model, "Retention is fourteen days.")
    assert engine.check(instance, rewrite(original, root))["applied"]
    engine.card_graph.decide(instance, "example", "drop", "Retired fixture project")
    calls = len(model.calls)
    refreshed = engine.cards.refresh_for_check(instance, "card-correction")
    assert refreshed == [{"entity": "example", "status": "success", "skipped": "dropped"}]
    assert len(model.calls) == calls
