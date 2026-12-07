"""Growth store: refusals on absent entities, a demoted line and a repeated telling."""

import uuid

import pytest
from test_graph import note

from anamnema.archive_models import digest
from anamnema.card_graph import CardGraph
from anamnema.card_growth_store import GrowthStore
from anamnema.card_policy import card_policy
from anamnema.graph_store import MemoryConflict, MemoryDenied


@pytest.fixture
def owner():
    return "growth-coverage-" + uuid.uuid4().hex


def line(rank, text, note_id="note-one", **more):
    return {
        "rank": rank,
        "text": text,
        "note": note_id,
        "front": True,
        "score": 0.5,
        **more,
    }


def test_aliases_of_an_entity_that_does_not_exist_are_refused(graph, owner):
    growthstore = GrowthStore(graph)
    with pytest.raises(MemoryDenied, match="no live entity named exactly 'Nobody'"):
        growthstore.set_aliases(owner, "Nobody", ["Nob"], [])


def test_renaming_an_entity_that_does_not_exist_is_refused(graph, owner):
    growth_store = GrowthStore(graph)
    with pytest.raises(MemoryDenied, match="no live entity named exactly 'Nobody'"):
        growth_store.rename(owner, "Nobody", "Somebody")


def test_renaming_onto_an_existing_entity_is_refused(graph, owner):
    cards = CardGraph(graph, card_policy())
    cards.create(owner, "Office Host", "machine", "fixture machine")
    cards.create(owner, "Lab Host", "machine", "fixture machine")
    growth_store = GrowthStore(graph)
    with pytest.raises(MemoryConflict, match="exists already"):
        growth_store.rename(owner, "Office Host", "Lab Host")


def test_a_line_cannot_be_added_to_an_entity_that_does_not_exist(graph, owner):
    growth_store = GrowthStore(graph)
    new_line = line(0, "A line.")
    with pytest.raises(MemoryDenied, match="no live entity named exactly 'Nobody'"):
        growth_store.insert_line(owner, "Nobody", new_line, keep_current=False)


def test_a_new_line_can_send_the_weakest_front_line_to_the_facts(graph, owner):
    cards = CardGraph(graph, card_policy())
    cards.create(owner, "Office Host", "machine", "fixture machine")
    growth = GrowthStore(graph)
    growth.insert_line(owner, "Office Host", line(0, "It runs Debian 12."), keep_current=False)
    weakest = growth.lines(owner, "Office Host")[0]["id"]
    assert weakest == digest([CardGraph.key(owner, "Office Host"), "grown", "note-one"])
    growth.insert_line(
        owner,
        "Office Host",
        line(0, "It runs Debian 13.", "note-two", demote=weakest),
        keep_current=True,
    )
    found = {row["text"]: row for row in growth.lines(owner, "Office Host")}
    assert found["It runs Debian 13."]["page"] == 1
    assert found["It runs Debian 12."]["page"] == 2
    assert found["It runs Debian 12."]["rank"] == 1
    assert growth.current(owner, "Office Host")


def test_a_repeat_under_a_note_that_is_absent_is_refused(graph, owner):
    graph.put(owner, (note(owner, "again"),))
    growth_store = GrowthStore(graph)
    with pytest.raises(MemoryDenied, match="absent, inactive or wrong-open"):
        growth_store.add_repeat(owner, "again", "never-stored", "fixture-model")


def test_the_same_telling_is_counted_once(graph, owner):
    graph.put(owner, (note(owner, "root"), note(owner, "again", text="Retention is 14 days.")))
    growth = GrowthStore(graph)
    assert growth.add_repeat(owner, "again", "root", "fixture-model") is True
    assert growth.add_repeat(owner, "again", "root", "fixture-model") is False


def test_a_spoken_name_that_is_another_cards_name_is_not_added(graph, owner):
    # a family card had gathered tool names as nicknames.
    cards = CardGraph(graph, card_policy())
    cards.create(owner, "Office Host", "machine", "fixture machine")
    cards.create(owner, "Lab Host", "machine", "fixture machine")
    GrowthStore(graph).set_aliases(owner, "Lab Host", ["office host", "the lab box"], [])
    assert cards.entity(owner, "Lab Host")["aliases"] == ["the lab box"]
