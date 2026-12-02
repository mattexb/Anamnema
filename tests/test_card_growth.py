"""A card grows in the dialogue (KinTools entity_growth port, alignment feature 6b), on Neo4j."""

import uuid
from dataclasses import dataclass
from typing import Any

import pytest
from test_graph import note

from anamnema.card_graph import CardGraph
from anamnema.card_growth import (
    JOINED,
    NO_CARD,
    NOT_SAID,
    REPEATED,
    UNKNOWN_NAME,
    CardGrowth,
    GrowthMark,
    Turn,
    grow,
    growth_policy,
    holders,
    place,
    short_card,
)
from anamnema.card_growth_store import GrowthStore
from anamnema.card_policy import card_policy
from anamnema.marked_capture import CaptureMark
from anamnema.native_judge import Judgement, NativeJudge
from anamnema.nightly import due_entities
from anamnema.setup_config import SetupError, StrictModel
from anamnema.speech_policy import speech_policy

TURN = Turn("record-owner", "The office host runs Debian 13 now.")


def _line(rank: int, score: float, front: bool = True, **more: Any) -> dict[str, Any]:
    return {
        "id": f"s{rank}",
        "rank": rank,
        "score": score,
        "page": 1 if front else 2,
        "who": False,
        "moved": False,
        **more,
    }


def test_a_new_line_takes_its_place_by_rating_and_never_moves_a_kept_line() -> None:
    lines = [
        _line(0, 0.9, who=True),
        _line(1, 0.5),
        _line(2, 0.2, moved=True),
        _line(3, 0.1, False),
    ]
    assert place(lines, 0.7, 5) == {"front": True, "rank": 1, "demote": None}
    assert place(lines, 0.7, 3) == {"front": True, "rank": 1, "demote": "s1"}
    assert place(lines, 0.3, 3) == {"front": False, "rank": 3, "demote": None}
    assert place([], 0.4, 3) == {"front": True, "rank": 0, "demote": None}


def test_names_resolve_to_one_entity_or_ask() -> None:
    roster = [
        {"name": "Andrea", "type": "person", "aliases": ["Camaggi"]},
        {"name": "Sara", "type": "person", "aliases": ["Camaggi"]},
    ]
    assert holders(roster, "andrea") == ["Andrea"]
    assert holders(roster, "Camaggi") == [
        "Andrea",
        "Sara",
    ]
    assert short_card(roster, "Andrea Camaggi") == "Andrea"
    assert short_card(roster, "Andrea") == ""


@dataclass
class FakeJudge(NativeJudge):
    marks: list[GrowthMark]
    prompts: list[str]

    def judge[Answer: StrictModel](self, prompt: str, schema: type[Answer]) -> Judgement[Answer]:
        self.prompts.append(prompt)
        answer = schema.model_validate({"marks": tuple(self.marks)})
        return Judgement(answer, ("fixture-judge",), "fixture")


def _mark(owner: str, entity: str, text: str, index: int = 0) -> CaptureMark:
    return CaptureMark(
        owner,
        "session-one",
        "claude",
        "record-agent",
        "2026-11-28T10:00:00+00:00",
        index,
        "fact",
        text,
        entity,
    )


@pytest.fixture
def card(graph: Any) -> tuple[str, Any, CardGraph]:
    owner = "growth-" + uuid.uuid4().hex
    cards = CardGraph(graph, card_policy())
    cards.create(owner, "Office Host", "machine", "fixture machine")
    graph.put(owner, (note(owner, said_at="2026-11-01T09:00:00Z"),))
    cards.link(owner, "Office Host", "note-one", "fixture link")
    revision = cards.inputs(owner, "Office Host").entity["revision"]
    line = {
        "text": "Retention is fourteen days.",
        "notes": ["note-one"],
        "front": True,
        "score": 0.5,
        "who": False,
        "moved": False,
    }
    cards.commit(owner, "Office Host", revision, [line], "fixture-writer")
    return owner, graph, cards


def _growth(graph: Any, owner: str, *marks: GrowthMark) -> tuple[CardGrowth, FakeJudge]:
    judge = FakeJudge(list(marks), [])
    policies = (card_policy(), growth_policy(), speech_policy())
    return CardGrowth(graph, judge, policies, owner), judge


def _store_mark(graph: Any, owner: str, mark: CaptureMark) -> None:
    graph.put(owner, (note(owner, identity=mark.id, text=mark.text, kind="fact"),))


def test_a_fact_the_owner_said_joins_the_card_which_stays_current(card: Any) -> None:
    owner, graph, cards = card
    mark = _mark(owner, "Office Host", "The office host runs Debian 13.")
    _store_mark(graph, owner, mark)
    growth, judge = _growth(graph, owner, GrowthMark(mark="m1", said=True))
    out = grow(growth, TURN, [mark], [mark.id], {"fact": "fact"})
    assert out == [
        {
            "note": mark.id,
            "entity": "Office Host",
            "outcome": JOINED,
            "front": True,
            "clash": None,
            "new_card": False,
        }
    ]
    assert "l1 Retention is fourteen days." in judge.prompts[0]
    assert TURN.words in judge.prompts[0]
    shown = cards.mention_card(owner, "Office Host")
    assert (
        shown is not None
        and [s["text"] for s in shown][-1] == mark.text
        or mark.text in [s["text"] for s in shown]
    )
    assert "Office Host" in due_entities(graph, owner, 10)


def test_a_fact_not_said_stays_a_plain_note(card: Any) -> None:
    owner, graph, cards = card
    mark = _mark(owner, "Office Host", "The office host is probably old.")
    _store_mark(graph, owner, mark)
    growth, _ = _growth(graph, owner, GrowthMark(mark="m1", said=False))
    assert grow(growth, TURN, [mark], [mark.id], {"fact": "fact"})[0]["outcome"] == NOT_SAID
    assert len(GrowthStore(graph).lines(owner, "Office Host")) == 1


def test_a_fact_the_card_holds_is_a_repeat_under_its_note(card: Any) -> None:
    owner, graph, _cards = card
    mark = _mark(owner, "Office Host", "Retention stays at fourteen days.")
    _store_mark(graph, owner, mark)
    growth, _ = _growth(graph, owner, GrowthMark(mark="m1", said=True, same="l1"))
    assert grow(growth, TURN, [mark], [mark.id], {"fact": "fact"})[0]["outcome"] == REPEATED
    rows = graph.read(
        f"MATCH (o:{graph.settings.occurrence_label} {{instance:$owner}}) RETURN o.under AS under",
        owner=owner,
    )
    assert rows == [{"under": "note-one"}]
    assert graph.note(owner, "note-one")["said_again"] == 1
    from anamnema.merge_graph import MergeGraph

    undone = MergeGraph(graph).unmerge(owner, mark.id, "not the same claim after all")
    assert undone["undone"] is True
    assert graph.note(owner, "note-one")["said_again"] == 0
    assert graph.note(owner, mark.id)["text"] == mark.text  # the captured note stays


def test_a_new_name_gets_a_card_unless_it_is_one_word_for_a_person(card: Any) -> None:
    owner, graph, cards = card
    printer = _mark(owner, "Office Printer", "The office printer is on the second floor.", 0)
    andrea = _mark(owner, "Andrea", "Andrea works on Mondays.", 1)
    for mark in (printer, andrea):
        _store_mark(graph, owner, mark)
    growth, _ = _growth(
        graph,
        owner,
        GrowthMark(mark="m1", said=True, kind="machine"),
        GrowthMark(mark="m2", said=True, kind="person"),
    )
    out = grow(growth, TURN, [printer, andrea], [printer.id, andrea.id], {"fact": "fact"})
    assert [o["outcome"] for o in out] == [JOINED, NO_CARD]
    assert cards.entity(owner, "Office Printer")["status"] == "confirmed"
    shown = cards.mention_card(owner, "Office Printer")
    assert shown is not None
    assert shown[0]["text"] == printer.text


def test_a_first_name_card_takes_the_surname_and_keeps_the_old_name(card: Any) -> None:
    owner, graph, cards = card
    cards.create(owner, "Andrea", "person", "fixture person")
    mark = _mark(owner, "Andrea Camaggi", "Andrea Camaggi runs the studio.")
    _store_mark(graph, owner, mark)
    growth, judge = _growth(graph, owner, GrowthMark(mark="m1", said=True, kind="same"))
    assert grow(growth, TURN, [mark], [mark.id], {"fact": "fact"})[0]["outcome"] == JOINED
    assert "it may be the card Andrea below" in judge.prompts[0]
    renamed = cards.entity(owner, "Andrea Camaggi")
    assert renamed["status"] == "confirmed"
    assert {"Andrea", "Camaggi"} <= set(renamed["aliases"])


def test_a_shared_name_reaches_no_card_and_a_failure_defers(card: Any) -> None:
    owner, graph, _cards = card
    GrowthStore(graph).set_aliases(owner, "Office Host", ["Host"], [])
    cards = CardGraph(graph, card_policy())
    cards.create(owner, "Lab Host", "machine", "fixture machine")
    GrowthStore(graph).set_aliases(owner, "Lab Host", ["Host"], [])
    mark = _mark(owner, "Host", "The host reboots at night.")
    _store_mark(graph, owner, mark)
    growth, _ = _growth(graph, owner)
    assert grow(growth, TURN, [mark], [mark.id], {"fact": "fact"})[0]["outcome"] == UNKNOWN_NAME

    class Broken(NativeJudge):
        def __init__(self) -> None:
            pass

        def judge[Answer: StrictModel](
            self, prompt: str, schema: type[Answer]
        ) -> Judgement[Answer]:
            raise SetupError("judge unavailable")

    other = _mark(owner, "Office Host", "The office host has two disks.", 1)
    _store_mark(graph, owner, other)
    broken = CardGrowth(graph, Broken(), (card_policy(), growth_policy(), speech_policy()), owner)
    assert grow(broken, TURN, [other], [other.id], {"fact": "fact"}) == [
        {"deferred": "judge unavailable"}
    ]
    assert grow(broken, None, [other], [other.id], {"fact": "fact"}) == []


def test_a_name_that_cannot_get_a_card_leaves_the_rest_of_the_turn(card: Any) -> None:
    """A dropped name gives no_card and the good line still joins."""
    owner, graph, cards = card
    cards.create(owner, "Old Printer", "machine", "fixture machine")
    cards.decide(owner, "Old Printer", "drop", "retired")
    old = _mark(owner, "Old Printer", "The old printer jams.", 0)
    good = _mark(owner, "Office Host", "The office host has two disks.", 1)
    for mark in (old, good):
        _store_mark(graph, owner, mark)
    growth, _ = _growth(
        graph,
        owner,
        GrowthMark(mark="m1", said=True, kind="machine"),
        GrowthMark(mark="m2", said=True),
    )
    out = grow(growth, TURN, [old, good], [old.id, good.id], {"fact": "fact"})
    assert [o["outcome"] for o in out] == [NO_CARD, JOINED]


def test_a_surname_taken_by_a_dropped_card_leaves_the_rest_of_the_turn(card: Any) -> None:
    """The rename is refused, that claim makes no card, the turn goes on."""
    owner, graph, cards = card
    cards.create(owner, "Andrea", "person", "fixture person")
    cards.create(owner, "Andrea Camaggi", "person", "fixture person")
    cards.decide(owner, "Andrea Camaggi", "drop", "duplicate")
    full = _mark(owner, "Andrea Camaggi", "Andrea Camaggi runs the studio.", 0)
    good = _mark(owner, "Office Host", "The office host has two disks.", 1)
    for mark in (full, good):
        _store_mark(graph, owner, mark)
    growth, _ = _growth(
        graph,
        owner,
        GrowthMark(mark="m1", said=True, kind="same"),
        GrowthMark(mark="m2", said=True),
    )
    out = grow(growth, TURN, [full, good], [full.id, good.id], {"fact": "fact"})
    assert [o["outcome"] for o in out] == [NO_CARD, JOINED]
    assert cards.entity(owner, "Andrea")["status"] == "confirmed"
