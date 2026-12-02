"""Card growth: a secret never reaches a card, refused links stay plain notes, repeats in a turn."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from test_card_growth import TURN, FakeJudge, _mark, _store_mark
from test_card_growth import card as card

from anamnema.card_growth import (
    JOINED,
    KEPT_PLAIN,
    NO_CARD,
    REPEATED,
    SECRET,
    CardGrowth,
    GrowthMark,
    grow,
    growth_policy,
    sound_note,
)
from anamnema.card_growth_store import GrowthStore
from anamnema.card_policy import card_policy
from anamnema.setup_config import SetupError
from anamnema.speech_policy import speech_policy

FACT = {"fact": "fact"}
SHAPED_WORD = "Xq7#Lm2vRt9!"


def growth_with(graph: Any, owner: str, *marks: GrowthMark) -> tuple[CardGrowth, FakeJudge]:
    judge = FakeJudge(list(marks), [])
    shared: Any = judge
    return CardGrowth(
        graph, shared, (card_policy(), growth_policy(), speech_policy()), owner
    ), judge


@pytest.mark.parametrize("content", [None, b"\xff\xfe", b'{"unknown": 1}'])
def test_a_growth_policy_that_cannot_be_read_is_refused(tmp_path: Path, content) -> None:
    path = tmp_path / "growth.json"
    if content is not None:
        path.write_bytes(content)
    with pytest.raises(SetupError, match="invalid growth policy"):
        growth_policy(path)


def test_only_an_active_note_not_in_doubt_can_carry_a_repeat() -> None:
    line = {
        "notes": [
            {"id": "", "status": "active"},
            {"id": "gone", "status": "deleted"},
            {"id": "doubted", "status": "active", "wrong_open": True},
        ]
    }
    assert sound_note(line) is None
    line["notes"].append({"id": "sound", "status": "active", "wrong_open": False})
    assert sound_note(line) == "sound"


def test_without_a_growth_or_an_entity_the_turn_changes_nothing(card: Any) -> None:
    owner, graph, _ = card
    plain = _mark(owner, "", "The office host is quiet.")
    assert grow(None, TURN, [_mark(owner, "Office Host", "A fact.")], [], FACT) == []
    growth, judge = growth_with(graph, owner)
    assert grow(growth, TURN, [plain], [plain.id], FACT) == []
    assert judge.prompts == []


def test_lines_that_are_not_stored_facts_never_reach_the_judge(card: Any) -> None:
    owner, graph, _ = card
    unstored = _mark(owner, "Office Host", "The office host has a fan.", 0)
    lesson = replace(
        _mark(owner, "Office Host", "Check the fan first.", 1), marker="learned_lesson"
    )
    _store_mark(graph, owner, lesson)
    growth, judge = growth_with(graph, owner)
    kinds = {"fact": "fact", "learned_lesson": "principle"}
    assert growth.apply(TURN, [unstored, lesson], {lesson.id}, kinds) == []
    assert judge.prompts == []


def test_a_line_holding_a_secret_is_set_aside_before_the_judge(card: Any) -> None:
    owner, graph, _ = card
    secret = _mark(owner, "Office Host", f"The office host password is {SHAPED_WORD}")
    _store_mark(graph, owner, secret)
    growth, judge = growth_with(graph, owner)
    assert grow(growth, TURN, [secret], [secret.id], FACT) == [
        {"note": secret.id, "entity": "Office Host", "outcome": SECRET}
    ]
    assert judge.prompts == []


def test_two_lines_naming_the_same_new_person_share_one_card(card: Any) -> None:
    owner, graph, cards = card
    cards.create(owner, "Andrea", "person", "fixture person")
    first = _mark(owner, "Andrea Camaggi", "Andrea Camaggi runs the studio.", 0)
    second = _mark(owner, "Andrea Camaggi", "Andrea Camaggi opens at nine.", 1)
    for mark in (first, second):
        _store_mark(graph, owner, mark)
    growth, _ = growth_with(
        graph,
        owner,
        GrowthMark(mark="m1", said=True, kind="same"),
        GrowthMark(mark="m2", said=True, kind="same"),
    )
    out = grow(growth, TURN, [first, second], [first.id, second.id], FACT)
    assert [o["outcome"] for o in out] == [JOINED, JOINED]
    assert len(GrowthStore(graph).lines(owner, "Andrea Camaggi")) == 2


def test_a_kind_the_policy_does_not_know_makes_no_card(card: Any) -> None:
    owner, graph, cards = card
    mark = _mark(owner, "Orbital Station", "The orbital station has a crew.")
    _store_mark(graph, owner, mark)
    growth, _ = growth_with(graph, owner, GrowthMark(mark="m1", said=True, kind="spaceship"))
    out = grow(growth, TURN, [mark], [mark.id], FACT)
    assert [o["outcome"] for o in out] == [NO_CARD]
    assert cards.entity(owner, "Office Host")["status"] == "confirmed"


def test_a_full_person_name_makes_a_card_with_its_words_as_spoken_names(card: Any) -> None:
    owner, graph, cards = card
    first = _mark(owner, "Dana Rossi", "Dana Rossi keeps the keys.", 0)
    second = _mark(owner, "Dana Rossi", "Dana Rossi works on Mondays.", 1)
    for mark in (first, second):
        _store_mark(graph, owner, mark)
    growth, _ = growth_with(
        graph,
        owner,
        GrowthMark(mark="m1", said=True, kind="person"),
        GrowthMark(mark="m2", said=True, kind="person"),
    )
    out = grow(growth, TURN, [first, second], [first.id, second.id], FACT)
    assert [o["outcome"] for o in out] == [JOINED, JOINED]
    assert {"Dana", "Rossi"} <= set(cards.entity(owner, "Dana Rossi")["aliases"])


def test_a_line_that_clashes_names_the_line_it_clashes_with(card: Any) -> None:
    owner, graph, _ = card
    mark = _mark(owner, "Office Host", "Retention is seven days.")
    _store_mark(graph, owner, mark)
    growth, judge = growth_with(graph, owner, GrowthMark(mark="m1", said=True, clashes="l1"))
    out = grow(growth, TURN, [mark], [mark.id], FACT)
    assert out[0]["outcome"] == JOINED
    assert out[0]["clash"] == "Retention is fourteen days."
    assert judge.prompts


def test_a_line_whose_note_the_store_does_not_hold_cannot_join_a_card(card: Any) -> None:
    owner, graph, _ = card
    unsaved = _mark(owner, "Office Host", "The office host has a second fan.")
    growth, _ = growth_with(graph, owner, GrowthMark(mark="m1", said=True))
    out = grow(growth, TURN, [unsaved], [unsaved.id], FACT)
    assert out[0]["outcome"] == "unknown"
    assert len(GrowthStore(graph).lines(owner, "Office Host")) == 1


def test_a_repeat_the_store_refuses_stays_a_plain_note(card: Any) -> None:
    owner, graph, _ = card
    unsaved = _mark(owner, "Office Host", "Retention stays at fourteen days.")
    growth, _ = growth_with(graph, owner, GrowthMark(mark="m1", said=True, same="l1"))
    out = grow(growth, TURN, [unsaved], [unsaved.id], FACT)
    assert [o["outcome"] for o in out] == [KEPT_PLAIN]
    assert REPEATED not in {o["outcome"] for o in out}


def test_two_lines_repeating_the_same_card_line_count_it_once(card: Any) -> None:
    owner, graph, _ = card
    first = _mark(owner, "Office Host", "Retention stays at fourteen days.", 0)
    second = _mark(owner, "Office Host", "Retention is still fourteen days.", 1)
    for mark in (first, second):
        _store_mark(graph, owner, mark)
    growth, _ = growth_with(
        graph,
        owner,
        GrowthMark(mark="m1", said=True, same="l1"),
        GrowthMark(mark="m2", said=True, same="l1"),
    )
    out = grow(growth, TURN, [first, second], [first.id, second.id], FACT)
    assert [o["outcome"] for o in out] == [REPEATED, REPEATED]
    rows = graph.read(
        f"MATCH (o:{graph.settings.occurrence_label} {{instance:$owner}}) RETURN o.alias AS alias",
        owner=owner,
    )
    assert [row["alias"] for row in rows] == [first.id]
