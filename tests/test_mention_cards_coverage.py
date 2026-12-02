"""Mention cards: a card that fails to load, and a shared name asked about once."""

from typing import Any

from test_mention_cards import ROSTER

from anamnema.mention_cards import CardWindow, mention_cards


def test_a_card_that_cannot_be_read_brings_nothing_and_is_not_counted() -> None:
    def failing(name: str) -> list[dict[str, Any]] | None:
        raise OSError("graph unreachable")

    window = CardWindow()
    assert mention_cards("Elian and Andrea", lambda: ROSTER, failing, window) is None
    assert window.brought == []


def test_a_shared_name_is_asked_about_once_per_window() -> None:
    window = CardWindow()
    asked = mention_cards("Camaggi called", lambda: ROSTER, lambda name: [], window)
    assert asked == (
        "'camaggi' can mean Andrea Camaggi or Sara Sgarbi: ask who is meant before using it."
    )
    assert window.asked == ["camaggi"]
    assert mention_cards("Camaggi again", lambda: ROSTER, lambda name: [], window) is None
