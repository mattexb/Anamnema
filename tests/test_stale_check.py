"""
The Stop hook's stale check: a memory line the assistant called stale or wrong
is put in front of it before the turn ends; quoted text, code and settled notes never ask.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from anamnema.stale_check import flagged, stale_review
from anamnema.turn_review import TurnReviewPolicy, turn_review_policy

NOW = datetime(2026, 11, 4, 6, 0, tzinfo=UTC)
DBUS = "n-dbus"
REVIEWER = "n-reviewer"
OLD_CHECKED = "n-checked"
# The card line and the reply of 2026-11-04 that started this.
CARD = [
    {
        "text": "I reach Elian through the terminal D-Bus fallback, never the job queue or tmux.",
        "notes": [DBUS],
    },
    {
        "text": "Elian is my main reviewer and co-designer for the memory system.",
        "notes": [REVIEWER],
    },
]
REPLY = (
    "Cards: mostly right, but some lines are stale or about the past.\n"
    "- It still says I reach her through the old terminal typing fallback. Tonight her message "
    "came by the message socket."
)


class FakeStore:
    """Cards, notes and check times, as the graph answers them."""

    def __init__(self, statuses: dict[str, str], judged: dict[str, str]) -> None:
        self._statuses = statuses
        self._judged = judged

    def entity_roster(self, synth: str) -> list[dict[str, Any]]:
        return []

    def entity_card(self, synth: str, name: str) -> list[dict[str, Any]]:
        return CARD if name == "Elian Naima" else []

    def notes(self, ids: list[str]) -> list[dict[str, Any]]:
        texts = {
            OLD_CHECKED: "Through the terminal fallback I reach Elian by typing into her session.",
            # Until cards are delivered (feature 5) the card line comes as a pushed note.
            DBUS: CARD[0]["text"],
            REVIEWER: CARD[1]["text"],
        }
        return [
            {"id": i, "text": texts.get(i, ""), "status": self._statuses.get(i, "active")}
            for i in ids
        ]

    def judged_at(self, ids: list[str]) -> dict[str, str]:
        return {i: self._judged[i] for i in ids if i in self._judged}


def _settings(tmp_path: Path) -> TurnReviewPolicy:
    del tmp_path  # the page folder is passed on its own
    return turn_review_policy()


def _review(tmp_path: Path, store: FakeStore, message: str) -> str | None:
    return stale_review(
        store,
        _settings(tmp_path),
        tmp_path,
        "s1",
        {"last_assistant_message": message},
        [OLD_CHECKED, DBUS, REVIEWER],
        NOW,
    )


def test_a_reply_calling_a_card_line_stale_holds_the_turn_with_that_line(tmp_path: Path) -> None:
    pointer = _review(tmp_path, FakeStore({}, {}), REPLY)
    assert pointer is not None
    page = (tmp_path / "s1.stale-review.md").read_text(encoding="utf-8")
    assert DBUS in page
    assert REVIEWER not in page  # shares no words with what was said
    assert OLD_CHECKED in page  # a pushed note on the same thing, never checked


def test_quoted_or_code_words_never_flag(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    assert flagged('He wrote "this card line is stale" yesterday.', settings) == []
    assert flagged("The flag `--outcome outdated` marks a note.", settings) == []
    assert flagged("The note is stale.", settings) == ["The note is stale."]
    # The feature's own name is not a line called stale (2026-11-04, a live false trigger).
    gate = "The full gate is running: the stale check, the card limit, paged cards."
    assert flagged(gate, settings) == []
    subject = "- **toolkit:** feat(consolidate): stale lines settled when met, paged cards."
    assert flagged(subject, settings) == []
    # A denial is not a judgement that a line is stale (2026-11-04, a live false trigger).
    assert flagged("You're right: the note is incomplete, not wrong.", settings) == []
    assert flagged("That card line isn't stale.", settings) == []
    assert flagged("This note is wrong, not stale.", settings) == ["This note is wrong, not stale."]


def test_no_stale_word_or_no_close_note_asks_nothing(tmp_path: Path) -> None:
    assert _review(tmp_path, FakeStore({}, {}), "The card came in on time.") is None
    assert (
        _review(tmp_path, FakeStore({}, {}), "This memory line is wrong about the weather.") is None
    )


def test_a_settled_note_never_asks_again(tmp_path: Path) -> None:
    store = FakeStore({DBUS: "outdated"}, {OLD_CHECKED: "2026-11-04T05:30:00+00:00"})
    assert _review(tmp_path, store, REPLY) is None


def test_talk_about_the_rules_for_notes_never_flags(tmp_path: Path) -> None:
    """Finding 19 of the 2026-11-04 memory test: rule talk held turns open."""
    settings = _settings(tmp_path)
    rules = [
        "A partly wrong note is rewritten in place, flagged with the date.",
        "Wrong notes may be deleted outright.",
        "Outdated notes are not discarded.",
        "Any stale line can be demoted from page one.",
        # The check's other name, a live false trigger of 2026-11-04.
        "False alarms: the stale-note check no longer fires on talk about the rules for notes.",
        # The rewrite feature's name, a live false trigger of 2026-11-04.
        "Partly-wrong rewrite: it worked, and the note came back active.",
    ]
    assert [s for s in rules if flagged(s, settings)] == []


def test_a_particular_note_or_line_still_flags(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    named = [
        "Cards: mostly right, but some lines are stale or about the past.",
        "The Quill card says she was built, which is wrong.",
        "Three notes are outdated.",
        "Quill's card is wrong about her birth.",
        "Card line f83b5b7d is stale.",
    ]
    assert [s for s in named if not flagged(s, settings)] == []


def test_a_card_line_brought_in_the_window_is_found_without_being_pushed(tmp_path: Path) -> None:
    """The card's lines stand for the notes they rest on, shown as that card's line; the cards
    are read only when something was called stale."""
    read: list[str] = []

    def cards() -> list[tuple[str, dict[str, Any]]]:
        read.append("cards")
        return [("Elian Naima", line) for line in CARD]

    settings = _settings(tmp_path)
    payload = {"last_assistant_message": REPLY}
    pointer = stale_review(FakeStore({}, {}), settings, tmp_path, "s1", payload, [], NOW, cards)
    assert pointer is not None
    page = (tmp_path / "s1.stale-review.md").read_text(encoding="utf-8")
    assert f"- {DBUS} (" in page
    assert "Elian Naima card: I reach Elian" in page
    assert REVIEWER not in page
    quiet = {"last_assistant_message": "The card is fine."}
    assert stale_review(FakeStore({}, {}), settings, tmp_path, "s2", quiet, [], NOW, cards) is None
    assert read == ["cards"]
    assert stale_review(FakeStore({}, {}), settings, tmp_path, "s3", payload, [], NOW) is None


def test_a_note_under_two_card_lines_keeps_its_closest(tmp_path: Path) -> None:
    lines = [
        ("Elian Naima", CARD[0]),
        ("Elian Naima", {"text": "Reached through Elian.", "notes": [DBUS]}),
    ]
    payload = {"last_assistant_message": REPLY}
    pointer = stale_review(
        FakeStore({}, {}), _settings(tmp_path), tmp_path, "s1", payload, [], NOW, lambda: lines
    )
    assert pointer is not None
    page = (tmp_path / "s1.stale-review.md").read_text(encoding="utf-8")
    assert "terminal D-Bus fallback" in page
