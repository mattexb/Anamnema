"""The stale check without general words, with a note named by id, and with a note pushed twice."""

from pathlib import Path
from typing import Any

from test_stale_check import NOW, REVIEWER, FakeStore, _settings

from anamnema.stale_check import flagged, stale_review

NAMED = "f83b5b7d0001"
NAMED_TEXT = "Elian is reached through the terminal typing fallback, never the message socket."


class IdStore(FakeStore):
    def notes(self, ids: list[str]) -> list[dict[str, Any]]:
        return [{"id": i, "text": NAMED_TEXT, "status": "active"} for i in ids]


def test_without_general_words_every_memory_word_points_at_a_line(tmp_path: Path) -> None:
    sentence = "Any stale line can be demoted from page one."
    assert flagged(sentence, _settings(tmp_path)) == []
    open_settings = _settings(tmp_path).model_copy(update={"stale_general_words": ()})
    assert flagged(sentence, open_settings) == [sentence]


def test_a_note_named_by_its_id_answers_for_the_sentences_that_follow_it(tmp_path: Path) -> None:
    message = (
        f"Line {NAMED} is stale. It still says the typing fallback reaches Elian. "
        "The reviewer weather report is wrong too."
    )
    pointer = stale_review(
        IdStore({}, {}),
        "aura",
        _settings(tmp_path),
        "s1",
        {"last_assistant_message": message},
        ([NAMED], []),
        NOW,
    )
    assert pointer is not None
    page = (tmp_path / "s1.stale-review.md").read_text(encoding="utf-8")
    assert NAMED in page
    assert "shared words" in page


def test_a_note_pushed_twice_in_the_window_is_listed_once(tmp_path: Path) -> None:
    message = "The card line about the terminal typing fallback reaching Elian is stale."
    pointer = stale_review(
        IdStore({}, {}),
        "aura",
        _settings(tmp_path),
        "s2",
        {"last_assistant_message": message},
        ([NAMED, NAMED, REVIEWER], []),
        NOW,
    )
    assert pointer is not None
    page = (tmp_path / "s2.stale-review.md").read_text(encoding="utf-8")
    assert page.count(f"- {NAMED} ") == 1
