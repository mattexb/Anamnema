"""Hook helpers: first-mention failures, session state that cannot be saved, empty vectors."""

from pathlib import Path
from typing import Any

import pytest

from anamnema.hook_session import SessionState, cosine, load_session, save_session
from anamnema.mention_hook import first_mentions
from anamnema.setup_config import SetupError


class Budget:
    mention_cards_per_message = 2
    mention_cards_per_window = 5


def answering(found: dict[str, Any]) -> Any:
    def ask(url: str, body: dict[str, Any], token: str, policy: Any, /) -> dict[str, Any]:
        return found

    return ask


def failing(url: str, body: dict[str, Any], token: str, policy: Any, /) -> dict[str, Any]:
    raise SetupError("the memory service is down")


def test_a_card_that_cannot_come_is_no_failure_of_the_hook(tmp_path: Path) -> None:
    path = tmp_path / "s1.recall.json"
    assert first_mentions("Elian said so", path, ("u", "t", failing, None), None) is None
    assert load_session(path).entity_cards == ()


def test_an_answer_whose_lists_are_not_lists_brings_no_names(tmp_path: Path) -> None:
    path = tmp_path / "s1.recall.json"
    found = {"brought": "Elian", "asked": {"Elian": 1}, "context": "Elian is a colleague."}
    context = first_mentions("Elian", path, ("u", "t", answering(found), None), Budget())
    assert context == "Elian is a colleague."
    state = load_session(path)
    assert state.entity_cards == ()
    assert state.entity_asked == ()


def test_names_in_the_answer_are_kept_and_other_items_dropped(tmp_path: Path) -> None:
    path = tmp_path / "s1.recall.json"
    found = {"brought": ["Elian", 7], "asked": ["Lumen"], "context": ""}
    assert first_mentions("Elian", path, ("u", "t", answering(found), None), None) is None
    state = load_session(path)
    assert state.entity_cards == ("Elian",)
    assert state.entity_asked == ("Lumen",)


def test_session_state_that_cannot_be_written_is_a_setup_error(tmp_path: Path) -> None:
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("a file where the state folder should be", encoding="utf-8")
    session_state = SessionState()
    with pytest.raises(SetupError, match="recall session state not saved"):
        save_session(blocker / "s1.recall.json", session_state)


def test_cosine_of_empty_or_unequal_vectors_is_zero() -> None:
    assert cosine([], []) == 0.0
    assert cosine([1.0, 0.0], [1.0]) == 0.0
    assert cosine([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
