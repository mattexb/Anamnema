"""Owner replies bound to numbered proposals; event classes that meet through a shared record."""

from typing import Literal

import pytest

from anamnema.archive_models import Record
from anamnema.binding import Binding, bind_answer, bindings, describe
from anamnema.lesson_evidence import Episode, event_classes
from anamnema.notes_policy import Names, notes_policy
from anamnema.setup_config import SetupError
from anamnema.speech import Row


def row(number: int, speaker: Literal["owner", "agent", "member"], text: str) -> Row:
    source = Record("a", "claude", "s", "conversation", "2026-01-01", number, {})
    return Row(number, speaker, text, source)


PROPOSAL = "Options:\n1. keep the gate\n2. drop the gate\n3. rename the gate\n"


def test_an_owner_reply_binds_to_the_proposal_that_came_just_before_it() -> None:
    rows = (
        row(1, "agent", PROPOSAL),
        row(2, "owner", "I agree with 1 and disagree with 2."),
        row(3, "owner", "Unrelated follow-up."),
    )
    found = bindings(rows, notes_policy())
    assert set(found) == {2}
    assert found[2] == Binding(1, (2,), (1,), (3,))


def test_a_proposal_with_too_few_items_is_not_a_proposal() -> None:
    rows = (row(1, "agent", "1. only one item\n"), row(2, "owner", "agree with 1"))
    assert bindings(rows, notes_policy()) == {}


def test_rejection_wins_over_agreement_for_the_same_item() -> None:
    proposal = row(5, "agent", PROPOSAL)
    bound = bind_answer("agree with 1, 2 but disagree with 2", proposal, notes_policy())
    assert bound.rejected == (2,)
    assert bound.accepted == (1,)
    assert bound.unresolved == (3,)


def test_silence_leaves_every_item_unresolved() -> None:
    bound = bind_answer("ok, thanks", row(5, "agent", PROPOSAL), notes_policy())
    assert (bound.rejected, bound.accepted, bound.unresolved) == ((), (), (1, 2, 3))


def test_a_pattern_that_yields_no_integer_is_refused() -> None:
    policy = notes_policy().model_copy(update={"numbers_pattern": r"\S+"})
    unnumbered_row = row(5, "agent", PROPOSAL)
    with pytest.raises(SetupError, match="integer item numbers"):
        bind_answer("agree with 1, 2", unnumbered_row, policy)


def test_the_description_names_code_as_the_interpreter() -> None:
    names = Names(owner="Owner", agent="Agent")
    text = describe(Binding(4, (2,), (1,), (3,)), names)
    assert text == (
        "[binding by code, not Owner's words: this Owner row answers Agent's numbered list in #4; "
        "Owner REJECTS Agent's pick on items 2; Owner accepts it on items 1; "
        "items 3 are not addressed by name]"
    )
    bare = describe(Binding(4, (), (), ()), names)
    assert bare == (
        "[binding by code, not Owner's words: this Owner row answers Agent's numbered list in #4]"
    )


def test_episodes_that_share_a_record_after_joining_stay_one_event() -> None:
    episodes = [
        Episode("a", "lesson", "failure", "e1", ("r1",)),
        Episode("b", "lesson", "failure", "e2", ("r1",)),
        Episode("c", "lesson", "failure", "e3", ("r1",)),
    ]
    found = event_classes(episodes, "lesson")
    assert len(found) == 1
    assert found[0].notes == ("a", "b", "c")


def test_a_members_message_between_proposal_and_answer_binds_nothing() -> None:
    """another session's message is not the owner's answer, and it does not
    cancel the proposal the owner then answers."""
    rows = (
        row(1, "agent", PROPOSAL),
        row(2, "member", "1 and 2 look fine to me."),
        row(3, "owner", "I agree with 1."),
    )
    found = bindings(rows, notes_policy())
    assert set(found) == {3}
