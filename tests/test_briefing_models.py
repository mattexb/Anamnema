"""Citation accounting never turns omitted or unsupported evidence into complete recall."""

import pytest

from anamnema.briefing_models import (
    BriefAnswer,
    BriefClaim,
    BriefDisposition,
    BriefLedger,
    CombinedBrief,
)
from anamnema.setup_config import SetupError


def claim(*notes, text="A dated fixture observation.", kind="fact"):
    return BriefClaim(type=kind, text=text, notes=notes)


def answer(*claims, suspect=(), left_out=()):
    return BriefAnswer(claims=claims, suspect=suspect, left_out=left_out)


def test_unknown_citation_drops_the_whole_claim_not_just_the_bad_id():
    ledger = BriefLedger(("first", "second"))
    ledger.read(answer(claim("n1", "foreign"), claim("n2")), {"n1": "first", "n2": "second"})
    assert [c.notes for c in ledger.claims] == [("second",)]
    assert ledger.left_out[0].note == "first"
    assert ledger.status == "partial"
    assert any("dropped whole" in problem for problem in ledger.problems)


def test_every_note_is_cited_omitted_or_suspect_and_none_mutates_memory():
    ledger = BriefLedger(("first", "second", "third"))
    ledger.read(
        answer(
            claim("n1", "n1", text="one\ncontinued"),
            suspect=(BriefDisposition(note="n2", reason="dated value may have changed"),),
            left_out=(BriefDisposition(note="n3", reason="different subject"),),
        ),
        {"n1": "first", "n2": "second", "n3": "third"},
    )
    assert ledger.status == "ready"
    assert ledger.processed == set(ledger.selected)
    assert ledger.claims[0].notes == ("first",)
    assert ledger.claims[0].text == "one continued"
    assert [item.note for item in ledger.suspect] == ["second"]
    assert [item.note for item in ledger.left_out] == ["third"]


def test_combine_cannot_launder_a_note_that_only_appeared_in_an_omission():
    ledger = BriefLedger(("first", "second"))
    labels = {"n1": "first", "n2": "second"}
    ledger.read(
        answer(
            claim("n1"),
            left_out=(BriefDisposition(note="n2", reason="different subject"),),
        ),
        labels,
    )
    ledger.combine(CombinedBrief(claims=(claim("n1", "n2"),)), labels)
    assert not ledger.claims
    assert ledger.status == "partial"
    assert any("lost in combining" in item.reason for item in ledger.left_out)


def test_lost_combine_citation_is_visible_and_contradiction_is_preserved():
    ledger = BriefLedger(("first", "second", "third"))
    labels = {"n1": "first", "n2": "second", "n3": "third"}
    ledger.read(answer(claim("n1", "n2", kind="contradiction"), claim("n3")), labels)
    ledger.combine(CombinedBrief(claims=(claim("n1", "n2", kind="contradiction"),)), labels)
    assert ledger.claims[0].type == "contradiction"
    assert ledger.claims[0].notes == ("first", "second")
    assert ledger.left_out[-1].note == "third"
    assert ledger.status == "partial"


def test_selected_but_never_read_is_not_ready_and_unknown_disposition_does_not_account():
    ledger = BriefLedger(("first", "second"))
    assert ledger.status == "failed"
    ledger.read(
        answer(left_out=(BriefDisposition(note="foreign", reason="not relevant"),)),
        {"n1": "first"},
    )
    assert ledger.processed == {"first"}
    assert ledger.status == "partial"
    assert ledger.left_out[0].note == "first"


def test_bad_or_repeated_batch_leaves_existing_ledger_unchanged():
    ledger = BriefLedger(("first", "second"))
    ledger.read(answer(claim("n1")), {"n1": "first"})
    for labels in ({}, {"n1": "foreign"}, {"n1": "first"}, {"x": "second", "y": "second"}):
        before = repr(ledger)
        unlabelled_answer = answer()
        with pytest.raises(SetupError):
            ledger.read(unlabelled_answer, labels)
        assert repr(ledger) == before
    for selected in (("same", "same"), ("",)):
        with pytest.raises(SetupError):
            BriefLedger(selected)


def test_a_passed_over_note_within_the_share_keeps_the_briefing_ready():
    ids = tuple(f"note{i}" for i in range(10))
    labels = {f"n{i}": identity for i, identity in enumerate(ids)}
    cited = [claim(label) for label in list(labels)[:9]]
    tolerant = BriefLedger(ids, passed_over_share=0.2)
    tolerant.read(answer(*cited), labels)
    assert tolerant.problems == ["unaccounted note: note9"]
    assert tolerant.status == "ready"
    strict = BriefLedger(ids)
    strict.read(answer(*cited), labels)
    assert strict.status == "partial"


def test_notes_that_cannot_be_opened_keep_it_ready_only_within_the_share():
    ids = tuple(f"note{i}" for i in range(12))
    labels = {f"n{i}": identity for i, identity in enumerate(ids[:10])}
    ledger = BriefLedger(ids, passed_over_share=0.2)
    ledger.read(answer(*(claim(label) for label in labels)), labels)
    assert ledger.status == "partial"  # two notes never read, for no recorded reason
    for identity in ids[10:]:
        ledger.leave_unopened(identity, "no source")
    assert ledger.status == "ready"
    assert ledger.problems[0] == "source unavailable: note10: no source"
    ledger.problems.append("unaccounted note: note0")
    assert ledger.status == "partial"  # every kind of gap counts towards the one share


def test_a_briefing_with_no_note_it_could_open_is_failed():
    ledger = BriefLedger(("first",), passed_over_share=1.0)
    ledger.leave_unopened("first", "no source")
    assert ledger.status == "failed"


def test_too_many_gaps_or_any_other_problem_keep_it_partial():
    ids = ("first", "second")
    labels = {"n1": "first", "n2": "second"}
    gaps = BriefLedger(ids, passed_over_share=0.2)
    gaps.read(answer(claim("n1")), labels)
    assert gaps.status == "partial"
    firm = BriefLedger(ids, passed_over_share=1.0)
    firm.read(answer(claim("n1"), claim("n2")), labels)
    firm.problems.append("read batch failed: fixture")
    assert firm.status == "partial"
