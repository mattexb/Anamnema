"""A challenged decision kept as one decision note (KinTools 0.9.9 decide, task #172)."""

import argparse
from typing import Any

import pytest
from test_manual_memory import manual as manual

from anamnema.decide_cli import decision_args, decision_text
from anamnema.manual_memory import Entry, remember
from anamnema.setup_config import SetupError
from anamnema.speech_policy import speech_policy

DECISION = "Batches run on erse, not on this laptop."
CASE_FOR = "erse stays home when the laptop travels."
RISK = "erse has 8 GB of memory."
VERDICT = "It holds: the steps after extraction fit in 8 GB."


def asked(**more: Any) -> argparse.Namespace:
    fields: dict[str, Any] = {
        "decision": DECISION,
        "case_for": CASE_FOR,
        "risk": [RISK],
        "verdict": VERDICT,
        "holds": 0.8,
        "author": None,
        "session": None,
        "record": None,
        "project": None,
    }
    return argparse.Namespace(**{**fields, **more})


def test_the_note_names_every_part_in_order() -> None:
    assert decision_text(DECISION, CASE_FOR, [RISK, "a second"], VERDICT, 0.8).splitlines() == [
        f"Decision: {DECISION}",
        f"Strongest case for it: {CASE_FOR}",
        f"Risk 1: {RISK}",
        "Risk 2: a second",
        f"Verdict (holds 0.80 of 1.00): {VERDICT}",
    ]


def test_the_decision_is_stored_through_remember_as_a_decision() -> None:
    stored = decision_args(asked())
    assert (stored.kind, stored.entity, stored.event_time) == ("decision", [], None)
    assert stored.text.startswith(f"Decision: {DECISION}")


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"risk": []}, "and a risk"),
        ({"verdict": " "}, "and a risk"),
        ({"holds": 1.5}, "from 0.0 to 1.0"),
    ],
)
def test_an_incomplete_decision_is_refused(change: dict[str, Any], reason: str) -> None:
    with pytest.raises(SetupError, match=reason):
        decision_args(asked(**change))


def test_a_decision_note_is_stored_with_its_own_kind(manual: Any) -> None:
    instance, graph, services = manual
    text = decision_text(DECISION, CASE_FOR, [RISK], VERDICT, 0.8)
    result = remember(services, speech_policy(), instance, Entry("decision", text, "aura"))
    note = graph.note(instance, result["note"])
    assert (note["kind"], note["text"]) == ("decision", text)
