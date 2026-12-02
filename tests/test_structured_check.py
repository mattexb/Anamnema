"""A check that corrects a note names what speaks against it (KinTools task #172)."""

from typing import Any

import pytest
from pydantic import JsonValue, ValidationError

from anamnema.archive_models import digest
from anamnema.graph_corrections import check_fingerprint
from anamnema.memory_models import Correction, Outcome

AGAINST = "the record names Lumen, not Elian"


def correction(outcome: str, **more: Any) -> Correction:
    fields: dict[str, Any] = {
        "id": "c1",
        "note": "n1",
        "outcome": Outcome(outcome),
        "reason": "what the source says",
        "against": ("rec",),
    }
    if outcome == "partly":
        fields["rewrite"] = "the corrected text"
    return Correction(**{**fields, **more})


@pytest.mark.parametrize("outcome", ["partly", "wrong"])
def test_a_correction_without_a_risk_is_refused(outcome: str) -> None:
    with pytest.raises(ValidationError, match="speaks against it"):
        correction(outcome)


@pytest.mark.parametrize("outcome", ["partly", "wrong"])
def test_a_correction_with_a_risk_is_valid(outcome: str) -> None:
    assert correction(outcome, risks=(AGAINST,)).risks == (AGAINST,)


@pytest.mark.parametrize("outcome", ["right", "outdated"])
def test_a_confirmation_needs_no_weighing(outcome: str) -> None:
    assert correction(outcome).risks is None


def test_a_blank_risk_is_refused() -> None:
    with pytest.raises(ValidationError):
        correction("wrong", risks=(" ",))


def test_an_old_check_keeps_its_fingerprint() -> None:
    check = correction("right")
    before = check.model_dump(mode="json", exclude={"case_for", "risks"})
    payload: dict[str, JsonValue] = {"check": before}
    assert check_fingerprint(check) == digest(payload)


def test_the_weighing_changes_the_fingerprint() -> None:
    plain = check_fingerprint(correction("wrong", risks=(AGAINST,)))
    weighed = check_fingerprint(correction("wrong", risks=(AGAINST,), case_for="the date fits"))
    assert plain != weighed
