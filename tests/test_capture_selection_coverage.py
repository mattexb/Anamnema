"""Capture selections that cannot hold together are refused as a whole or when applied."""

from pathlib import Path

import pytest
from pydantic import ValidationError
from test_capture_selection import data
from test_marked_capture import record

from anamnema.capture_selection import CaptureSelection, RecordAnchor, pin_capture, select_capture
from anamnema.marked_capture import capture_policy
from anamnema.setup_config import SetupError
from anamnema.speech_policy import speech_policy

ANCHOR = RecordAnchor(id="a" * 64, line=1)


def selection(**changes: object) -> dict[str, object]:
    base: dict[str, object] = {
        "instance": "fixture",
        "session": "session-one",
        "transcript": Path("/sessions/one.jsonl"),
        "mode": "stretch",
        "start": None,
        "end": ANCHOR,
    }
    return {**base, **changes}


def test_a_relative_transcript_is_refused() -> None:
    relative_selection = selection(transcript=Path("one.jsonl"))
    with pytest.raises(ValidationError, match="must be absolute"):
        CaptureSelection.model_validate(relative_selection)


def test_a_closed_stretch_needs_its_observed_end() -> None:
    open_end_selection = selection(end=None)
    with pytest.raises(ValidationError, match="needs an observed end record"):
        CaptureSelection.model_validate(open_end_selection)


def test_a_turn_keeps_its_upper_bound_open() -> None:
    for changes in ({"end": ANCHOR}, {"end": None, "empty": True}):
        turn_selection = selection(mode="turn", **changes)
        with pytest.raises(ValidationError, match="keeps its upper bound open"):
            CaptureSelection.model_validate(turn_selection)


def test_a_stretch_whose_end_was_lost_is_refused_when_applied(tmp_path: Path) -> None:
    policy, speech = capture_policy(), speech_policy()
    rows = data(tmp_path, record("fact: First.", uuid="one"), record("Prompt.", type="user"))
    pinned = pin_capture(rows, "fixture", "session-one", policy, speech, turn=False)
    endless = pinned.model_copy(update={"end": None})
    with pytest.raises(SetupError, match="has no end"):
        select_capture(rows, endless, policy, speech)


def test_a_stretch_that_ends_before_it_starts_is_refused(tmp_path: Path) -> None:
    policy, speech = capture_policy(), speech_policy()
    rows = data(
        tmp_path,
        record("fact: First.", uuid="one"),
        record("fact: Second.", uuid="two"),
        record("fact: Third.", uuid="three"),
    )
    anchors = [RecordAnchor(id=row.identity, line=row.source_line) for row in rows.records]
    values = selection(transcript=rows.path, start=anchors[2], end=anchors[0])
    backwards = CaptureSelection.model_validate(values)
    with pytest.raises(SetupError, match="boundaries are reversed"):
        select_capture(rows, backwards, policy, speech)
    forwards = CaptureSelection.model_validate({**values, "start": anchors[0], "end": anchors[2]})
    assert [row.source_line for row in select_capture(rows, forwards, policy, speech).records] == [
        2,
        3,
    ]
