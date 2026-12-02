"""Memory model validators: notes with inconsistent parts and checks with inconsistent outcomes."""

import json
from typing import Any

import pytest
from pydantic import ValidationError
from test_graph import check, note

from anamnema.memory_models import Correction, MemoryNote, Outcome


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"said_at": "2026-11-27T10:00:00"}, "require a timezone"),
        ({"event_time": "2026-11-27 10:00:00"}, "require a timezone"),
        ({"source_ids": ["source-one", "source-one"]}, "repeats a source id"),
        (
            {
                "pieces": [
                    {"offset": 10, "vector": [0.0, 1.0, 0.0, 0.0]},
                    {"offset": 10, "vector": [1.0, 0.0, 0.0, 0.0]},
                ]
            },
            "repeats a passage offset",
        ),
        ({"window": None}, "require a capture or web origin"),
        (
            {
                "window": None,
                "web_origin": {
                    "source_id": "another-source",
                    "capture": "c1",
                    "tool": "WebSearch",
                    "source": "example.org",
                    "basis": "search answer",
                    "page_date": "2026-11",
                    "searched_at": "2026-11-29T10:00:00+00:00",
                    "recheck_after": "2027-01-01",
                },
            },
            "web origin differs",
        ),
    ],
)
def test_a_note_with_inconsistent_parts_is_refused(changes: dict[str, Any], message: str):
    dumps = json.dumps({**note("fixture").model_dump(mode="json"), **changes})
    with pytest.raises(ValidationError, match=message):
        MemoryNote.model_validate_json(dumps)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"against": []}, "needs against references"),
        ({"outcome": Outcome.POINTER.value, "against": []}, "needs source records"),
        ({"records": ["record-one"]}, "only a pointer check replaces source records"),
        ({"delete": True}, "only a wrong check may delete"),
        ({"outcome": Outcome.PARTLY.value}, "only a partly check requires a rewrite"),
        ({"rewrite": "A new text."}, "only a partly check requires a rewrite"),
        ({"outcome": Outcome.WRONG.value, "superseded_by": "note-two"}, "right/outdated"),
    ],
)
def test_a_check_with_inconsistent_parts_is_refused(changes: dict[str, Any], message: str):
    fields = check().model_dump(mode="json") | changes
    check_json = json.dumps(fields)
    with pytest.raises(ValidationError, match=message):
        Correction.model_validate_json(check_json)
