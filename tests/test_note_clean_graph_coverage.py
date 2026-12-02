"""Cleanup reads: a note that is gone is left out, not an error."""

from typing import Any

from test_note_clean import stored as stored

from anamnema.note_clean_graph import CleanGraph

__all__ = ["stored"]


def test_a_note_that_is_gone_is_left_out_of_the_notes_read(stored: tuple[str, CleanGraph]):
    _, clean = stored
    found: dict[str, Any] = clean.notes(["old", "vanished", "far"])
    assert sorted(found) == ["far", "old"]
