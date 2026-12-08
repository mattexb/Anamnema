"""Concept linker: a policy that cannot be read, and the source rows it shows the model."""

from pathlib import Path
from typing import Any

import pytest

from anamnema.concept_linker import concept_link_policy, source_rows
from anamnema.memory_sources import SourceLookup
from anamnema.setup_config import SetupError


class Lookup(SourceLookup):
    """A source lookup answering with one fixed opened note, or refusing."""

    def __init__(self, opened: dict[str, Any] | None) -> None:
        self.opened = opened

    def open_note(self, store, instance, identity, include_raw=False):
        if self.opened is None:
            raise SetupError("archived conversation is gone")
        return self.opened


@pytest.mark.parametrize("content", [None, b"\xff\xfe", b'{"unknown": 1}'])
def test_a_link_policy_that_cannot_be_read_is_refused(tmp_path: Path, content) -> None:
    path = tmp_path / "links.json"
    if content is not None:
        path.write_bytes(content)
    with pytest.raises(SetupError, match="invalid concept link policy"):
        concept_link_policy(path)


def test_a_note_without_a_lookup_or_with_rows_switched_off_shows_no_rows(graph) -> None:
    policy = concept_link_policy()
    assert source_rows(None, graph, "owner", "n1", policy) == []
    silent = policy.model_copy(update={"source_rows": 0})
    assert source_rows(Lookup({"rows": [{"text": "x"}]}), graph, "owner", "n1", silent) == []


def test_a_note_whose_source_cannot_be_opened_is_still_judged_without_rows(graph) -> None:
    assert source_rows(Lookup(None), graph, "owner", "n1", concept_link_policy()) == []


def test_cited_rows_come_first_and_each_is_cut_to_the_policy_length(graph) -> None:
    policy = concept_link_policy().model_copy(update={"source_rows": 2, "row_characters": 12})
    opened = {
        "rows": [
            {"speaker": "assistant", "text": "Uncited words that run on", "cited": False},
            {"speaker": None, "text": "Cited words that are long", "cited": True},
            "not a row",
            {"speaker": "matteo", "text": None, "cited": True},
        ]
    }
    shown = source_rows(Lookup(opened), graph, "owner", "n1", policy)
    assert shown == ["unknown: Cited words ", "matteo: "]
    assert source_rows(Lookup({"rows": "none"}), graph, "owner", "n1", policy) == []
