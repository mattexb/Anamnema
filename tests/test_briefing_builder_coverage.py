"""Briefing builder: damaged provenance, an empty subject, read limits and unverified sources."""

import uuid
from pathlib import Path
from typing import Any

import pytest
from test_graph import note
from test_native_judge import judge as judge
from test_native_judge import reply, success

from anamnema.briefing_builder import BriefBuilder
from anamnema.briefing_files import BriefFiles, BriefManifest, brief_file_policy
from anamnema.briefing_inputs import note_block
from anamnema.briefing_policy import briefing_policy
from anamnema.briefing_select import brief_selector, select_briefing
from anamnema.graph_store import GraphStore
from anamnema.memory_sources import SourceLookup
from anamnema.setup_config import SetupError
from anamnema.speech_policy import speech_policy

ROWS = [
    {"speaker": "matteo", "at": "2026-11-27", "text": "Retention is fourteen days.", "cited": True}
]


class FixedSources(SourceLookup):
    """Source context that is exactly what a test says it is."""

    def __init__(self, opened: dict[str, Any]) -> None:
        self.opened = opened

    def open_note(self, store: GraphStore, instance: str, identity: str) -> dict[str, Any]:
        return self.opened


class StoredManifest(BriefFiles):
    """A briefing record whose metadata a test chose."""

    def __init__(self, metadata: dict[str, Any]) -> None:
        self.metadata = metadata

    def read(self, instance: str, identity: str) -> tuple[BriefManifest, tuple[Path, ...]]:
        manifest = BriefManifest(
            instance=instance, pages=("page-1.md",), checksums={}, metadata=self.metadata
        )
        return manifest, ()


def builder(graph: GraphStore, judge: Any, tmp_path: Path, opened: dict[str, Any]) -> BriefBuilder:
    files = BriefFiles(tmp_path / "briefings", brief_file_policy())
    return BriefBuilder(
        graph, FixedSources(opened), judge, briefing_policy(), speech_policy(), files
    )


def owner_with_notes(graph: GraphStore, *identities: str) -> str:
    owner = "brief-" + uuid.uuid4().hex
    graph.put(owner, tuple(note(owner, identity) for identity in identities))
    return owner


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        ({}, "no valid rebuild subject"),
        ({"subject": "  ", "selectors": ["note:a"]}, "no valid rebuild subject"),
        ({"subject": "retention", "selectors": "note:a"}, "no valid rebuild subject"),
        ({"subject": "retention", "selectors": []}, "selectors are invalid"),
        ({"subject": "retention", "selectors": ["note:a", 7]}, "selectors are invalid"),
    ],
)
def test_a_briefing_without_its_subject_or_selectors_cannot_be_rebuilt(
    graph: GraphStore, judge: Any, tmp_path: Path, metadata: dict[str, Any], message: str
):
    brief = builder(graph, judge, tmp_path, {})
    brief.files = StoredManifest(metadata)
    with pytest.raises(SetupError, match=message):
        brief.rebuild("fixture", "previous")


def test_a_subject_that_is_empty_after_cleaning_is_refused(
    graph: GraphStore, judge: Any, tmp_path: Path
):
    brief = builder(graph, judge, tmp_path, {})
    note_selector = brief_selector("note:a")
    with pytest.raises(SetupError, match="subject is empty"):
        brief.build("fixture", "  \n ", (note_selector,))


def test_notes_past_the_read_limit_are_warned_about_and_left_as_a_tail(
    graph: GraphStore, judge: Any, tmp_path: Path
):
    owner = owner_with_notes(graph, "note-a", "note-b")
    context = {"status": "verified"}
    brief = builder(graph, judge, tmp_path, {"context": context, "rows": ROWS})
    selectors = (brief_selector("note:note-a"), brief_selector("note:note-b"))
    selected = select_briefing(graph, owner, selectors, graph.settings.max_items)
    weight = len(
        note_block(selected.notes[0], "n1", ["matteo: x"], brief.policy, brief.speech).encode()
    )
    brief.policy = brief.policy.model_copy(
        update={"batch_bytes": weight * 2, "read_bytes": weight * 2}
    )
    reply(
        judge,
        success(
            structured_output={
                "claims": [
                    {"type": "fact", "text": "Retention is fourteen days.", "notes": ["n1"]}
                ],
                "suspect": [],
                "left_out": [],
            }
        ),
    )
    result = brief.build(owner, "retention", selectors)
    metadata = result["metadata"]
    assert metadata["broad"] is True
    assert len(metadata["tail"]) >= 1
    assert set(metadata["tail"]) <= {"note-a", "note-b"}
    assert set(metadata["unread"]) >= set(metadata["tail"])
    page = Path(result["pages"][0]).read_text(encoding="utf-8")
    assert brief.policy.broad_warning.splitlines()[0] in page


@pytest.mark.parametrize(
    ("opened", "message"),
    [
        ({"context": "none", "rows": ROWS}, "requires verified attributed source context"),
        ({"context": {"status": "unavailable"}, "rows": ROWS}, "requires verified attributed"),
        ({"context": {"status": "ok"}, "rows": []}, "has no dialogue rows"),
        ({"context": {"status": "ok"}, "rows": "text"}, "has no dialogue rows"),
        (
            {"context": {"status": "ok"}, "rows": [{"speaker": "m", "text": "x", "cited": False}]},
            "no attributed cited rows",
        ),
    ],
)
def test_a_note_without_verified_cited_source_rows_is_recorded_as_unavailable(
    graph: GraphStore, judge: Any, tmp_path: Path, opened: dict[str, Any], message: str
):
    owner = owner_with_notes(graph, "note-a")
    brief = builder(graph, judge, tmp_path, opened)
    result = brief.build(owner, "retention", (brief_selector("note:note-a"),))
    problems = result["metadata"]["problems"]
    assert any(p.startswith("source unavailable: note-a: ") and message in p for p in problems)
    assert result["metadata"]["read"] == []


def test_a_draft_over_the_page_ceiling_is_kept_when_condensing_fails(
    graph: GraphStore, judge: Any, tmp_path: Path
):
    owner = owner_with_notes(graph, "note-a")
    brief = builder(graph, judge, tmp_path, {"context": {"status": "ok"}, "rows": ROWS})
    brief.policy = brief.policy.model_copy(update={"summary_tokens": 1, "summary_tolerance": 0.0})
    reply(
        judge,
        success(
            structured_output={
                "claims": [
                    {"type": "fact", "text": "Retention is fourteen days.", "notes": ["n1"]}
                ],
                "suspect": [],
                "left_out": [],
            }
        ),
    )
    result = brief.build(owner, "retention", (brief_selector("note:note-a"),))
    assert result["condensed"] is False
    assert any("condense failed" in p for p in result["metadata"]["problems"])
