"""Extracted web facts become web notes on their own originals; changed facts date each other."""

import json
import os
import uuid
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from search_fixtures import SearchHTTP

from anamnema.archive_mongo import MongoArchive
from anamnema.graph_search import GraphSearch
from anamnema.ingest_config import archive_settings
from anamnema.memory_sources import SourceLookup
from anamnema.merge_judge import Pair
from anamnema.merge_policy import merge_policy
from anamnema.repeat_merge import RepeatMerger
from anamnema.search_services import CPUEncoder, LocalJSON, load_search_services
from anamnema.setup_config import Endpoint, SetupError
from anamnema.source_display import SourceDisplay
from anamnema.source_policy import source_policy
from anamnema.speech_policy import speech_policy
from anamnema.substrates.claude_speech import ClaudeSpeechReader
from anamnema.web_notes import cap_web, web_line, web_notes_policy
from anamnema.web_store import (
    WebRepeatMerger,
    WebServices,
    WebStorer,
    older_of,
    page_date,
    recheck_date,
    stated,
    web_store_policy,
)
from anamnema.window_store import WindowStore

POLICY = web_store_policy()
NOTES = web_notes_policy()


@pytest.fixture
def web(graph: Any, disposable_mongo: Any, tmp_path: Path) -> Iterator[tuple[str, Any, Any, Any]]:
    _, client = disposable_mongo
    instance = "web-" + uuid.uuid4().hex
    archive = MongoArchive(client["web_" + uuid.uuid4().hex], archive_settings())
    display = SourceDisplay(
        WindowStore(archive, source_policy()), ClaudeSpeechReader(speech_policy())
    )
    sources = SourceLookup(
        archive, graph.settings.max_items, graph.settings.max_source_bytes, display
    )
    with SearchHTTP() as server:
        policy = load_search_services().model_copy(update={"dimensions": 4})
        connection = LocalJSON(
            Endpoint(host="127.0.0.1", port=server.server.server_port),
            policy,
            "fixture-search-token",
            policy.timeout_seconds,
        )
        services = WebServices(graph, archive, CPUEncoder(connection))
        storer = WebStorer(services, POLICY, instance, tmp_path / "facts")
        yield instance, graph, storer, sources


def facts_file(root: Path, capture: str, facts: list[dict[str, str]], tool: str = "WebSearch"):
    path = root / "facts" / "s1" / f"{capture}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = {
        "capture": capture,
        "session": "s1",
        "agent": "",
        "tool": tool,
        "at": "2026-11-29T10:00:00+00:00",
        "facts": [{"id": f"{capture}-{n}", **fact} for n, fact in enumerate(facts)],
    }
    path.write_text(json.dumps(kept), encoding="utf-8")
    return path


def fact(text: str, date: str = "not stated") -> dict[str, str]:
    return {"text": text, "source": "example.org", "basis": "search answer", "date": date}


def test_a_fact_becomes_a_web_note_on_its_own_original(web: Any, tmp_path: Path) -> None:
    instance, graph, storer, sources = web
    path = facts_file(tmp_path, "c1", [fact("Kettles boil water at 100 C.", "2026-11")])
    result = storer.run(5)
    assert (result["files"], result["notes"], result["already_stored"]) == (1, 1, 0)
    assert not path.exists()
    assert (path.parent / POLICY.stored_folder / path.name).is_file()
    (note,) = graph.read(
        f"MATCH (n:{graph.settings.note_label} {{instance:$instance}}) "
        "RETURN n.note_id AS id, n.kind AS kind, n.web_page_date AS date, "
        "n.web_recheck_after AS recheck, n.web_capture AS capture",
        instance=instance,
    )
    assert (note["kind"], note["date"], note["capture"]) == ("web", "2026-11", "c1")
    assert note["recheck"] == recheck_date("2026-11-29T10:00:00+00:00", POLICY.recheck_days)
    opened = sources.open_note(graph, instance, note["id"])
    (row,) = opened["rows"]
    assert (row["speaker"], row["basis"], row["page_date"]) == (
        "example.org",
        "search answer",
        "2026-11",
    )
    assert row["text"] == "Kettles boil water at 100 C."


def test_storing_the_same_facts_again_writes_nothing_twice(web: Any, tmp_path: Path) -> None:
    _, _, storer, _ = web
    path = facts_file(tmp_path, "c1", [fact("Tea is a drink.")])
    storer.run(1)
    (path.parent / POLICY.stored_folder / path.name).replace(path)
    again = storer.run(1)
    assert (again["notes"], again["already_stored"]) == (0, 1)


def test_a_newer_page_outdates_the_older_fact(web: Any, tmp_path: Path) -> None:
    instance, graph, storer, _ = web
    facts_file(tmp_path, "old", [fact("The latest kettle model is K1.", "2025-03")])
    storer.run(1)
    facts_file(tmp_path, "new", [fact("The latest kettle model is K2.", "2026-10")])
    storer.run(1)
    ids = {
        row["capture"]: row["id"]
        for row in graph.read(
            f"MATCH (n:{graph.settings.note_label} {{instance:$instance}}) "
            "RETURN n.note_id AS id, n.web_capture AS capture",
            instance=instance,
        )
    }
    counts = storer.outdate({ids["new"]: ids["old"]})
    assert counts == {"outdated": 1, "undecided": 0}
    old = graph.note(instance, ids["old"])
    assert (old["status"], old["superseded_by"]) == ("outdated", ids["new"])


def test_undated_or_overlapping_pages_decide_nothing(web: Any, tmp_path: Path) -> None:
    instance, graph, storer, _ = web
    facts_file(tmp_path, "a", [fact("Fact A.", "2026-11")])
    facts_file(tmp_path, "b", [fact("Fact B.", "2026-11-05")])
    storer.run(2)
    ids = [
        row["id"]
        for row in graph.read(
            f"MATCH (n:{graph.settings.note_label} {{instance:$instance}}) "
            "RETURN n.note_id AS id ORDER BY n.web_capture",
            instance=instance,
        )
    ]
    assert storer.outdate({ids[0]: ids[1]}) == {"outdated": 0, "undecided": 1}
    assert storer.outdate({ids[0]: "web-missing"}) == {"outdated": 0, "undecided": 1}


@pytest.mark.parametrize(
    ("new", "old", "older"),
    [
        ("2026-10", "2025-03", "old"),
        ("2024", "2026-01-02", "new"),
        ("2026-11", "2026-11-05", None),
        ("not stated", "2026", None),
        ("2026-11-05", "2026-11-05", None),
    ],
)
def test_older_of_reads_only_stated_page_dates(new: str, old: str, older: str | None) -> None:
    assert older_of(new, old, POLICY) == older


def test_the_merge_keeps_only_web_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    pairs = [
        Pair(new=None, old={"id": "a", "kind": "web"}, score=0.9),
        Pair(new=None, old={"id": "b", "kind": "fact"}, score=0.95),
    ]
    monkeypatch.setattr(RepeatMerger, "candidates", lambda *_: pairs)
    merger = object.__new__(WebRepeatMerger)
    assert [p.old["id"] for p in merger.candidates([])] == ["a"]


def test_a_merge_on_another_store_is_refused(graph: Any, tmp_path: Path) -> None:
    other = object.__new__(WebRepeatMerger)
    other.store = object()
    services = WebServices(graph, None, None, other)
    with pytest.raises(SetupError):
        WebStorer(services, POLICY, "i", tmp_path)


def test_unreadable_store_policy_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(SetupError):
        web_store_policy(tmp_path / "missing.json")


def test_web_line_says_what_a_page_said_and_marks_a_due_recheck() -> None:
    note = {
        "id": "web-1",
        "kind": "web",
        "web_source": "example.org",
        "web_basis": "quoted",
        "web_page_date": "2026-11",
        "web_searched_at": "2026-11-29T10:00:00+00:00",
        "web_recheck_after": "2026-01-01",
        "status": "outdated",
        "superseded_by": "web-2",
    }
    line = web_line(note, "Tea is a drink.", "2026-11-29", NOTES)
    assert line.startswith("- [web, quoted, page date 2026-11, CHECK AGAIN, outdated, replaced")
    assert "source: example.org; searched 2026-11-29" in line
    assert NOTES.reading in line
    assert line.endswith("[web-1]")


def test_at_most_the_cap_of_web_notes_reach_a_prompt() -> None:
    notes = [{"id": str(n), "kind": "web"} for n in range(5)] + [{"id": "f", "kind": "fact"}]
    kept = cap_web(notes, NOTES.max_per_prompt)
    assert [n["id"] for n in kept] == [*map(str, range(NOTES.max_per_prompt)), "f"]


def test_one_bad_facts_file_moves_aside_and_the_next_is_stored(web: Any, tmp_path: Path) -> None:
    """Vela's review W-4: a file wrong in itself goes to stuck with its error; storing goes on."""
    _, _, storer, _ = web
    bad = facts_file(tmp_path, "bad", [fact("Broken.")])
    data = json.loads(bad.read_text(encoding="utf-8"))
    data["at"] = ""
    bad.write_text(json.dumps(data), encoding="utf-8")
    os.utime(bad, (1, 1))
    facts_file(tmp_path, "good", [fact("Tea is a drink.")])
    result = storer.run(5)
    assert (result["refused"], result["files"], result["notes"]) == (1, 1, 1)
    assert (bad.parent / POLICY.stuck_folder / bad.name).is_file()
    assert (bad.parent / POLICY.stuck_folder / "bad.error").read_text(encoding="utf-8")


@pytest.mark.parametrize("typo", ["2026-02-30", "2026-13", "2026-00-10"])
def test_a_date_the_calendar_lacks_is_not_stated(typo: str) -> None:
    """Vela's review W-5: a model's typo is kept as not stated and orders nothing."""
    assert not stated(typo, POLICY)
    assert page_date(typo, POLICY) == POLICY.not_stated
    assert older_of(typo, "2025-01", POLICY) is None


def test_a_said_note_never_pairs_with_a_web_note(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vela's review W-1: the ordinary repeat merge leaves web notes out for a non-web note."""
    stored = {
        "web-1": {"id": "web-1", "kind": "web", "status": "active"},
        "fact-1": {"id": "fact-1", "kind": "fact", "status": "active"},
    }
    monkeypatch.setattr(GraphSearch, "meaning", lambda *_a: [("web-1", 0.99), ("fact-1", 0.98)])
    merger = object.__new__(RepeatMerger)
    merger.store = SimpleNamespace(note=lambda _i, identity: stored[identity])
    merger.policy = merge_policy()
    said = SimpleNamespace(id="n1", instance="i", kind="fact", passage_vector=(1.0, 0.0))
    assert [pair.old["id"] for pair in merger.candidates([said])] == ["fact-1"]
    web_fact = SimpleNamespace(id="n2", instance="i", kind="web", passage_vector=(1.0, 0.0))
    assert [pair.old["id"] for pair in merger.candidates([web_fact])] == ["web-1"]
