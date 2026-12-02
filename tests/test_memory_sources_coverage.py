"""Source lookup refusals against a real archive, and notes opened without a source reader."""

import uuid
from pathlib import Path
from typing import Any

import pytest
from pymongo import MongoClient
from pymongo.collection import Collection
from test_archive_failures import archive_for, snapshot
from test_graph import note

from anamnema.archive_codec import encode_record
from anamnema.archive_models import Record, canonical
from anamnema.archive_mongo import MongoArchive
from anamnema.graph_store import MemoryDenied
from anamnema.ingest_config import archive_settings
from anamnema.memory_sources import SourceLookup
from anamnema.merge_graph import MergeGraph
from anamnema.setup_config import SetupError
from anamnema.source_display import SourceDisplay
from anamnema.source_policy import source_policy
from anamnema.speech_policy import speech_policy
from anamnema.substrates.claude_speech import ClaudeSpeechReader
from anamnema.window_store import WindowStore


def stored(disposable_mongo: Any, tmp_path: Path) -> tuple[MongoArchive, Any]:
    archive = archive_for(disposable_mongo)
    read = snapshot(tmp_path)
    archive.write(list(read.records))
    return archive, read.records[0]


def collection(archive: MongoArchive) -> Any:
    return archive.database[archive.settings.collections["conversation"]]


def test_a_context_scan_wider_than_the_lookup_bound_is_refused(disposable_mongo: Any) -> None:
    archive = archive_for(disposable_mongo)
    display = SourceDisplay(
        WindowStore(archive, source_policy()), ClaudeSpeechReader(speech_policy())
    )
    assert display.policy.context_records > 1
    with pytest.raises(SetupError, match="exceeds the record lookup bound"):
        SourceLookup(archive, 1, 1000, display)


def test_a_request_without_an_owner_a_count_or_with_a_repeat_is_refused(
    disposable_mongo: Any, tmp_path: Path
) -> None:
    archive, record = stored(disposable_mongo, tmp_path)
    lookup = SourceLookup(archive, 2, 100000)
    for owner, identities in (("", (record.identity,)), ("agent", ()), ("agent", ("a", "b", "c"))):
        with pytest.raises(SetupError, match="empty source request or record count"):
            lookup.records(owner, identities)
    with pytest.raises(SetupError, match="source request repeats an id"):
        lookup.records("agent", (record.identity, record.identity))


def test_sources_that_together_exceed_the_byte_limit_are_refused(
    disposable_mongo: Any, tmp_path: Path
) -> None:
    archive, first = stored(disposable_mongo, tmp_path)
    second = Record(
        first.instance,
        first.substrate,
        first.session,
        "conversation",
        "2026-01-02",
        2,
        first.source,
    )
    archive.write([second])
    size = len(canonical(first.source))
    identities = (first.identity, second.identity)
    tight_lookup = SourceLookup(archive, 2, size + 1)
    with pytest.raises(SetupError, match="exceeds configured byte limit"):
        tight_lookup.records("agent", identities)
    assert len(SourceLookup(archive, 2, size * 2).records("agent", identities)) == 2


def test_an_archived_summary_is_not_a_conversation_source(
    disposable_mongo: Any, tmp_path: Path
) -> None:
    archive, record = stored(disposable_mongo, tmp_path)
    summary = Record(
        record.instance, record.substrate, record.session, "summary", "2026-01-03", 3, record.source
    )
    collection(archive).insert_one(encode_record(summary, archive.settings))
    summary_lookup = SourceLookup(archive, 2, 100000)
    with pytest.raises(SetupError, match="wrong record kind"):
        summary_lookup.records("agent", (summary.identity,))


def test_an_unavailable_archive_is_a_setup_error(disposable_mongo: Any, tmp_path: Path) -> None:
    _, record = stored(disposable_mongo, tmp_path)
    host, port = disposable_mongo[1].address
    client: MongoClient[dict[str, Any]] = MongoClient(
        f"mongodb://{host}:{port}", directConnection=True, serverSelectionTimeoutMS=200
    )
    archive = MongoArchive(client["test_" + uuid.uuid4().hex], archive_settings())
    client.close()
    down_lookup = SourceLookup(archive, 2, 100000)
    with pytest.raises(SetupError, match="source lookup failed"):
        down_lookup.records("agent", (record.identity,))


def test_a_missing_source_is_denied(disposable_mongo: Any, tmp_path: Path) -> None:
    archive, record = stored(disposable_mongo, tmp_path)
    foreign_lookup = SourceLookup(archive, 2, 100000)
    with pytest.raises(MemoryDenied, match="absent or belongs to another assistant"):
        foreign_lookup.records("someone-else", (record.identity,))


def test_a_note_and_its_retelling_open_without_a_source_reader(
    graph: Any, disposable_mongo: Any, tmp_path: Path
) -> None:
    archive, record = stored(disposable_mongo, tmp_path)
    owner = record.instance
    root = note(owner, "root", source_ids=(record.identity,))
    alias = note(owner, "alias", source_ids=(record.identity,))
    graph.put(owner, (root,))
    occurrence = {
        "note": alias,
        "under": "root",
        "verdict": "same_claim",
        "model": "fixture-judge",
        "score": 0.95,
    }
    assert MergeGraph(graph).append(owner, [occurrence]) == 1
    lookup = SourceLookup(archive, 2, 100000)
    plain = lookup.open_note(graph, owner, "root")
    assert plain["context"] == {"status": "unavailable", "reason": "no source reader configured"}
    assert plain["occurrences"][0]["alias"] == "alias"
    raw = lookup.open_note(graph, owner, "root", include_raw=True)
    assert raw["sources"][0]["source_line"] == record.source_line
    assert raw["occurrences"][0]["sources"] == [record.source]


def test_a_store_that_returns_another_owners_source_is_refused(
    disposable_mongo: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive, record = stored(disposable_mongo, tmp_path)
    real_find = Collection.find

    def ignoring_owner(self: Collection[Any], query: dict[str, Any], *args: Any, **kwargs: Any):
        # A store that drops the owner condition: the lookup must still refuse the row.
        return real_find(self, {"_id": query["_id"]}, *args, **kwargs)

    monkeypatch.setattr(Collection, "find", ignoring_owner)
    lookup = SourceLookup(archive, 2, 100000)
    with pytest.raises(SetupError, match="ownership/identity differs"):
        lookup.records("someone-else", (record.identity,))
