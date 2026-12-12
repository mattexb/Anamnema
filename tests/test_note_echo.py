"""A repeat that only says back a note the hooks delivered in its window adds no weight."""

import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from test_graph import note

from anamnema.archive_mongo import MongoArchive
from anamnema.ingest_config import archive_settings
from anamnema.merge_judge import Pair, Verdict
from anamnema.note_echo import NoteEcho, hook_deliveries
from anamnema.repeat_merge import RepeatMerger

SESSION = "11111111-2222-3333-4444-555555555555"


@pytest.fixture
def archive(disposable_mongo: Any) -> MongoArchive:
    _, client = disposable_mongo
    found = MongoArchive(client["echo_" + uuid.uuid4().hex], archive_settings())
    collections = found.settings.collections
    found.database[collections["summary"]].insert_one(
        {
            "instance": "owner",
            "session": SESSION,
            "substrate": "claude",
            "timestamp": "2026-01-01T10:00:00Z",
        }
    )
    found.database[collections["conversation"]].insert_many(
        [
            {"_id": "said-by-assistant", "instance": "owner", "source": {"type": "assistant"}},
            {"_id": "said-by-owner", "instance": "owner", "source": {"type": "user"}},
        ]
    )
    return found


def deliver(folder: Path, at: str, notes: list[str]) -> None:
    row = {"channel": "prompt", "notes": notes, "at": at}
    with (folder / f"{SESSION}.deliveries.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(row) + "\n")


def repeat(sources: tuple[str, ...], said: str | None = "2026-01-01T12:00:00+00:00") -> Any:
    made = note("owner", "repeat", session=SESSION, source_ids=sources)
    return made.model_copy(update={"said_at": said})


def test_a_delivered_note_said_back_by_the_assistant_is_an_echo(archive, tmp_path):
    deliver(tmp_path, "2026-01-01T11:00:00+00:00", ["kept"])
    echo = NoteEcho(archive, hook_deliveries(tmp_path))
    assert echo(repeat(("said-by-assistant",)), "kept")
    # The session's log is read once; a second note of it is judged on the rows already read.
    assert echo(repeat(("said-by-assistant",)), "kept")


@pytest.mark.parametrize(
    ("delivered_at", "sources", "said"),
    [
        ("2026-01-01T09:00:00+00:00", ("said-by-assistant",), "2026-01-01T12:00:00+00:00"),
        ("2026-01-01T13:00:00+00:00", ("said-by-assistant",), "2026-01-01T12:00:00+00:00"),
        ("2026-01-01T11:00:00+00:00", ("said-by-owner",), "2026-01-01T12:00:00+00:00"),
        (
            "2026-01-01T11:00:00+00:00",
            ("said-by-assistant", "unknown"),
            "2026-01-01T12:00:00+00:00",
        ),
        ("2026-01-01T11:00:00+00:00", ("said-by-assistant",), None),
    ],
)
def test_a_repeat_counts_outside_its_window_or_said_by_the_owner(
    archive, tmp_path, delivered_at, sources, said
):
    deliver(tmp_path, delivered_at, ["kept"])
    assert not NoteEcho(archive, hook_deliveries(tmp_path))(repeat(sources, said), "kept")


def test_without_a_log_or_for_another_note_nothing_is_an_echo(archive, tmp_path):
    echo = NoteEcho(archive, hook_deliveries(tmp_path))
    assert not echo(repeat(("said-by-assistant",)), "kept")
    deliver(tmp_path, "2026-01-01T11:00:00+00:00", ["other"])
    assert not NoteEcho(archive, hook_deliveries(tmp_path))(repeat(("said-by-assistant",)), "kept")
    assert not echo(repeat(("said-by-assistant",)).model_copy(update={"session": "../x"}), "kept")


def test_an_echoed_claim_joins_as_a_retelling(graph):
    class Judge:
        identity = "fixture"

    merger = RepeatMerger.__new__(RepeatMerger)
    merger.judge, merger.echo = Judge(), lambda new, kept: kept == "older"
    fresh = note("owner", "fresh")
    pair = Pair(fresh, {"id": "older"}, 0.97)
    result = merger._resolve([fresh], [(pair, Verdict.CLAIM, "")], {})
    assert result.occurrences[0]["verdict"] == Verdict.EVENT.value
    merger.echo = None
    result = merger._resolve([fresh], [(pair, Verdict.CLAIM, "")], {})
    assert result.occurrences[0]["verdict"] == Verdict.CLAIM.value


def test_times_without_a_zone_or_unreadable_never_match_and_no_summary_opens_at_the_start(
    archive, tmp_path
):
    from anamnema.note_echo import moment

    assert moment("2026-01-01T11:00:00") is None
    assert moment("not a time") is None
    assert moment(None) is None
    archive.database[archive.settings.collections["summary"]].delete_many({})
    deliver(tmp_path, "2026-01-01T09:00:00+00:00", ["kept"])
    assert NoteEcho(archive, hook_deliveries(tmp_path))(repeat(("said-by-assistant",)), "kept")
