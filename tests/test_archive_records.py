"""Transcript records archived through ``anamnema serve`` alone: the client cannot reach the
graph or the archive itself. Bounded batches, each once per request id; a lost reply is read,
never sent again on its own; a crash after acceptance waits for ``--finish``; a record naming
another assistant is refused; two clients sending the same batch at once store it once."""

import argparse
import json
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pymongo.errors import PyMongoError
from service_fixtures import free_port
from test_memory_workflow import _cli_options
from test_memory_workflow import memory_workflow as memory_workflow

from anamnema import transcript_client
from anamnema.archive_models import Record, Snapshot, digest
from anamnema.archive_mongo import MongoArchive
from anamnema.cli import main
from anamnema.graph_store import MemoryDenied
from anamnema.local_journal import LocalJournal
from anamnema.memory_client import MemoryClient, NoRecord, NotSent, Unresolved, Write
from anamnema.remote_cli import client_for
from anamnema.setup_config import SetupError
from anamnema.transcript_client import archive_records, archive_snapshot, record_body
from anamnema.transcript_jobs import RecordBody, owned_records

__all__ = ["memory_workflow"]


def isolated(options: list[str], tmp_path: Path) -> list[str]:
    """The client's settings with the graph and the archive moved to a port nothing listens
    on: after ``serve`` has started, only the service can reach the stores."""
    at = options.index("--config") + 1
    setup = json.loads(Path(options[at]).read_text(encoding="utf-8"))
    for name in ("graph", "archive"):
        setup["services"][name]["port"] = free_port()
    path = tmp_path / "client-config.json"
    path.write_text(json.dumps(setup), encoding="utf-8")
    return [*options[:at], str(path), *options[at + 1 :]]


def client(options: list[str]) -> MemoryClient:
    pairs = dict(zip(options[0::2], options[1::2], strict=True))
    return client_for(
        argparse.Namespace(
            instance=pairs["--instance"],
            service_config=Path(pairs["--service-config"]),
            config=Path(pairs["--config"]),
            archive_config=Path(pairs["--archive-config"]),
        )
    )


@pytest.fixture
def served(memory_workflow: Any, tmp_path: Path) -> tuple[str, MemoryClient, MongoArchive]:
    owner, _, engine, encoder, _, _, _, archive = memory_workflow
    options = _cli_options(owner, engine, encoder, archive, tmp_path, typed=True)
    return owner, client(isolated(options, tmp_path)), archive


def records(owner: str, count: int, session: str = "s-archive") -> list[Record]:
    return [
        Record(
            owner,
            "claude",
            session,
            "conversation",
            f"2026-01-01T00:00:{n:02d}Z",
            n + 1,
            {"type": "user", "message": {"role": "user", "content": f"line {n}"}},
        )
        for n in range(count)
    ]


def test_records_are_archived_in_bounded_batches_once(
    served: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, remote, archive = served
    journal = LocalJournal(tmp_path / "journal")
    sent = records(owner, 5)
    done = archive_records(remote, journal, sent, (2, False))
    assert done == {"batches": 3, "records": 5, "held": []}
    archive.verify(sent)
    writes: list[Write] = []
    original = remote.write

    def counted(
        self: MemoryClient, path: str, body: dict[str, Any], write: Write
    ) -> dict[str, Any]:
        writes.append(write)
        return original(path, body, write)

    monkeypatch.setattr(MemoryClient, "write", counted)
    assert archive_records(remote, journal, sent, (2, False))["held"] == []
    assert writes == []  # the journal knows every batch is done: nothing is sent again
    fresh = LocalJournal(tmp_path / "another-journal")
    assert archive_records(remote, fresh, sent, (2, False))["held"] == []
    assert len(writes) == 3  # sent again under the same ids, each replayed by the service


def test_a_record_over_the_bound_on_its_own_is_not_sent(served: Any, tmp_path: Path) -> None:
    owner, remote, _ = served
    huge = records(owner, 1)[0]
    oversized = Record(
        owner,
        "claude",
        "s-huge",
        "conversation",
        huge.timestamp,
        1,
        {"text": "x" * (remote.service.max_request_bytes + 1)},
    )
    with pytest.raises(NotSent, match="over the service's request bound on its own"):
        archive_records(remote, LocalJournal(tmp_path / "j"), [oversized], (2, False))


def test_a_record_naming_another_assistant_is_refused_and_nothing_archived(
    served: Any, tmp_path: Path
) -> None:
    """The client refuses mixed owners before sending; the service refuses a body that names
    another assistant before reserving anything, so its lookup finds no record."""
    owner, remote, archive = served
    mixed = [*records(owner, 1, "s-mixed"), *records("another-assistant", 1, "s-mixed")]
    with pytest.raises(NotSent, match="more than one assistant"):
        archive_records(remote, LocalJournal(tmp_path / "j"), mixed, (2, False))
    foreign = {"records": [record_body(mixed[1])]}
    path = remote.service.archive_records_path
    with pytest.raises(SetupError, match="403"):
        remote.write(path, foreign, Write("foreign1"))
    with pytest.raises(NoRecord):
        remote.write(path, foreign, Write("foreign1", resolve=True))
    with pytest.raises(SetupError):
        archive.verify(mixed[1:])


def test_a_lost_reply_is_read_not_sent_again(
    served: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, remote, archive = served
    sent = records(owner, 2, "s-lost")
    original = remote.write
    writes: list[Write] = []

    def lost(self: MemoryClient, path: str, body: dict[str, Any], write: Write) -> dict[str, Any]:
        writes.append(write)
        answer = original(path, body, write)
        if not write.resolve and len(writes) == 1:
            raise Unresolved("outcome unknown (answer lost)")
        return answer

    monkeypatch.setattr(MemoryClient, "write", lost)
    done = archive_records(remote, LocalJournal(tmp_path / "j"), sent, (2, False))
    assert done["held"] == []
    assert [w.resolve for w in writes] == [False, True]  # one send, then a lookup, no resend
    archive.verify(sent)


def test_a_crash_after_acceptance_waits_for_finish(
    served: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, remote, archive = served
    sent = records(owner, 2, "s-crash")
    journal = LocalJournal(tmp_path / "j")
    with monkeypatch.context() as patch:

        def dies(*_: Any) -> Any:
            raise SetupError("archive write failed (AutoReconnect); safe to rerun")

        patch.setattr(MongoArchive, "write", dies)
        held = archive_records(remote, journal, sent, (2, False))["held"]
    assert [h["held"] for h in held] == ["accepted"] and "--finish" in held[0]["next"]
    again = archive_records(remote, journal, sent, (2, False))["held"]
    assert [h["held"] for h in again] == ["accepted"]  # a plain rerun never forces it
    assert archive_records(remote, journal, sent, (2, True))["held"] == []
    archive.verify(sent)


def test_two_clients_sending_the_same_batch_at_once_store_it_once(
    served: Any, tmp_path: Path
) -> None:
    owner, remote, archive = served
    sent = records(owner, 2, "s-twins")
    answers: list[dict[str, Any]] = []

    def send(n: int) -> None:
        answers.append(archive_records(remote, LocalJournal(tmp_path / f"j{n}"), sent, (2, False)))

    threads = [threading.Thread(target=send, args=(n,)) for n in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    held = [h for answer in answers for h in answer["held"]]
    assert all(h["held"] == "accepted" for h in held)
    if held:
        assert archive_records(remote, LocalJournal(tmp_path / "j0"), sent, (2, True))["held"] == []
    archive.verify(sent)
    found = archive.database[archive.settings.collections["conversation"]].count_documents(
        {"session": "s-twins"}
    )
    assert found == 2


def test_the_service_takes_only_records_of_the_bearer() -> None:
    """Every record is checked against the authenticated instance before anything is reserved."""
    bodies = tuple(
        RecordBody(**record_body(r)) for r in [*records("me", 1), *records("someone-else", 1)]
    )
    assert [r.instance for r in owned_records("me", bodies[:1])] == ["me"]
    with pytest.raises(MemoryDenied, match="another assistant"):
        owned_records("me", bodies)


def test_a_batch_over_the_count_or_repeating_a_record_is_refused(served: Any) -> None:
    owner, remote, archive = served
    path = remote.service.archive_records_path
    over = {"records": [record_body(r) for r in records(owner, archive.settings.batch_size + 1)]}
    with pytest.raises(SetupError, match="422"):
        remote.write(path, over, Write("overcount1"))
    one = record_body(records(owner, 1)[0])
    with pytest.raises(SetupError, match="422"):
        remote.write(path, {"records": [one, one]}, Write("repeated1"))


def test_a_snapshot_is_completed_only_once_every_one_of_its_records_is_archived(
    served: Any, tmp_path: Path
) -> None:
    owner, remote, archive = served
    rows = records(owner, 3, session="s-complete")
    snapshot = Snapshot(tmp_path / "t.jsonl", "c" * 64, tuple(rows), 0, 0, False)
    receipts = archive.database[archive.settings.collections["receipt"]]
    journal = LocalJournal(tmp_path / "journal")
    done = archive_snapshot(remote, journal, snapshot, (2, False))
    assert done["held"] == [] and done["batches"] == 2
    kept = receipts.find_one({"_id": done["receipt"]})
    assert kept is not None and kept["records"] == 3 and kept["source_sha256"] == "c" * 64
    assert archive_snapshot(remote, journal, snapshot, (2, False))["receipt"] == done["receipt"]
    assert receipts.count_documents({"session": "s-complete"}) == 1
    # A record the archive does not hold cannot be staged, and a manifest with no staged parts
    # gets no receipt.
    extra = records(owner, 4, session="s-complete")[3]
    part = {
        "substrate": "claude",
        "session": "s-complete",
        "manifest": "d" * 64,
        "part": 0,
        "identities": [extra.identity],
    }
    with pytest.raises(SetupError, match="HTTP 422.*archive first"):
        remote.write(remote.service.archive_manifest_path, part, Write("part1"))
    claim = {
        "substrate": "claude",
        "session": "s-complete",
        "source_sha256": "d" * 64,
        "closed": False,
        "last_line": 4,
        "manifest": "d" * 64,
        "records": 4,
        "parts": 1,
    }
    with pytest.raises(SetupError, match="HTTP 422.*stage them first"):
        remote.write(remote.service.archive_complete_path, claim, Write("complete1"))
    assert receipts.count_documents({"session": "s-complete"}) == 1


def _many(owner: str, count: int, session: str) -> list[Record]:
    return [
        Record(
            owner,
            "claude",
            session,
            "conversation",
            f"2026-01-01T{n // 3600:02d}:{n // 60 % 60:02d}:{n % 60:02d}Z",
            n + 1,
            {"type": "user", "message": {"role": "user", "content": f"line {n}"}},
        )
        for n in range(count)
    ]


def _receipts(archive: MongoArchive, session: str) -> list[dict[str, Any]]:
    kept = archive.database[archive.settings.collections["receipt"]]
    return list(kept.find({"session": session}))


def test_a_pinned_selection_over_the_request_bound_completes_on_its_own_records(
    served: Any, tmp_path: Path
) -> None:
    owner, remote, archive = served
    remote = replace(remote, service=remote.service.model_copy(update={"max_request_bytes": 2048}))
    every = _many(owner, 90, "s-pinned")
    journal = LocalJournal(tmp_path / "journal")
    # The whole session is archived; the pinned selection is two records in three.
    assert archive_records(remote, journal, every, (40, False))["held"] == []
    chosen = [row for n, row in enumerate(every) if n % 3]
    flat = {"identities": [row.identity for row in chosen]}
    with pytest.raises(NotSent):
        remote.write(remote.service.archive_complete_path, flat, Write("flat1"))
    snapshot = Snapshot(tmp_path / "t.jsonl", "e" * 64, tuple(chosen), 0, 0, False)
    done = archive_snapshot(remote, journal, snapshot, (40, False))
    assert done["held"] == []
    (receipt,) = _receipts(archive, "s-pinned")
    assert receipt["_id"] == done["receipt"] and receipt["records"] == len(chosen)
    assert receipt["records_digest"] == digest([row.identity for row in chosen])
    staged = archive.database[archive.settings.collections["receipt"]].count_documents(
        {"manifest_part.session": "s-pinned"}
    )
    assert staged > 1


def test_a_completion_cut_short_is_resumed_with_no_early_or_second_receipt(
    served: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, remote, archive = served
    remote = replace(remote, service=remote.service.model_copy(update={"max_request_bytes": 2048}))
    rows = _many(owner, 60, "s-resume")
    snapshot = Snapshot(tmp_path / "t.jsonl", "f" * 64, tuple(rows), 0, 0, True)
    journal = LocalJournal(tmp_path / "journal")
    real = transcript_client.send_part
    calls = {"parts": 0}

    def cut(client: Any, route: Any, body: Any, request_id: str, finish: bool) -> Any:
        if route[0].endswith("archive-manifest"):
            calls["parts"] += 1
            if calls["parts"] == 2:
                raise Unresolved("fixture: the reply to the second part was lost")
        if route[0].endswith("archive-complete"):
            raise Unresolved("fixture: the completion reply was lost")
        return real(client, route, body, request_id, finish)

    with monkeypatch.context() as patch:
        patch.setattr(transcript_client, "send_part", cut)
        with pytest.raises(Unresolved, match="second part"):
            archive_snapshot(remote, journal, snapshot, (20, False))
        assert _receipts(archive, "s-resume") == []
        with pytest.raises(Unresolved, match="completion reply"):
            archive_snapshot(remote, journal, snapshot, (20, False))
        assert _receipts(archive, "s-resume") == []
    done = archive_snapshot(remote, journal, snapshot, (20, False))
    again = archive_snapshot(remote, journal, snapshot, (20, False))
    assert done["receipt"] == again["receipt"]
    (receipt,) = _receipts(archive, "s-resume")
    assert receipt["records"] == 60 and receipt["closed"] is True


def test_a_completion_needs_every_part_and_parts_that_rebuild_its_manifest(
    served: Any, tmp_path: Path
) -> None:
    owner, remote, archive = served
    rows = _many(owner, 4, "s-parts")
    assert archive_records(remote, LocalJournal(tmp_path / "j"), rows, (10, False))["held"] == []
    named = [row.identity for row in rows]
    session = {"substrate": "claude", "session": "s-parts"}

    def stage(manifest: str, part: int, ids: list[str], key: str) -> None:
        body = {**session, "manifest": manifest, "part": part, "identities": ids}
        remote.write(remote.service.archive_manifest_path, body, Write(key))

    def complete(manifest: str, counts: tuple[int, int], key: str) -> None:
        body = {
            **session,
            "source_sha256": "a" * 64,
            "closed": False,
            "last_line": 4,
            "manifest": manifest,
            "records": counts[0],
            "parts": counts[1],
        }
        remote.write(remote.service.archive_complete_path, body, Write(key))

    # Every record and the manifest are right, but a second part is claimed and never staged.
    manifest = digest(list(named[:2]))
    stage(manifest, 0, named[:2], "p0")
    with pytest.raises(SetupError, match="HTTP 422.*stage them first"):
        complete(manifest, (2, 2), "cmissing")
    # Parts staged under a manifest their records do not rebuild get no receipt.
    wrong = digest(list(reversed(named)))
    stage(wrong, 0, named, "w0")
    with pytest.raises(SetupError, match="HTTP 422.*stage them first"):
        complete(wrong, (4, 1), "cwrong")
    assert _receipts(archive, "s-parts") == []


def test_an_import_is_archived_and_completed_through_the_service_alone(
    memory_workflow: Any, tmp_path: Path, capsys: Any
) -> None:
    owner, _, engine, encoder, _, _, _, archive = memory_workflow
    options = isolated(
        _cli_options(owner, engine, encoder, archive, tmp_path, typed=True), tmp_path
    )
    pairs = dict(zip(options[0::2], options[1::2], strict=True))
    source = tmp_path / "session.jsonl"
    row = {"type": "user", "uuid": "u1", "timestamp": "2026-01-01T10:00:00Z", "message": "x"}
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")
    original = source.read_bytes()
    command = ["import", "--file", str(source), "--instance", owner, "--session", "s-import"]
    command += ["--closed", "--apply", "--journal-dir", str(tmp_path / "journal")]
    for name in ("--config", "--archive-config", "--service-config"):
        command += [name, pairs[name]]
    reports = []
    for _ in range(2):
        assert main(command) == 0
        reports.append(json.loads(capsys.readouterr().out))
    assert reports[0]["status"] == "complete" and reports[0]["receipt"] == reports[1]["receipt"]
    assert source.read_bytes() == original
    assert [kept["records"] for kept in _receipts(archive, "s-import")] == [2]


def test_a_part_the_service_holds_stops_the_completion_there(
    served: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, remote, archive = served
    rows = _many(owner, 4, "s-held-part")
    journal = LocalJournal(tmp_path / "journal")
    assert archive_records(remote, journal, rows, (40, False))["held"] == []
    real = transcript_client.send_part

    def held(client: Any, route: Any, body: Any, request_id: str, finish: bool) -> Any:
        if route[0] == client.service.archive_manifest_path:
            return {"held": request_id, "reason": "fixture: outcome unknown"}
        return real(client, route, body, request_id, finish)

    monkeypatch.setattr(transcript_client, "send_part", held)
    snapshot = Snapshot(tmp_path / "t.jsonl", "f" * 64, tuple(rows), 0, 0, False)
    done = archive_snapshot(remote, journal, snapshot, (40, False))
    assert done["held"] and "receipt" not in done
    assert _receipts(archive, "s-held-part") == []  # no completion before every part is kept


def test_an_identity_too_large_for_any_request_is_never_sent(served: Any) -> None:
    _, remote, _ = served
    tiny = replace(remote, service=remote.service.model_copy(update={"max_request_bytes": 64}))
    with pytest.raises(NotSent, match="does not fit one request"):
        transcript_client.manifest_parts(tiny, {"session": "s"}, ["x" * 200], 10)


def test_a_part_with_a_repeated_record_is_refused(served: Any, tmp_path: Path) -> None:
    owner, remote, _ = served
    rows = _many(owner, 2, "s-repeat-part")
    assert archive_records(remote, LocalJournal(tmp_path / "j"), rows, (40, False))["held"] == []
    body = {
        "substrate": "claude",
        "session": "s-repeat-part",
        "manifest": "a" * 64,
        "part": 0,
        "identities": [rows[0].identity, rows[0].identity],
    }
    with pytest.raises(SetupError, match="HTTP 422"):
        remote.write(remote.service.archive_manifest_path, body, Write("repeatpart1"))


class Broken:
    """A database whose every collection fails as an unreachable archive would."""

    write_concern = SimpleNamespace(acknowledged=True)

    def __getitem__(self, _name: str) -> Any:
        raise PyMongoError("fixture: archive unreachable")


def test_the_manifest_store_refuses_a_changed_part_and_reports_an_outage(served: Any) -> None:
    owner, _, archive = served
    part: dict[str, Any] = {"instance": owner, "session": "s-store", "manifest": "b" * 64}
    archive.stage_part({**part, "part": 0}, ["r1"], 1)
    archive.stage_part({**part, "part": 0}, ["r1"], 1)  # the same part again changes nothing
    with pytest.raises(SetupError, match="a different manifest part"):
        archive.stage_part({**part, "part": 0}, ["r2"], 1)
    assert [kept["identities"] for kept in archive.staged_parts(part, 2)] == [["r1"]]
    down = MongoArchive(cast(Any, Broken()), archive.settings)
    with pytest.raises(SetupError, match="manifest part failed"):
        down.stage_part({**part, "part": 1}, ["r1"], 1)
    with pytest.raises(SetupError, match="archive read failed"):
        down.staged_parts(part, 1)
    with pytest.raises(SetupError, match="archive read failed"):
        down.named_lines(owner, ("claude", "s-store"), ("r1",))


def test_a_record_whose_line_is_not_a_number_is_not_named(served: Any, tmp_path: Path) -> None:
    owner, remote, archive = served
    rows = _many(owner, 1, "s-odd-line")
    assert archive_records(remote, LocalJournal(tmp_path / "j"), rows, (40, False))["held"] == []
    for collection in archive.settings.collections.values():
        archive.database[collection].update_many(
            {"_id": rows[0].identity}, {"$set": {"source_line": "one"}}
        )
    assert archive.named_lines(owner, ("claude", "s-odd-line"), (rows[0].identity,)) == {}
