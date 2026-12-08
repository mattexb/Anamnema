"""Restoring owned records and the receipt: bounds, wrong kinds, driver outages and damage."""

import uuid
from pathlib import Path
from typing import Any

import pytest
from pymongo.errors import OperationFailure

from anamnema.archive_codec import encode_record
from anamnema.archive_models import Record, Snapshot
from anamnema.archive_mongo import MongoArchive
from anamnema.ingest_config import archive_settings
from anamnema.setup_config import SetupError

STAMP = "2026-01-01T10:00:00Z"


def _archive(disposable_mongo: Any) -> MongoArchive:
    return MongoArchive(disposable_mongo[1]["test_" + uuid.uuid4().hex], archive_settings())


def _row(text: str, kind: str = "conversation", line: int = 1) -> Record:
    source: Any = {"type": "user", "timestamp": STAMP, "message": text}
    return Record("aurum", "claude", "session-one", kind, STAMP, line, source)


def _stored(archive: MongoArchive, *rows: Record) -> None:
    archive.write(list(rows))
    archive.verify(list(rows))


def test_a_restore_names_between_one_and_a_batch_of_distinct_records(
    disposable_mongo: Any,
) -> None:
    archive = _archive(disposable_mongo)
    row = _row("Retention is fourteen days.")
    _stored(archive, row)
    for identities in ((), (row.identity, row.identity)):
        with pytest.raises(SetupError, match="exceeds configured count or repeats an id"):
            archive.restore("aurum", "conversation", identities)
    too_many = tuple(str(n) for n in range(archive.settings.batch_size + 1))
    with pytest.raises(SetupError, match="exceeds configured count or repeats an id"):
        archive.restore("aurum", "conversation", too_many)
    with pytest.raises(SetupError, match="record kind is unavailable"):
        archive.restore("aurum", "diary", (row.identity,))  # a kind the archive has no store for
    assert archive.restore("aurum", "conversation", (row.identity,)) == (row,)


def test_records_together_over_the_byte_bound_are_not_restored(disposable_mongo: Any) -> None:
    archive = _archive(disposable_mongo)
    first, second = _row("First fixture record.", line=1), _row("Second fixture record.", line=2)
    _stored(archive, first, second)
    size = len(str(first.source))
    archive.settings = archive.settings.model_copy(update={"max_file_bytes": size + 10})
    with pytest.raises(SetupError, match="exceeds configured byte bound"):
        archive.restore("aurum", "conversation", (first.identity, second.identity))
    assert archive.restore("aurum", "conversation", (first.identity,)) == (first,)


def test_a_record_stored_under_another_kind_is_not_restored(disposable_mongo: Any) -> None:
    archive = _archive(disposable_mongo)
    summary = _row("A summary.", kind="summary")
    archive.database[archive.settings.collections["conversation"]].insert_one(
        encode_record(summary, archive.settings)
    )
    with pytest.raises(SetupError, match="ownership/kind differs"):
        archive.restore("aurum", "conversation", (summary.identity,))


def test_a_record_of_another_assistant_is_not_found(disposable_mongo: Any) -> None:
    archive = _archive(disposable_mongo)
    row = _row("Retention is fourteen days.")
    _stored(archive, row)
    with pytest.raises(SetupError, match="incomplete or belongs to another assistant"):
        archive.restore("someone-else", "conversation", (row.identity,))


class FailedDatabase:
    """A store that refuses every call, with a message that must never be repeated."""

    def __getitem__(self, name: str) -> FailedDatabase:
        return self

    def find(self, *args: Any, **kwargs: Any) -> Any:
        raise OperationFailure("synthetic-secret-never-print")


def test_a_driver_outage_during_a_restore_is_redacted(disposable_mongo: Any) -> None:
    archive = _archive(disposable_mongo)
    archive.database = FailedDatabase()
    with pytest.raises(SetupError, match=r"restore failed \(OperationFailure\)") as seen:
        archive.restore("aurum", "conversation", ("any",))
    assert "synthetic-secret" not in str(seen.value)


def _snapshot(*rows: Record) -> Snapshot:
    return Snapshot(Path("synthetic.jsonl"), "synthetic", tuple(rows), 0, 0, True)


def test_no_records_leave_no_receipt_and_a_damaged_receipt_is_not_trusted(
    disposable_mongo: Any,
) -> None:
    archive = _archive(disposable_mongo)
    receipts = archive.database[archive.settings.collections["receipt"]]
    archive.complete(_snapshot(), [])
    assert receipts.count_documents({}) == 0
    row = _row("Retention is fourteen days.")
    snapshot = _snapshot(row)
    archive.complete(snapshot, [row])
    stored = receipts.find_one({})
    assert stored is not None
    archive.complete(snapshot, [row])
    assert receipts.count_documents({}) == 1
    receipts.update_one({"_id": stored["_id"]}, {"$set": {"records": 99}})
    with pytest.raises(SetupError, match="receipt read-back differs"):
        archive.complete(snapshot, [row])
