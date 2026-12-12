"""Snapshot pairing: bounds, damaged archive rows, a concurrent change and a driver outage."""

from typing import Any

import pytest
from bson import BSON
from pymongo.errors import OperationFailure
from snapshot_driver import ServedSnapshots
from test_continuity import continuity as continuity
from test_snapshot_pairing import summary
from test_snapshot_sync import queued, sync_for
from test_snapshot_sync import snapshots as snapshots

from anamnema.setup_config import SetupError
from anamnema.snapshot_archive import MongoSnapshots
from anamnema.snapshot_pairing import SnapshotPairing, when

SESSION = "session-one"


def _pairing(core: Any, archive: MongoSnapshots) -> SnapshotPairing:
    return SnapshotPairing(archive, core.config.instance)


def _pending(core: Any, archive: MongoSnapshots) -> SnapshotPairing:
    """A snapshot waiting in the archive with no summary to pair it yet."""
    queued(core)
    assert sync_for(core).apply(archive)["pairs"]["pending"] == 1
    return _pairing(core, archive)


def test_only_a_timezone_aware_iso_string_is_a_time() -> None:
    assert when(None) is None
    assert when(1700000000) is None
    assert when("yesterday") is None
    assert when("2023-11-14T22:20:00") is None
    assert when("2023-11-14T22:20:00Z") is not None


def test_a_summary_set_too_large_for_the_byte_bound_is_not_paired(
    continuity: Any, snapshots: MongoSnapshots
) -> None:
    pairing = _pending(continuity, snapshots)
    summary(snapshots, continuity, "2023-11-14T22:20:00Z")
    stored = snapshots.archive.database[snapshots.policy.collection].find_one({})
    tight = snapshots.policy.model_copy(update={"max_pair_bytes": len(BSON.encode(stored)) + 10})
    target = _pairing(continuity, ServedSnapshots(snapshots.archive, tight))
    with pytest.raises(SetupError, match="summary pairing bytes exceed"):
        target.run(SESSION)
    assert pairing.run(SESSION)["paired"] == 1


@pytest.mark.parametrize("line", [0, "3"])
def test_a_summary_with_an_invalid_source_line_is_not_paired(
    continuity: Any, snapshots: MongoSnapshots, line: Any
) -> None:
    pairing = _pending(continuity, snapshots)
    row = summary(snapshots, continuity, "2023-11-14T22:20:00Z")
    collection = snapshots.archive.database[snapshots.archive.settings.collections["summary"]]
    collection.update_one({"_id": row.identity}, {"$set": {"source_line": line}})
    with pytest.raises(SetupError, match="source line is invalid"):
        pairing.run(SESSION)


def test_a_summary_row_missing_its_timestamp_cannot_be_verified(
    continuity: Any, snapshots: MongoSnapshots
) -> None:
    pairing = _pending(continuity, snapshots)
    row = summary(snapshots, continuity, "2023-11-14T22:20:00Z")
    collection = snapshots.archive.database[snapshots.archive.settings.collections["summary"]]
    collection.update_one({"_id": row.identity}, {"$unset": {"timestamp": ""}})
    with pytest.raises(SetupError, match="cannot be verified; pairs unchanged"):
        pairing.run(SESSION)


def test_more_waiting_snapshots_than_one_batch_are_reported_and_left_for_later(
    continuity: Any, snapshots: MongoSnapshots
) -> None:
    queued(continuity, "First state")
    queued(continuity, "Second state")
    sync_for(continuity).apply(snapshots)
    small = snapshots.policy.model_copy(update={"pair_batch_size": 1})
    report = _pairing(continuity, ServedSnapshots(snapshots.archive, small)).run(SESSION)
    assert report["more"] is True
    assert report["pending"] == 1


def test_a_stored_snapshot_with_an_invalid_time_or_text_is_not_paired(
    continuity: Any, snapshots: MongoSnapshots
) -> None:
    pairing = _pending(continuity, snapshots)
    collection = snapshots.archive.database[snapshots.policy.collection]
    collection.update_one({}, {"$set": {"written_at": "garbage"}})
    with pytest.raises(SetupError, match="archive timestamp is invalid"):
        pairing.run(SESSION)
    collection.update_one({}, {"$set": {"text": 5}})
    with pytest.raises(SetupError, match="text/time is invalid"):
        pairing.run(SESSION)


def test_a_snapshot_settled_by_another_run_meanwhile_is_counted_not_overwritten(
    continuity: Any, snapshots: MongoSnapshots, monkeypatch: pytest.MonkeyPatch
) -> None:
    pairing = _pending(continuity, snapshots)
    row = summary(snapshots, continuity, "2023-11-14T22:20:00Z")
    collection = snapshots.archive.database[snapshots.policy.collection]
    verify = snapshots.verify

    def settled_elsewhere(*args: Any) -> None:
        verify(*args)
        collection.update_one({}, {"$set": {"pair_status": "ambiguous"}})

    monkeypatch.setattr(snapshots, "verify", settled_elsewhere)
    report = pairing.run(SESSION)
    assert report["concurrent"] == 1
    assert report["paired"] == 0
    stored = collection.find_one({})
    assert stored["pair_status"] == "ambiguous"
    assert "summary_id" not in stored
    assert row.identity not in str(stored)


def test_a_driver_outage_is_a_retryable_error_without_its_details(
    continuity: Any, snapshots: MongoSnapshots, monkeypatch: pytest.MonkeyPatch
) -> None:
    pairing = _pending(continuity, snapshots)

    def outage(*_args: Any) -> None:
        raise OperationFailure("synthetic-secret-never-print")

    monkeypatch.setattr(snapshots, "verify", outage)
    with pytest.raises(SetupError, match=r"snapshot pairing failed \(OperationFailure\)") as seen:
        pairing.run(SESSION)
    assert "synthetic-secret" not in str(seen.value)


def test_a_snapshot_time_that_slips_past_verification_is_still_not_paired(
    continuity: Any, snapshots: MongoSnapshots, monkeypatch: pytest.MonkeyPatch
) -> None:
    pairing = _pending(continuity, snapshots)
    summary(snapshots, continuity, "2023-11-14T22:20:00Z")
    collection = snapshots.archive.database[snapshots.policy.collection]
    collection.update_one({}, {"$set": {"written_at": "2023-11-14T22:10:00"}})
    # Verification normally refuses a time without a zone first; the pairing step keeps its own
    # guard for the day that check changes.
    monkeypatch.setattr(snapshots, "verify", lambda *_args: None)
    with pytest.raises(SetupError, match="written time is invalid; pair unchanged"):
        pairing.run(SESSION)
