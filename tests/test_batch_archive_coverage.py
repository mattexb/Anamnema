"""Archive stage: recovery after payload retirement, mismatched stores and bad counters."""

import uuid

import pytest
from test_batch_archive import archived as archived
from test_batch_prepare import inputs as inputs
from test_batch_prepare import window as window

from anamnema import batch_archive
from anamnema.archive_mongo import MongoArchive
from anamnema.batch_archive import ArchiveWindow
from anamnema.ingest_config import archive_settings
from anamnema.setup_config import SetupError
from anamnema.source_policy import source_policy
from anamnema.window_store import WindowStore


def test_windows_must_come_from_the_same_archive(inputs, window, disposable_mongo):
    _, client = disposable_mongo
    settings = archive_settings()
    first = MongoArchive(client["batch_" + uuid.uuid4().hex], settings)
    second = MongoArchive(client["batch_" + uuid.uuid4().hex], settings)
    path = inputs.save(window)
    windowstore = WindowStore(second, source_policy())
    with pytest.raises(SetupError, match="same archive"):
        ArchiveWindow(inputs, "fixture", path.parent.name, first, windowstore)


def test_a_retired_payload_is_recovered_from_the_archive_without_new_inserts(archived):
    operation, _ = archived
    first = operation.archive_input()
    assert first["recovered_from_archive"] is False
    assert operation.inputs.remove_payload("fixture", operation.identity)
    again = operation.archive_input()
    assert again["recovered_from_archive"] is True
    assert again["inserted"] == 0
    assert again["records"] == first["records"] == again["already_present"]


def test_progress_counters_that_are_not_integers_are_refused(archived, monkeypatch):
    operation, _ = archived
    real = batch_archive.import_snapshot

    def textual(snapshot, archive):
        report = real(snapshot, archive)
        return {**report, "inserted": str(report["inserted"])}

    monkeypatch.setattr(batch_archive, "import_snapshot", textual)
    with pytest.raises(SetupError, match="invalid verified progress counters"):
        operation.archive_input()


def test_a_reference_filed_under_another_session_than_its_boundary_is_refused(archived):
    operation, _ = archived
    operation.archive_input()
    references = operation.archive.database[operation.windows.policy.windows_collection]
    references.update_many({}, {"$set": {"session": "another-session"}})
    operation.manifest = operation.manifest.model_copy(update={"session": "another-session"})
    with pytest.raises(SetupError, match="scope or order differs"):
        operation.load()
