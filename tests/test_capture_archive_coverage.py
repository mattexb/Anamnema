"""Capture failure archive refusals: policy, overlap, unavailable store, size bound, replays."""

import uuid
from typing import Any

import pytest
from pydantic import ValidationError
from pymongo import MongoClient
from test_capture_archive import archive as archive
from test_capture_archive import failed
from test_capture_queue import queue as queue

from anamnema.archive_mongo import MongoArchive
from anamnema.capture_archive import (
    CaptureArchivePolicy,
    FailedCapture,
    MongoCaptureFailures,
    archive_capture_failure,
    capture_archive_policy,
)
from anamnema.ingest_config import archive_settings
from anamnema.setup_config import SetupError


def test_a_collection_name_must_be_a_plain_identifier() -> None:
    for name in ("1failures", "capture-failures", "capture failures", "$cmd"):
        with pytest.raises(ValidationError, match="invalid capture failure collection name"):
            CaptureArchivePolicy(collection=name)


def test_a_policy_file_that_is_missing_or_invalid_is_refused(tmp_path: Any) -> None:
    with pytest.raises(SetupError, match="cannot be read or validated"):
        capture_archive_policy(tmp_path / "absent.json")
    invalid = tmp_path / "policy.json"
    invalid.write_text('{"collection": "1bad"}', encoding="utf-8")
    with pytest.raises(SetupError, match="cannot be read or validated"):
        capture_archive_policy(invalid)
    valid = tmp_path / "valid.json"
    valid.write_text('{"collection": "capture_failures_two"}', encoding="utf-8")
    assert capture_archive_policy(valid).collection == "capture_failures_two"


def test_the_failure_collection_cannot_be_a_native_archive_collection(
    disposable_mongo: Any,
) -> None:
    archive = MongoArchive(disposable_mongo[1]["test_" + uuid.uuid4().hex], archive_settings())
    native = archive.settings.collections["conversation"]
    native_policy = CaptureArchivePolicy(collection=native)
    with pytest.raises(SetupError, match="overlaps a native archive collection"):
        MongoCaptureFailures(archive, native_policy)


def unavailable(disposable_mongo: Any) -> MongoCaptureFailures:
    host, port = disposable_mongo[1].address
    client: MongoClient[dict[str, Any]] = MongoClient(
        f"mongodb://{host}:{port}", directConnection=True, serverSelectionTimeoutMS=200
    )
    archive = MongoArchive(client["test_" + uuid.uuid4().hex], archive_settings())
    client.close()
    return MongoCaptureFailures(archive, capture_archive_policy())


def test_an_archive_that_cannot_be_reached_cannot_be_indexed_or_written(
    disposable_mongo: Any, queue: Any
) -> None:
    store = unavailable(disposable_mongo)
    with pytest.raises(SetupError, match="capture archive index failed"):
        store.ensure_schema()
    request = failed(queue)
    document = FailedCapture(instance="fixture", job=request, reason="Keep exact input")
    with pytest.raises(SetupError, match="capture archive write failed"):
        store.keep(document)


def test_an_unknown_job_is_not_archived(archive: Any) -> None:
    assert archive.get("fixture", "a" * 32) is None


def test_a_stored_document_over_the_size_bound_is_refused_on_read(archive: Any, queue: Any) -> None:
    request = failed(queue)
    document = FailedCapture(instance="fixture", job=request, reason="Keep exact input")
    archive.keep(document)
    tight = archive.archive.settings.model_copy(update={"max_document_bytes": 50})
    bounded = MongoCaptureFailures(MongoArchive(archive.archive.database, tight), archive.policy)
    with pytest.raises(SetupError, match="document exceeds configured bound"):
        bounded.get("fixture", request.id)


def test_a_second_reason_for_the_same_failure_does_not_replace_the_first(
    archive: Any, queue: Any
) -> None:
    request = failed(queue)
    archive.keep(FailedCapture(instance="fixture", job=request, reason="First reason"))
    second_failure = FailedCapture(instance="fixture", job=request, reason="Another reason")
    with pytest.raises(SetupError, match="read-back differs"):
        archive.keep(second_failure)
    kept = archive.get("fixture", request.id)
    assert kept is not None
    assert kept.reason == "First reason"


def test_a_request_that_is_neither_failed_nor_archived_is_refused(archive: Any, queue: Any) -> None:
    with pytest.raises(SetupError, match="must name a terminal request or its archived copy"):
        archive_capture_failure(queue, archive, "b" * 32, "Nothing to keep")
