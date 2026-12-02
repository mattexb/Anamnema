"""Snapshot archive policy and read-back: each way a stored snapshot can fail to match."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from test_snapshot_sync import snapshots as snapshots

from anamnema.setup_config import SetupError
from anamnema.snapshot_archive import (
    MongoSnapshots,
    SnapshotArchivePolicy,
    snapshot_archive_policy,
)

WRITTEN = "2023-11-14T22:13:20+00:00"


def _document(snapshots: MongoSnapshots, text: str = "Snapshot body.", **changes: Any) -> Any:
    return {**snapshots.document("example", "session-one", text, WRITTEN), **changes}


def test_a_collection_name_must_be_a_plain_identifier(tmp_path: Path) -> None:
    values = snapshot_archive_policy().model_dump(mode="json")
    with pytest.raises(ValidationError, match="invalid snapshot collection name"):
        SnapshotArchivePolicy.model_validate({**values, "collection": "snapshots; drop"})
    with pytest.raises(SetupError, match=r"invalid snapshot archive policy \(FileNotFoundError\)"):
        snapshot_archive_policy(tmp_path / "absent.json")
    wrong = tmp_path / "wrong.json"
    wrong.write_text('{"collection": "bad name"}', encoding="utf-8")
    with pytest.raises(SetupError, match=r"invalid snapshot archive policy \(ValidationError\)"):
        snapshot_archive_policy(wrong)


def test_a_snapshot_with_fields_that_cannot_be_compared_is_malformed(
    snapshots: MongoSnapshots,
) -> None:
    document = _document(snapshots)
    assert snapshots.keep(document) is True
    with pytest.raises(SetupError, match="malformed fields"):
        snapshots.verify({**document, "instance": float("nan")}, False)


def test_a_stored_hash_that_does_not_match_its_text_is_refused(snapshots: MongoSnapshots) -> None:
    document = _document(snapshots, sha256="0" * 64)
    snapshots.keep(document)
    with pytest.raises(SetupError, match="read-back hash differs"):
        snapshots.verify(document, True)


@pytest.mark.parametrize("stamp", ["not a time", 12345, None])
def test_a_stored_time_that_is_not_a_time_is_refused(snapshots: MongoSnapshots, stamp: Any) -> None:
    document = _document(snapshots, written_at=stamp)
    snapshots.keep(document)
    with pytest.raises(SetupError, match="archive timestamp is invalid"):
        snapshots.verify(document, True)


def test_a_stored_time_without_a_zone_is_refused(snapshots: MongoSnapshots) -> None:
    document = _document(snapshots, written_at="2023-11-14T22:13:20")
    snapshots.keep(document)
    with pytest.raises(SetupError, match="archive timestamp differs"):
        snapshots.verify(document, False)


def test_a_new_snapshot_must_be_read_back_with_the_time_it_was_written(
    snapshots: MongoSnapshots,
) -> None:
    document = _document(snapshots)
    snapshots.keep(document)
    snapshots.verify(document, True)
    other = {**document, "written_at": "2023-11-14T23:13:20+00:00"}
    with pytest.raises(SetupError, match="archive timestamp differs"):
        snapshots.verify(other, True)
    snapshots.verify(other, False)
