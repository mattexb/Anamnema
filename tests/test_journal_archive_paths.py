"""The local submission journal and the archive's session read, where they refuse."""

import os
from pathlib import Path
from typing import Any

import pytest
from pymongo.errors import AutoReconnect
from test_memory_workflow import memory_workflow as memory_workflow

from anamnema.archive_mongo import MongoArchive
from anamnema.local_journal import LocalJournal
from anamnema.setup_config import SetupError

__all__ = ["memory_workflow"]


def _entry(journal: LocalJournal) -> Path:
    journal.update("me", ["scope"], lambda entry: {**entry, "kept": 1})
    (path,) = journal.root.glob("*/*.json")
    return path


@pytest.mark.parametrize(("text", "why"), [("{broken", "cannot be read"), ("[1]", "not an object")])
def test_a_journal_entry_that_is_not_an_object_is_refused(
    tmp_path: Path, text: str, why: str
) -> None:
    journal = LocalJournal(tmp_path)
    _entry(journal).write_text(text, encoding="utf-8")
    with pytest.raises(SetupError, match=why):
        journal.update("me", ["scope"], dict)


def test_a_failed_write_leaves_no_temporary_file_and_the_old_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    journal = LocalJournal(tmp_path)
    path = _entry(journal)

    def refused(*_: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", refused)
    with pytest.raises(OSError, match="disk full"):
        journal.update("me", ["scope"], lambda entry: {**entry, "kept": 2})
    assert [p.name for p in path.parent.iterdir() if p.suffix == ".tmp"] == []
    assert '"kept": 1' in path.read_text(encoding="utf-8")


def test_a_session_over_its_bound_or_an_unreadable_archive_is_refused(
    memory_workflow: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance, record, *_, archive = memory_workflow
    session = (record.substrate, record.session)
    assert archive.session_records(instance, session, 100)
    with pytest.raises(SetupError, match="over 0 records"):
        archive.session_records(instance, session, 0)

    def down(*_: Any, **__: Any) -> Any:
        raise AutoReconnect("fixture outage")

    monkeypatch.setattr(type(archive.database["conversations"]), "find", down)
    with pytest.raises(SetupError, match="archive session read failed"):
        archive.session_records(instance, session, 100)
    assert isinstance(archive, MongoArchive)
