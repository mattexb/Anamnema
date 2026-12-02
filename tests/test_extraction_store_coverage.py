"""Extraction store: acknowledged writes, tampered saved notes and a failing database."""

import uuid
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pymongo import MongoClient
from pymongo.database import Database
from pymongo.errors import OperationFailure
from pymongo.write_concern import WriteConcern
from test_notes_response import chunk, sample

from anamnema.extraction_config import extraction_config
from anamnema.extraction_store import ExtractionStore
from anamnema.notes_policy import notes_policy
from anamnema.notes_response import validate_response
from anamnema.setup_config import SetupError
from anamnema.speech_policy import speech_policy

CONFIG = extraction_config()
NOTES = notes_policy()
SPEECH = speech_policy()


def selector() -> dict[str, Any]:
    return {"_id": "selector-" + uuid.uuid4().hex, "instance": "fixture", "chunk": 0}


@pytest.fixture
def database(disposable_mongo: Any) -> Database[dict[str, Any]]:
    _, client = disposable_mongo
    return client["extract_" + uuid.uuid4().hex]


def saved(database: Database[dict[str, Any]]) -> tuple[ExtractionStore, dict[str, Any]]:
    store = ExtractionStore(database, CONFIG, NOTES, SPEECH)
    chosen = selector()
    answer = validate_response(sample("fact"), NOTES, SPEECH)
    assert store.save(chosen, chunk(), answer, "attempt-1") is True
    return store, chosen


def test_writes_must_be_acknowledged(disposable_mongo: Any) -> None:
    _, client = disposable_mongo
    unacknowledged = cast(MongoClient[dict[str, Any]], client).get_database(
        "extract_" + uuid.uuid4().hex, write_concern=WriteConcern(w=0)
    )
    with pytest.raises(SetupError, match="acknowledged writes"):
        ExtractionStore(unacknowledged, CONFIG, NOTES, SPEECH)


def test_saved_notes_of_another_input_are_never_reused(database: Database[dict[str, Any]]) -> None:
    store, chosen = saved(database)
    database[CONFIG.chunks_collection].update_one({"_id": chosen["_id"]}, {"$set": {"chunk": 7}})
    foreign_chunk = chunk()
    with pytest.raises(SetupError, match="ownership/input differs"):
        store.load(chosen, foreign_chunk)


def test_a_saved_answer_that_is_not_text_is_refused(database: Database[dict[str, Any]]) -> None:
    store, chosen = saved(database)
    database[CONFIG.chunks_collection].update_one({"_id": chosen["_id"]}, {"$set": {"answer": 5}})
    non_text_chunk = chunk()
    with pytest.raises(SetupError, match="answer is missing or invalid"):
        store.load(chosen, non_text_chunk)


def test_a_saved_answer_with_a_wrong_digest_is_corrupt(database: Database[dict[str, Any]]) -> None:
    store, chosen = saved(database)
    database[CONFIG.chunks_collection].update_one(
        {"_id": chosen["_id"]}, {"$set": {"answer_sha256": "0" * 64}}
    )
    bad_digest_chunk = chunk()
    with pytest.raises(SetupError, match="answer is corrupt"):
        store.load(chosen, bad_digest_chunk)


def test_saved_notes_whose_source_references_changed_are_refused(
    database: Database[dict[str, Any]],
) -> None:
    store, chosen = saved(database)
    database[CONFIG.chunks_collection].update_one({"_id": chosen["_id"]}, {"$set": {"notes": []}})
    changed_source_chunk = chunk()
    with pytest.raises(SetupError, match="source references differ"):
        store.load(chosen, changed_source_chunk)


class Collection:
    """A collection whose answers a test chose."""

    def __init__(self, found: Any = None, error: Exception | None = None) -> None:
        self.found, self.error = found, error

    def find_one(self, query: dict[str, Any]) -> Any:
        if self.error is not None:
            raise self.error
        return self.found

    def replace_one(self, query: dict[str, Any], document: dict[str, Any], upsert: bool) -> None:
        if self.error is not None:
            raise self.error


class Remote:
    """A database whose one collection is fixed; acknowledged like a real one."""

    def __init__(self, collection: Collection) -> None:
        self.collection = collection
        self.write_concern = SimpleNamespace(acknowledged=True)

    def __getitem__(self, name: str) -> Collection:
        return self.collection


def store_on(collection: Collection) -> ExtractionStore:
    database = cast(Database[dict[str, Any]], Remote(collection))
    return ExtractionStore(database, CONFIG, NOTES, SPEECH)


def test_a_failed_lookup_is_a_setup_error_naming_only_the_type() -> None:
    store = store_on(Collection(error=OperationFailure("secret server detail")))
    lookup_selector = selector()
    lookup_chunk = chunk()
    with pytest.raises(SetupError, match=r"lookup failed \(OperationFailure\)") as error:
        store.load(lookup_selector, lookup_chunk)
    assert "secret server detail" not in str(error.value)


def test_saved_notes_holding_values_that_are_not_json_are_refused() -> None:
    chosen = {"_id": "s1", "payload": 1}
    store = store_on(Collection(found={"_id": "s1", "payload": object()}))
    non_json_chunk = chunk()
    with pytest.raises(SetupError, match="invalid JSON values"):
        store.load(chosen, non_json_chunk)


def test_an_attempt_record_that_reads_back_differently_is_refused() -> None:
    store = store_on(Collection(found={"_id": "a1", "state": "running"}))
    with pytest.raises(SetupError, match="attempt read-back differs"):
        store.attempt({"_id": "a1", "state": "success"})


def test_a_failed_attempt_write_is_a_setup_error() -> None:
    store = store_on(Collection(error=OperationFailure("detail")))
    with pytest.raises(
        SetupError, match=r"recording extraction attempt failed \(OperationFailure\)"
    ):
        store.attempt({"_id": "a1", "state": "success"})
