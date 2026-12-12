"""The extractor in this process: failed chunks, the window-end retry and slow model calls."""

from typing import Any

import pytest
from extraction_fixtures import completion
from test_extraction import SESSION, components, imported
from test_extraction import memory_workflow as memory_workflow
from test_extraction import workflow as workflow

from anamnema.extractor import Extractor, SlowChunk
from anamnema.setup_config import SetupError


def test_chunks_that_fail_twice_are_reported_with_their_reason(workflow: Any) -> None:
    imported(workflow)
    provider, store, prepared = components(workflow)
    workflow["model"].overrides["/v1/chat/completions"] = completion('{"concepts":[]}')
    extractor = Extractor(provider, store)
    with pytest.raises(SetupError, match="extraction has 2 failed chunks") as caught:
        extractor.run(prepared)
    assert extractor.attempt_id in str(caught.value)
    assert "notes schema" in str(caught.value)
    assert len(extractor.model_failures) == 4
    assert len(extractor.unresolved) == 2
    assert [row["retry"] for row in extractor.model_failures if isinstance(row, dict)] == [
        False,
        False,
        True,
        True,
    ]
    attempt = workflow["db"].extraction_attempts.find_one({"_id": extractor.attempt_id})
    assert attempt["state"] == "failed"
    assert attempt["failed_chunks"] == 2


def test_a_chunk_that_fails_once_succeeds_at_the_window_end(workflow: Any) -> None:
    imported(workflow)
    provider, store, prepared = components(workflow)
    workflow["model"].chat_replies.append(completion('{"concepts":[]}'))
    extractor = Extractor(provider, store)
    report = extractor.run(prepared)
    assert report["model_calls"] == 3
    assert report["created_chunks"] == 2
    assert [row["retry"] for row in extractor.model_failures if isinstance(row, dict)] == [False]
    assert extractor.unresolved == []


def test_a_slow_call_that_succeeded_is_kept_and_then_stops_the_run(workflow: Any) -> None:
    imported(workflow)
    provider, store, prepared = components(workflow)
    store.config = store.config.model_copy(update={"slow_chunk_seconds": 0.001})
    workflow["model"].chat_delay = 0.05
    extractor = Extractor(provider, store)
    with pytest.raises(SlowChunk, match="slow-call limit"):
        extractor.run(prepared)
    assert workflow["db"].notes_chunks.count_documents(SESSION) == 1
    attempt = workflow["db"].extraction_attempts.find_one({"_id": extractor.attempt_id})
    assert attempt["error_category"] == "SlowChunk"


def test_a_slow_call_that_failed_stops_the_run_instead_of_retrying(workflow: Any) -> None:
    imported(workflow)
    provider, store, prepared = components(workflow)
    store.config = store.config.model_copy(update={"slow_chunk_seconds": 0.001})
    workflow["model"].chat_delay = 0.05
    workflow["model"].overrides["/v1/chat/completions"] = completion('{"concepts":[]}')
    slow_extractor = Extractor(provider, store)
    with pytest.raises(SlowChunk, match="slow-call limit"):
        slow_extractor.run(prepared)
    assert len(workflow["model"].calls) == 1
    assert workflow["db"].notes_chunks.count_documents(SESSION) == 0


def test_notes_removed_by_someone_else_before_they_are_counted_are_refused(
    workflow: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    imported(workflow)
    provider, store, prepared = components(workflow)
    save = store.save

    def save_then_lose(*args: Any) -> bool:
        written = save(*args)
        workflow["db"].notes_chunks.delete_many({})
        return written

    monkeypatch.setattr(store, "save", save_then_lose)
    losing_extractor = Extractor(provider, store)
    with pytest.raises(SetupError, match="notes disappeared before progress could be counted"):
        losing_extractor.run(prepared)
    assert workflow["db"].notes_chunks.count_documents(SESSION) == 0
