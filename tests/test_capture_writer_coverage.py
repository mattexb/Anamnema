"""Capture writer: refused wiring, repeated marks and a store that keeps nothing."""

import pytest
from test_marked_capture import prepared
from test_memory_workflow import memory_workflow as memory_workflow

from anamnema.capture_writer import CaptureWriter
from anamnema.graph_store import GraphStore
from anamnema.search_services import CPUEncoder, LocalJSON, load_search_services
from anamnema.setup_config import Endpoint, SetupError


class ForgetfulStore(GraphStore):
    """A graph that accepts every write and keeps none of it."""

    def put(self, instance, notes):
        return 0


def test_an_encoder_of_another_size_than_the_graph_is_refused(memory_workflow):
    _, engine, server, _, marks, writer = prepared(memory_workflow)
    wider = load_search_services().model_copy(update={"dimensions": 9})
    encoder = CPUEncoder(
        LocalJSON(
            Endpoint(host="127.0.0.1", port=server.server.server_port),
            wider,
            "fixture-search-token",
            wider.timeout_seconds,
        )
    )
    with pytest.raises(SetupError, match="dimensions differ"):
        CaptureWriter(engine.store, engine.sources, encoder, writer.policy, writer.speech)
    assert marks


def test_a_text_bound_wider_than_the_graph_bound_is_refused(memory_workflow):
    _, engine, _, _, _, writer = prepared(memory_workflow)
    narrow = engine.store.settings.model_copy(update={"max_note_characters": 10})
    narrow_store = GraphStore(engine.store.driver, narrow)
    with pytest.raises(SetupError, match="text bound exceeds graph bound"):
        CaptureWriter(
            narrow_store,
            engine.sources,
            engine.encoder,
            writer.policy,
            writer.speech,
        )


def test_the_same_mark_twice_is_refused_before_anything_is_written(memory_workflow):
    instance, engine, server, _, marks, writer = prepared(memory_workflow)
    calls = len(server.calls)
    with pytest.raises(SetupError, match="repeat or exceed"):
        writer.apply(instance, (marks[0], marks[0]))
    assert len(server.calls) == calls
    assert not engine.store.known(instance, marks[0].id)


def test_a_note_the_store_did_not_keep_is_counted_as_not_materialized(memory_workflow):
    instance, engine, _, _, marks, writer = prepared(memory_workflow)
    forgetful = ForgetfulStore(engine.store.driver, engine.store.settings)
    lossy = CaptureWriter(forgetful, engine.sources, engine.encoder, writer.policy, writer.speech)
    result = lossy.apply(instance, marks)
    assert result["inserted"] == 0
    assert result["not_materialized"] == len(marks)
    assert result["note_ids"] == []
    assert not engine.store.known(instance, marks[0].id)
