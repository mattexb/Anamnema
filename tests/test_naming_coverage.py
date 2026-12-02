"""Naming: builder bounds, uncited context, an over-long note and the command's refusals."""

import argparse
import json

import pytest
from test_memory_workflow import _cli_options
from test_memory_workflow import memory_workflow as memory_workflow
from test_naming_workflow import answer
from test_naming_workflow import naming_workflow as naming_workflow

from anamnema.cli import main
from anamnema.graph_store import GraphStore
from anamnema.ingest_config import archive_settings
from anamnema.memory_sources import SourceLookup
from anamnema.naming_builder import NamingBuilder
from anamnema.naming_cli import run_naming, sample_ids
from anamnema.naming_writer import NamingWriter
from anamnema.search_services import CPUEncoder, LocalJSON, load_search_services
from anamnema.setup_config import Endpoint, SetupError, load_config


class UncitedLookup(SourceLookup):
    """A lookup whose opened note shows words, none of them cited."""

    def open_note(self, store, instance, identity, include_raw=False):
        return {
            "context": {"status": "available"},
            "rows": [{"speaker": "someone", "text": "uncited words", "cited": False}],
        }


def test_a_batch_larger_than_the_graph_bound_is_refused(naming_workflow):
    _, _, engine, _, _, builder = naming_workflow
    wide = builder.writer.policy.model_copy(update={"batch": engine.store.settings.max_items + 1})
    writer = NamingWriter(builder.writer.provider, wide)
    with pytest.raises(SetupError, match="batch exceeds configured graph bounds"):
        NamingBuilder(engine.store, writer, engine.encoder, engine.sources)


def test_an_encoder_of_another_size_than_the_graph_is_refused(memory_workflow, naming_workflow):
    _, _, engine, _, _, builder = naming_workflow
    server = memory_workflow[3]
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
        NamingBuilder(engine.store, builder.writer, encoder, engine.sources)


@pytest.mark.parametrize("instance,apply", [("", False), ("owner", 1)])
def test_naming_needs_an_owner_and_a_real_boolean_mode(naming_workflow, instance, apply):
    *_, builder = naming_workflow
    with pytest.raises(SetupError, match="owner and an explicit boolean apply mode"):
        builder.build(instance, (), apply=apply)


def test_a_repeated_identity_is_refused_before_any_note_is_read(naming_workflow):
    owner, _, _, identity, model, builder = naming_workflow
    calls = len(model.calls)
    with pytest.raises(SetupError, match="repeats an identity"):
        builder.build(owner, (identity, identity))
    assert len(model.calls) == calls


def test_context_without_a_cited_row_never_reaches_the_model(memory_workflow, naming_workflow):
    owner, _, engine, identity, model, builder = naming_workflow
    shown = engine.sources
    uncited = UncitedLookup(
        shown.archive, shown.maximum_records, shown.maximum_bytes, shown.display
    )
    narrow = NamingBuilder(engine.store, builder.writer, engine.encoder, uncited)
    calls = len(model.calls)
    result = narrow.build(owner, (identity,), apply=True)
    assert result["stored"] == 0
    assert "no cited source rows" in result["calls"][0]["problems"][0]
    assert len(model.calls) == calls


def test_a_note_longer_than_the_graph_limit_is_a_problem_not_a_model_call(naming_workflow):
    owner, _, engine, identity, model, builder = naming_workflow
    small = engine.store.settings.model_copy(update={"max_note_characters": 5})
    narrow = NamingBuilder(
        GraphStore(engine.store.driver, small), builder.writer, engine.encoder, engine.sources
    )
    calls = len(model.calls)
    result = narrow.build(owner, (identity,), apply=True)
    assert result["stored"] == 0
    assert "text exceeds configured graph limit" in result["calls"][0]["problems"][0]
    assert len(model.calls) == calls


def shared_options(memory_workflow, model_service, tmp_path):
    owner, _, engine, encoder, _, _, _, archive = memory_workflow
    return _cli_options(owner, engine, encoder, archive, tmp_path, model_service.port)


def test_apply_without_a_model_file_is_refused(memory_workflow, model_service, tmp_path, capsys):
    shared = shared_options(memory_workflow, model_service, tmp_path)
    assert main(["name-notes", "--pending", "--apply", *shared]) == 2
    assert "requires --model-file" in capsys.readouterr().err


def test_the_naming_run_itself_refuses_a_missing_model_file(memory_workflow, model_service):
    _, _, engine, *_ = memory_workflow
    args = argparse.Namespace(model_file=None, instance="owner")
    loaded_config = load_config()
    naming_settings = archive_settings()
    with pytest.raises(SetupError, match="naming apply requires --model-file"):
        run_naming(args, loaded_config, naming_settings, engine.store, engine.encoder, None)
    assert model_service.requests == []


def test_a_sample_that_is_not_positive_is_refused(memory_workflow, model_service, tmp_path, capsys):
    shared = shared_options(memory_workflow, model_service, tmp_path)
    arguments = ["name-notes", "--pending", "--apply", "--sample", "0"]
    arguments += ["--model-file", str(model_service.model_file), *shared]
    assert main(arguments) == 2
    assert "--sample must be positive" in capsys.readouterr().err


def test_a_seeded_sample_of_the_pending_notes_is_named(
    memory_workflow, model_service, tmp_path, capsys
):
    shared = shared_options(memory_workflow, model_service, tmp_path)
    answer(model_service)
    arguments = ["name-notes", "--pending", "--apply", "--sample", "5", "--seed", "3"]
    arguments += ["--model-file", str(model_service.model_file), *shared]
    assert main(arguments) == 0
    assert json.loads(capsys.readouterr().out)["stored"] == 1


def test_the_same_seed_draws_the_same_notes() -> None:
    ids = [f"note-{index}" for index in range(20)]
    first, second = sample_ids(ids, 5, 7), sample_ids(ids, 5, 7)
    assert first == second
    assert len(sample_ids(ids, 50, 7)) == 20
