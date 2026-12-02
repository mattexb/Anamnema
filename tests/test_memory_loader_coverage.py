"""The loader's refusals at construction and when a saved extraction is not what it must be."""

from types import SimpleNamespace
from typing import Any

import pytest
from test_memory_workflow import memory_workflow as memory_workflow

from anamnema.extraction_store import ExtractionStore
from anamnema.memory_loader import MemoryLoader
from anamnema.setup_config import SetupError


def test_a_merger_on_another_store_is_refused(memory_workflow: Any) -> None:
    _, _, _, _, loader, _, _, _ = memory_workflow
    foreign = SimpleNamespace(store=object())
    with pytest.raises(SetupError, match="same owned graph store"):
        MemoryLoader(loader.store, loader.sources, loader.extraction, loader.encoder, foreign)


def test_an_encoder_of_another_dimension_is_refused(memory_workflow: Any) -> None:
    _, _, _, _, loader, _, _, _ = memory_workflow
    other = SimpleNamespace(policy=SimpleNamespace(dimensions=loader.store.settings.dimensions + 1))
    with pytest.raises(SetupError, match="graph and encoder dimensions differ"):
        MemoryLoader(loader.store, loader.sources, loader.extraction, other)


def test_window_references_cannot_live_in_an_extraction_collection(memory_workflow: Any) -> None:
    _, _, _, _, loader, _, _, archive = memory_workflow
    shared = loader.sources.windows.policy.windows_collection
    config = loader.extraction.config.model_copy(update={"chunks_collection": shared})
    extraction = ExtractionStore(
        archive.database, config, loader.extraction.notes, loader.extraction.speech
    )
    with pytest.raises(SetupError, match="must not share an extraction collection"):
        MemoryLoader(loader.store, loader.sources, extraction, loader.encoder)


@pytest.mark.parametrize("memory_workflow", ["unloaded-three"], indirect=True)
def test_a_window_whose_extraction_was_not_finished_is_not_loaded(memory_workflow: Any) -> None:
    _, _, _, _, loader, window, parts, _ = memory_workflow
    with pytest.raises(SetupError, match="missing extraction chunk"):
        loader.window(window, parts, "a-run-that-never-extracted")


@pytest.mark.parametrize("memory_workflow", ["unloaded-three"], indirect=True)
def test_a_saved_note_that_breaks_the_graph_contract_is_refused(
    memory_workflow: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, engine, _, loader, window, parts, _ = memory_workflow
    monkeypatch.setattr(loader.extraction, "load", lambda _selector, _chunk: {"notes": [{"x": 1}]})
    with pytest.raises(SetupError, match="violates the graph input contract"):
        loader.window(window, parts, "fixture-run")
    assert not engine.store.read(
        f"MATCH (n:{engine.store.settings.note_label}) WHERE n.instance = $i RETURN n",
        i=window.boundary.instance,
    )


def _with_said_at(loader: Any, said_at: str | None) -> Any:
    load = loader.extraction.load

    def changed(selector: Any, chunk: Any) -> dict[str, Any] | None:
        document = load(selector, chunk)
        assert document is not None
        return {**document, "notes": [{**note, "said_at": said_at} for note in document["notes"]]}

    return changed


@pytest.mark.parametrize("memory_workflow", ["unloaded-three"], indirect=True)
def test_a_note_without_a_source_time_is_kept_undated(
    memory_workflow: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance, _, engine, _, loader, window, parts, _ = memory_workflow
    monkeypatch.setattr(loader.extraction, "load", _with_said_at(loader, None))
    assert loader.window(window, parts, "fixture-run")["inserted"] == 3
    rows = engine.store.read(
        f"MATCH (n:{engine.store.settings.note_label} {{instance: $i}}) RETURN n.said_at AS said",
        i=instance,
    )
    assert len(rows) == 3
    assert all(row["said"] is None for row in rows)


@pytest.mark.parametrize("memory_workflow", ["unloaded-three"], indirect=True)
def test_a_saved_note_with_an_unreadable_time_is_refused(
    memory_workflow: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, _, _, loader, window, parts, _ = memory_workflow
    monkeypatch.setattr(loader.extraction, "load", _with_said_at(loader, "last tuesday"))
    with pytest.raises(SetupError, match="saved note source time is invalid"):
        loader.window(window, parts, "fixture-run")
