"""Single refusals and early returns the larger tests do not reach: an empty set of texts to
hold, a compose-only briefing builder asked for files, a card rebuild without a card model, a
receipt read while its request is only accepted, a merge whose lesson or note is gone, and the
local road of link-entities."""

import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_memory_cli_coverage import run, workflow_options
from test_memory_workflow import memory_workflow as memory_workflow

from anamnema import lesson_merge
from anamnema.briefing_builder import BriefBuilder
from anamnema.concept_link_graph import ConceptLinkGraph
from anamnema.entity_link_graph import EntityLinkGraph
from anamnema.entity_link_policy import entity_link_policy
from anamnema.graph_store import GraphStore, MemoryConflict, MemoryDenied
from anamnema.model_jobs import ModelJob, model_command
from anamnema.receipts import kept
from anamnema.service_http import Delivery
from anamnema.setup_config import SetupError, StrictModel

__all__ = ["memory_workflow"]


def test_nothing_to_hold_reads_nothing(graph: GraphStore) -> None:
    assert EntityLinkGraph(graph, entity_link_policy()).holding("me", {}) == set()
    assert ConceptLinkGraph(graph).holding("me", {}) == set()


def test_a_compose_only_briefing_builder_has_no_files() -> None:
    builder = BriefBuilder(None, None, None, None, None, None)  # pyright: ignore[reportArgumentType]
    with pytest.raises(SetupError, match="composes only"):
        builder._files()  # pyright: ignore[reportPrivateUsage]


class Ask(StrictModel):
    word: str


def test_a_receipt_read_while_its_request_is_only_accepted_is_refused(graph: GraphStore) -> None:
    owner = "remaining-" + uuid.uuid4().hex

    def dies(*_: Any) -> Any:
        raise RuntimeError("accepted, then the service died before the model ran")

    job = ModelJob("m", lambda: {}, dies, lambda *_: {})
    with pytest.raises(RuntimeError):
        model_command(graph, owner, Ask(word="a"), Delivery("held1", False), lambda: job)
    with pytest.raises(MemoryConflict, match="accepted and not yet stored"):
        kept(graph, owner, "held1", "Ask")


@pytest.mark.parametrize("gone", ["lesson", "retired", "note"])
def test_a_merge_whose_lesson_or_note_is_gone_is_no_longer_judged(
    monkeypatch: pytest.MonkeyPatch, gone: str
) -> None:
    def get(self: Any, instance: str, identity: str, *, current: bool = True) -> Any:
        if gone == "lesson":
            raise MemoryDenied("absent")
        return {"status": "retired" if gone == "retired" else "active", "revision": 1}

    def note(instance: str, identity: str) -> Any:
        raise MemoryDenied("absent")

    monkeypatch.setattr(lesson_merge.LessonGraph, "get", get)
    ready = SimpleNamespace(held={"l1": 1}, judgement=SimpleNamespace(source_tokens={"n1": "t"}))
    store = SimpleNamespace(note=note)
    assert lesson_merge.still_judged(store, "me", ready) is False  # pyright: ignore[reportArgumentType]


def test_link_entities_with_a_local_model_file_is_refused_before_any_store(
    memory_workflow: Any, tmp_path: Path, capsys: Any
) -> None:
    given = workflow_options(memory_workflow, tmp_path)
    keep = ("--instance", "--config", "--archive-config", "--memory-config")
    options = [x for n in keep for x in (n, given[given.index(n) + 1])]
    model = tmp_path / "absent.gguf"
    for mode in ((), ("--apply",)):
        code, _, error = run(["link-entities", "--model-file", str(model), *mode, *options], capsys)
        assert code == 2 and "--model-file cannot travel" in error
