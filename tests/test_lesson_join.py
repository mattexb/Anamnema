"""A new note joining an existing lesson keeps that lesson's own routes: a kept route may cite
only evidence the exact pinned lesson already holds, checked again under the commit's lock.
Unrelated, foreign and stale evidence is refused with nothing written, and a new lesson stays
strict. Real archive, graph and writer; the model is the fixture model."""

import json
from typing import Any

import pytest
from extraction_fixtures import completion
from test_memory_workflow import memory_workflow as memory_workflow

from anamnema.extraction_config import extraction_config
from anamnema.graph_store import MemoryConflict
from anamnema.lesson_builder import LessonBuilder
from anamnema.lesson_graph import LessonGraph
from anamnema.lesson_policy import lesson_policy
from anamnema.lesson_writer import LessonWriter
from anamnema.llama_provider import LlamaProvider
from anamnema.setup_config import Endpoint

__all__ = ["memory_workflow"]

CONTENT = {
    "mechanism": "Guessing loses the original decision.",
    "concepts": [],
    "severity": "normal",
    "status": "reviewed",
    "conflict": "",
}


def route(condition: str, notes: list[str]) -> dict[str, Any]:
    return {
        "condition": condition,
        "correction": "Read the source",
        "notes": notes,
        "exception": False,
    }


def reply(model: Any, label: str, routes: list[dict[str, Any]]) -> None:
    body = {
        "lessons": {
            label: {
                "statement": "Verify retention against the source.",
                "routes": routes,
                **CONTENT,
            }
        },
        "notes": {
            "n1": [{"lesson": label, "evidence": "ruling", "event": "ev1", "event_reason": ""}]
        },
    }
    model.chat_replies.append(completion(json.dumps(body)))


@pytest.fixture
def joined(memory_workflow: Any, model_service: Any) -> Any:
    """Three notes loaded from one source record, and a lesson built from the first."""
    instance, original, engine, _, loader, window, parts, _ = memory_workflow
    assert loader.window(window, parts, "fixture-run")["inserted"] == 3
    label = engine.store.settings.note_label
    rows = engine.store.read(
        f"MATCH (n:{label} {{instance:$instance}}) RETURN n.note_id AS id ORDER BY id",
        instance=instance,
    )
    first, second, third = (str(row["id"]) for row in rows)
    policy = lesson_policy()
    model_service.context = policy.answer_tokens + model_service.token_count
    provider = LlamaProvider(
        Endpoint(host="127.0.0.1", port=model_service.port),
        extraction_config(),
        model_service.model_file,
    )
    builder = LessonBuilder(
        LessonGraph(engine.store), LessonWriter(provider, policy), engine.encoder, engine.sources
    )
    reply(model_service, "L1", [route("Before the first case", ["n1"])])
    lesson = builder.build(instance, (first,))["lessons"][0]["lesson"]
    return instance, original, engine, model_service, builder, lesson, (first, second, third)


pytestmark = pytest.mark.parametrize("memory_workflow", ["unloaded-three"], indirect=True)


def test_a_join_keeps_the_old_route_and_its_source_and_adds_the_new_episode(joined: Any) -> None:
    instance, original, _, model, builder, lesson, (first, second, _) = joined
    reply(
        model,
        "E1",
        [route("Before the first case", [first]), route("Before the second case", ["n1"])],
    )
    result = builder.build(instance, (second,))
    assert [w["lesson"] for w in result["lessons"]] == [lesson]
    after = builder.graph.get(instance, lesson)
    assert after["version"] == 2
    assert sorted(e["note"] for e in after["episodes"]) == sorted([first, second])
    assert all(e["records"] == [original.identity] for e in after["episodes"])
    assert [r["notes"] for r in after["routes"]] == [[first], [second]]
    assert builder.graph.pending(instance, (first, second)) == ()


@pytest.mark.parametrize("cited", ["third", "foreign"])
def test_a_join_citing_evidence_the_lesson_does_not_hold_is_refused_and_writes_nothing(
    joined: Any, cited: str
) -> None:
    instance, _, _, model, builder, lesson, (_, second, third) = joined
    note = third if cited == "third" else "f" * 64
    before = builder.graph.get(instance, lesson)
    reply(model, "E1", [route("Elsewhere", [note]), route("Before the second case", ["n1"])])
    result = builder.build(instance, (second,))
    assert result["lessons"] == [] and result["judge_again"] == [second]
    assert result["problems"] == ["E1: lesson route cites unknown or unrelated evidence"]
    after = builder.graph.get(instance, lesson)
    assert (after["version"], after["revision"], after["routes"], after["episodes"]) == (
        before["version"],
        before["revision"],
        before["routes"],
        before["episodes"],
    )
    assert builder.graph.pending(instance, (second,)) == (second,)


def test_a_new_lesson_may_not_cite_any_stored_evidence(joined: Any) -> None:
    instance, _, _, model, builder, _, (first, second, _) = joined
    reply(
        model,
        "L1",
        [route("Before the first case", [first]), route("Before the second case", ["n1"])],
    )
    result = builder.build(instance, (second,))
    assert result["lessons"] == [] and result["judge_again"] == [second]


def test_kept_evidence_gone_from_the_lesson_before_the_commit_is_refused_without_a_write(
    joined: Any,
) -> None:
    instance, _, engine, model, builder, lesson, (first, second, _) = joined
    reply(
        model,
        "E1",
        [route("Before the first case", [first]), route("Before the second case", ["n1"])],
    )
    draft = builder.draft_build(instance, (second,))
    assert draft["judgement"]["lessons"][0]["lesson"]["kept"] == [first]
    label = engine.store.settings.lesson_label
    # The stored episodes change under the same revision: only the kept check can see it.
    engine.store.write(
        lambda tx: tx.run(
            f"MATCH (l:{label} {{lesson_id:$id, instance:$instance}}) SET l.episodes = []",
            id=lesson,
            instance=instance,
        )
    )
    before = builder.graph.get(instance, lesson, current=False)
    with pytest.raises(MemoryConflict, match="kept route cites evidence"):
        builder.commit(instance, draft)
    after = builder.graph.get(instance, lesson, current=False)
    assert (after["version"], after["revision"], after["routes"]) == (
        before["version"],
        before["revision"],
        before["routes"],
    )
    assert builder.graph.pending(instance, (second,)) == (second,)
