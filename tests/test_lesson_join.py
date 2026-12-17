"""A new note joining an existing lesson keeps that lesson's own routes: a kept route may cite
only evidence the exact pinned lesson already holds, checked again under the commit's lock.
Unrelated, foreign and stale evidence is refused with nothing written, and a new lesson stays
strict. Real archive, graph and writer; the model is the fixture model."""

import json
from typing import Any

import pytest
from extraction_fixtures import completion
from test_lesson_job_pins import edit_note
from test_memory_workflow import memory_workflow as memory_workflow
from test_model_jobs import lesson_build_command

from anamnema.extraction_config import extraction_config
from anamnema.finishing import lesson_notes, overdue_unplaced
from anamnema.graph_store import MemoryConflict
from anamnema.lesson_builder import LessonBuilder
from anamnema.lesson_graph import LessonGraph
from anamnema.lesson_policy import lesson_policy
from anamnema.lesson_writer import LessonWriter
from anamnema.llama_provider import LlamaProvider
from anamnema.memory_models import RewordRequest
from anamnema.model_jobs import LessonBuildCommand
from anamnema.service_http import Delivery
from anamnema.setup_config import Endpoint, SetupError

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


def test_repeated_bad_routes_stop_without_placement_and_can_be_rejudged(joined: Any) -> None:
    instance, _, engine, model, builder, lesson, (_, second, third) = joined
    store = engine.store
    kinds = (store.note(instance, second)["kind"],)
    request = LessonBuildCommand(notes=(second,))
    limit = builder.writer.policy.refusal_limit
    assert limit == 3
    assert second in lesson_notes(store, instance, kinds, 10)
    for attempt in range(1, limit + 1):
        reply(model, "E1", [route("Unrelated", [third])])
        delivery = Delivery(f"refusal{attempt}", False)
        result = lesson_build_command(store, builder, instance, request, delivery)
        assert result["lessons"] == [] and result["unresolved"] == []
        assert result["problems"] == ["E1: lesson route cites unknown or unrelated evidence"]
        assert result["judge_again"] == ([second] if attempt < limit else [])
        assert result["refused"] == ([] if attempt < limit else [second])
        assert "refused_tokens" not in result
        replay = lesson_build_command(store, builder, instance, request, delivery)
        assert replay == {**result, "replayed": True}
        assert store.note(instance, second)["lesson_refusals"] == attempt
    assert store.note(instance, second)["lesson_state"] == "refused"
    assert second not in lesson_notes(store, instance, kinds, 10)
    assert second not in overdue_unplaced(store, instance, kinds, 0)
    assert builder.graph.get(instance, lesson)["version"] == 1
    assert builder.build(instance, (second,))["already_judged"] == [second]
    reply(model, "E1", [route("Verified", ["n1"])])
    assert builder.build(instance, (second,), rejudge=True)["lessons"][0]["lesson"] == lesson
    after = store.note(instance, second)
    assert after["lesson_state"] == "episode" and "lesson_refusals" not in after


def test_only_completed_refusals_of_unchanged_sources_count(joined: Any) -> None:
    instance, _, engine, model, builder, _, (_, second, third) = joined
    model.chat_replies.append(completion(json.dumps({"lessons": {}, "notes": {}})))
    assert builder.build(instance, (second,))["judge_again"] == [second]
    assert "lesson_refusals" not in engine.store.note(instance, second)
    reply(model, "E1", [route("Unrelated", [third])])
    draft = builder.draft_build(instance, (second,))
    builder.commit(instance, builder.owed_again(draft, 1))
    assert "lesson_refusals" not in engine.store.note(instance, second)
    builder.commit(instance, builder.merge_pages([draft, draft]))
    assert engine.store.note(instance, second)["lesson_refusals"] == 1
    edit_note(engine, instance, second)
    with pytest.raises(MemoryConflict, match="evidence changed"):
        builder.commit(instance, draft)
    reply(model, "E1", [route("Unrelated", [third])])
    builder.build(instance, (second,))
    assert engine.store.note(instance, second)["lesson_refusals"] == 1


def test_one_refusal_does_not_discard_a_valid_decision_in_the_batch(joined: Any) -> None:
    instance, _, engine, model, builder, _, (_, second, third) = joined
    body = {
        "lessons": {"E1": {"statement": "Rule", "routes": [route("Bad", ["n2"])], **CONTENT}},
        "notes": {
            "n1": [{"lesson": "E1", "evidence": "ruling", "event": "ev1", "event_reason": ""}],
            "n2": [],
        },
    }
    model.chat_replies.append(completion(json.dumps(body)))
    result = builder.build(instance, (second, third))
    assert result["unresolved"] == [third] and result["judge_again"] == [second]
    assert engine.store.note(instance, third)["lesson_state"] == "unresolved"
    assert engine.store.note(instance, second)["lesson_refusals"] == 1


def test_reword_reopens_only_the_refused_note(joined: Any) -> None:
    instance, _, engine, model, builder, _, (first, second, third) = joined
    builder.writer.policy = builder.writer.policy.model_copy(update={"refusal_limit": 1})
    reply(model, "E1", [route("Unrelated", [third])])
    assert builder.build(instance, (second,))["refused"] == [second]
    for note in (first, second):
        engine.reword(
            instance,
            RewordRequest(
                note=note, text="A corrected formulation.", reason="Clarify.", by=instance
            ),
        )
    assert builder.graph.pending(instance, (first, second)) == (second,)
    assert "lesson_refusals" not in engine.store.note(instance, second)


def test_refusals_share_the_batch_bound_with_other_decisions(joined: Any, monkeypatch: Any) -> None:
    instance, _, engine, _, builder, _, (_, second, third) = joined
    settings = engine.store.settings.model_copy(update={"max_items": 1})
    monkeypatch.setattr(engine.store, "settings", settings)
    with pytest.raises(SetupError, match="item bounds"):
        builder.graph.write_with_refusals(instance, None, {second: "a", third: "b"}, "test", 1)
    assert "lesson_refusals" not in engine.store.note(instance, second)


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
