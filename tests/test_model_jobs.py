"""Card and lesson builds on the service's own model, run once per request id: a client with no
model, a crash around the saved output and the commit, a source edit during inference, and two
finishes at once."""

import argparse
from typing import Any

import pytest
from service_fixtures import graph_commands
from test_card_workflow import card_answer, linked_card
from test_lesson_workflow import answer, lesson_workflow
from test_memory_workflow import memory_workflow as memory_workflow

from anamnema.archive_models import digest
from anamnema.card_builder import CardBuilder
from anamnema.graph_store import MemoryConflict
from anamnema.model_jobs import (
    CardBuildCommand,
    LessonBuildCommand,
    card_job,
    lesson_job,
    model_command,
)
from anamnema.receipts import RequestInProgress
from anamnema.remote_cli import run_remote, through_service
from anamnema.service_http import Delivery

__all__ = ["lesson_workflow", "linked_card", "memory_workflow"]


def build(command: str, instance: str, **fields: Any) -> argparse.Namespace:
    base: dict[str, Any] = {"request_id": None, "finish": False}
    if command == "build-cards":
        base.update(entity="example", card_model_file=None, page=1)
    else:
        base.update(lesson=None, lesson_notes=None, rejudge=False, lesson_model_file=None)
    return argparse.Namespace(command=command, instance=instance, **{**base, **fields})


def lesson_build_command(
    store: Any, builder: Any, instance: str, request: LessonBuildCommand, delivery: Delivery
) -> dict[str, Any]:
    return model_command(
        store, instance, request, delivery, lambda: lesson_job(builder, instance, request)
    )


def lines(engine: Any, instance: str) -> list[str]:
    return [line["text"] for line in engine.card_graph.card(instance, "example")["statements"]]


def bump(engine: Any, instance: str) -> None:
    """A source edit: the entity's revision moves, as a new link or correction moves it."""
    key = engine.card_graph.key(instance, "example")
    label = engine.store.settings.entity_label
    engine.store.write(
        lambda tx: tx.run(f"MATCH (e:{label} {{id:$key}}) SET e.revision = e.revision + 1", key=key)
    )


def card(engine: Any, instance: str, request_id: str, **delivery: bool) -> dict[str, Any]:
    return model_command(
        engine.store,
        instance,
        CardBuildCommand(name="example"),
        Delivery(request_id, delivery.get("resolve", False), delivery.get("finish", False)),
        lambda: card_job(engine.cards, instance, "example"),
    )


def test_a_client_with_no_model_rebuilds_a_card_on_the_service_once(linked_card: Any) -> None:
    instance, _, engine, _, _, model = linked_card
    args = build("build-cards", instance)
    assert through_service(args)
    client = graph_commands(engine.store, instance, builders=(engine.cards, None))
    card_answer(model, "Retention is ten days.")
    calls = len(model.calls)
    done = run_remote(args, client)
    assert done["statements"] == 1 and lines(engine, instance) == ["Retention is ten days."]
    assert len(model.calls) == calls + 1
    card_answer(model, "Retention is twelve days.")
    first = card(engine, instance, "card1")
    assert card(engine, instance, "card1") == {**first, "replayed": True}
    assert card(engine, instance, "card1", resolve=True)["state"] == "stored"
    assert len(model.calls) == calls + 2


def test_a_crash_after_the_output_is_saved_commits_it_on_finish_without_the_model(
    linked_card: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance, _, engine, _, _, model = linked_card
    card_answer(model, "Retention is ten days.")
    with monkeypatch.context() as patch:

        def crash(*_: object) -> dict[str, Any]:
            raise RuntimeError("the service died after saving the output")

        patch.setattr(CardBuilder, "rebuild", crash)
        with pytest.raises(RuntimeError):
            card(engine, instance, "card2")
    looked = card(engine, instance, "card2", resolve=True)
    assert looked == {"state": "accepted", "parts_saved": 1, "parts": 1, "result": None}
    assert lines(engine, instance) == ["Retention is seven days."]
    with pytest.raises(RequestInProgress, match="--finish"):
        card(engine, instance, "card2")
    calls = len(model.calls)
    done = card(engine, instance, "card2", finish=True)
    assert len(model.calls) == calls and done["statements"] == 1
    assert lines(engine, instance) == ["Retention is ten days."]
    assert card(engine, instance, "card2", finish=True)["replayed"] is True


def test_a_crash_before_the_output_is_saved_calls_the_model_again_on_finish(
    linked_card: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance, _, engine, _, _, model = linked_card
    with monkeypatch.context() as patch:

        def crash(*_: object) -> dict[str, Any]:
            raise RuntimeError("the service died during inference")

        patch.setattr(CardBuilder, "draft", crash)
        with pytest.raises(RuntimeError):
            card(engine, instance, "card3")
    looked = card(engine, instance, "card3", resolve=True)
    assert looked == {"state": "accepted", "parts_saved": 0, "parts": 1, "result": None}
    card_answer(model, "Retention is ten days.")
    calls = len(model.calls)
    card(engine, instance, "card3", finish=True)
    assert len(model.calls) == calls + 1
    assert lines(engine, instance) == ["Retention is ten days."]


def test_a_source_edit_during_inference_is_refused_and_overwrites_nothing(
    linked_card: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance, _, engine, _, _, model = linked_card
    card_answer(model, "Retention is ten days.")
    write = engine.cards.writer.write

    def edited_meanwhile(*given: Any) -> Any:
        answer_ = write(*given)
        bump(engine, instance)
        return answer_

    monkeypatch.setattr(engine.cards.writer, "write", edited_meanwhile)
    with pytest.raises(MemoryConflict, match="changed"):
        card(engine, instance, "card4")
    entity = engine.card_graph.entity(instance, "example")
    assert entity["card_built_revision"] != entity["revision"]
    assert card(engine, instance, "card4", resolve=True)["state"] == "accepted"
    with pytest.raises(MemoryConflict, match="changed"):
        card(engine, instance, "card4", finish=True)
    # Edited before the model runs: refused at the draft, before any model call.
    bump(engine, instance)
    calls = len(model.calls)
    with pytest.raises(MemoryConflict):
        card(engine, instance, "card4", finish=True)
    assert len(model.calls) == calls


def test_two_finishes_at_once_commit_once_and_fence_the_earlier(
    linked_card: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance, _, engine, _, _, model = linked_card
    with monkeypatch.context() as patch:

        def crash(*_: object) -> dict[str, Any]:
            raise RuntimeError("accepted, then the service died")

        patch.setattr(CardBuilder, "draft", crash)
        with pytest.raises(RuntimeError):
            card(engine, instance, "card5")
    card_answer(model, "Retention is ten days.")
    card_answer(model, "Retention is eleven days.")
    write = engine.cards.writer.write
    seen: list[dict[str, Any]] = []
    started: list[bool] = []

    def second_finish_meanwhile(*given: Any) -> Any:
        answer_ = write(*given)
        if not started:
            started.append(True)
            seen.append(card(engine, instance, "card5", finish=True))
        return answer_

    monkeypatch.setattr(engine.cards.writer, "write", second_finish_meanwhile)
    with pytest.raises(RequestInProgress, match="later finish"):
        card(engine, instance, "card5", finish=True)
    assert seen[0]["statements"] == 1
    assert lines(engine, instance) == ["Retention is eleven days."]
    stored = card(engine, instance, "card5", resolve=True)
    assert stored["state"] == "stored" and stored["result"] == seen[0]


def test_a_service_model_changed_since_acceptance_finishes_nothing(
    linked_card: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance, _, engine, _, _, _ = linked_card
    with monkeypatch.context() as patch:

        def crash(*_: object) -> dict[str, Any]:
            raise RuntimeError("accepted, then the service died")

        patch.setattr(CardBuilder, "draft", crash)
        with pytest.raises(RuntimeError):
            card(engine, instance, "card6")
    monkeypatch.setattr(engine.cards.writer, "identity", "another model")
    with pytest.raises(MemoryConflict, match="model or its settings changed"):
        card(engine, instance, "card6", finish=True)
    assert lines(engine, instance) == ["Retention is seven days."]


def test_a_client_with_no_model_builds_lessons_on_the_service(lesson_workflow: Any) -> None:
    instance, _, engine, root, model, builder = lesson_workflow
    client = graph_commands(engine.store, instance, builders=(None, builder))
    answer(model)
    args = build("build-lessons", instance, lesson_notes=[root])
    assert through_service(args)
    done = run_remote(args, client)
    assert done["status"] == "success" and len(done["lessons"]) == 1
    request = LessonBuildCommand(notes=(root,))
    delivery = Delivery("lesson1", False)
    first = lesson_build_command(engine.store, builder, instance, request, delivery)
    again = lesson_build_command(engine.store, builder, instance, request, delivery)
    assert again == {**first, "replayed": True}


def test_a_build_on_a_service_with_no_model_is_refused(linked_card: Any) -> None:
    instance, _, engine, _, _, _ = linked_card
    client = graph_commands(engine.store, instance)
    with pytest.raises(Exception, match="no model for this build"):
        run_remote(build("build-cards", instance), client)


def test_a_lesson_rebuild_runs_once_and_refuses_an_edit_made_during_inference(
    lesson_workflow: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance, _, engine, root, model, builder = lesson_workflow
    answer(model)
    lesson = builder.build(instance, (root,))["lessons"][0]["lesson"]
    rebuild = LessonBuildCommand(lesson=lesson)
    answer(model, "E1", "Verify retention against the captured source.")
    done = lesson_build_command(
        engine.store, builder, instance, rebuild, Delivery("rebuild1", False)
    )
    assert done["written"][0]["lesson"] == lesson
    replay = lesson_build_command(
        engine.store, builder, instance, rebuild, Delivery("rebuild1", False)
    )
    assert replay == {**done, "replayed": True}
    version = builder.graph.get(instance, lesson, current=False)["revision"]
    draft = builder.draft_rebuild
    label = engine.store.settings.lesson_label

    def edited_meanwhile(*given: Any) -> Any:
        made = draft(*given)
        engine.store.write(
            lambda tx: tx.run(
                f"MATCH (l:{label} {{id:$id}}) SET l.revision = l.revision + 1",
                id=digest([instance, lesson]),
            )
        )
        return made

    monkeypatch.setattr(builder, "draft_rebuild", edited_meanwhile)
    answer(model, "E1", "Verify retention against the archived source.")
    with pytest.raises(MemoryConflict):
        lesson_build_command(engine.store, builder, instance, rebuild, Delivery("rebuild2", False))
    after = builder.graph.get(instance, lesson, current=False)
    assert after["revision"] == version + 1
    assert after["statement"] == "Verify retention against the captured source."


def accepted_without_output(engine: Any, instance: str, request_id: str) -> None:
    with pytest.MonkeyPatch.context() as patch:

        def crash(*_: object) -> dict[str, Any]:
            raise RuntimeError("accepted, then the service died")

        patch.setattr(CardBuilder, "draft", crash)
        with pytest.raises(RuntimeError):
            card(engine, instance, request_id)


def test_an_edit_after_acceptance_is_refused_before_the_model_runs(linked_card: Any) -> None:
    instance, _, engine, _, _, model = linked_card
    accepted_without_output(engine, instance, "card7")
    bump(engine, instance)
    calls = len(model.calls)
    with pytest.raises(MemoryConflict, match="changed since the rebuild was asked"):
        card(engine, instance, "card7", finish=True)
    assert len(model.calls) == calls


def test_a_lesson_edit_after_acceptance_is_refused_before_the_model_runs(
    lesson_workflow: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance, _, engine, root, model, builder = lesson_workflow
    answer(model)
    lesson = builder.build(instance, (root,))["lessons"][0]["lesson"]
    rebuild = LessonBuildCommand(lesson=lesson)
    with monkeypatch.context() as patch:

        def crash(*_: object) -> dict[str, Any]:
            raise RuntimeError("accepted, then the service died")

        patch.setattr(builder, "draft_rebuild", crash)
        with pytest.raises(RuntimeError):
            lesson_build_command(
                engine.store, builder, instance, rebuild, Delivery("lesson3", False)
            )
    label = engine.store.settings.lesson_label
    engine.store.write(
        lambda tx: tx.run(
            f"MATCH (l:{label} {{id:$id}}) SET l.revision = l.revision + 1",
            id=digest([instance, lesson]),
        )
    )
    calls = len(model.calls)
    with pytest.raises(MemoryConflict):
        lesson_build_command(
            engine.store, builder, instance, rebuild, Delivery("lesson3", False, finish=True)
        )
    assert len(model.calls) == calls


def test_a_note_edited_after_a_build_was_accepted_is_refused_before_the_model_runs(
    lesson_workflow: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance, _, engine, root, model, builder = lesson_workflow
    build_notes = LessonBuildCommand(notes=(root,))
    with monkeypatch.context() as patch:

        def crash(*_: object, **__: object) -> dict[str, Any]:
            raise RuntimeError("accepted, then the service died")

        patch.setattr(builder, "draft_build", crash)
        with pytest.raises(RuntimeError):
            lesson_build_command(
                engine.store, builder, instance, build_notes, Delivery("b1", False)
            )
    label = engine.store.settings.note_label
    engine.store.write(
        lambda tx: tx.run(
            f"MATCH (n:{label} {{instance:$instance, note_id:$id}}) "
            "SET n.text = n.text + ' Edited.'",
            instance=instance,
            id=root,
        )
    )
    calls = len(model.calls)
    with pytest.raises(MemoryConflict, match="a note changed"):
        lesson_build_command(
            engine.store, builder, instance, build_notes, Delivery("b1", False, finish=True)
        )
    assert len(model.calls) == calls


def test_a_stored_request_is_answered_with_no_model_and_no_source_read(linked_card: Any) -> None:
    instance, _, engine, _, _, model = linked_card
    card_answer(model, "Retention is ten days.")
    first = card(engine, instance, "card8")

    def no_job() -> Any:
        raise AssertionError("a stored request built a job")

    request = CardBuildCommand(name="example")
    replay = model_command(engine.store, instance, request, Delivery("card8", False), no_job)
    assert replay == {**first, "replayed": True}
    finish = model_command(engine.store, instance, request, Delivery("card8", False, True), no_job)
    assert finish == {**first, "replayed": True}
    client = graph_commands(engine.store, instance)  # a service with no model at all
    looked = run_remote(build("build-cards", instance, request_id="card8"), client)
    assert looked == {"state": "stored", "result": first}
    again = run_remote(build("build-cards", instance, request_id="card8", finish=True), client)
    assert again == {**first, "replayed": True}


def test_a_lesson_edited_between_the_pin_and_the_drafts_own_read_is_refused(
    lesson_workflow: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance, _, engine, root, model, builder = lesson_workflow
    answer(model)
    lesson = builder.build(instance, (root,))["lessons"][0]["lesson"]
    get = builder.graph.get
    reads: list[int] = []
    label = engine.store.settings.lesson_label

    def edited_before_the_second_read(*given: Any, **named: Any) -> Any:
        reads.append(1)
        if len(reads) == 2:  # the pin read first; the draft reads second
            engine.store.write(
                lambda tx: tx.run(
                    f"MATCH (l:{label} {{id:$id}}) SET l.revision = l.revision + 1",
                    id=digest([instance, lesson]),
                )
            )
        return get(*given, **named)

    monkeypatch.setattr(builder.graph, "get", edited_before_the_second_read)
    calls = len(model.calls)
    request = LessonBuildCommand(lesson=lesson)
    with pytest.raises(MemoryConflict, match="changed since the rebuild"):
        lesson_build_command(engine.store, builder, instance, request, Delivery("gap1", False))
    assert len(model.calls) == calls


def test_a_note_edited_between_the_pin_and_the_drafts_own_read_is_refused(
    lesson_workflow: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance, _, engine, root, model, builder = lesson_workflow
    inputs = builder._inputs
    label = engine.store.settings.note_label

    def edited_just_before(*given: Any, **named: Any) -> Any:
        engine.store.write(
            lambda tx: tx.run(
                f"MATCH (n:{label} {{instance:$instance, note_id:$id}}) "
                "SET n.text = n.text + ' Edited.'",
                instance=instance,
                id=root,
            )
        )
        return inputs(*given, **named)

    monkeypatch.setattr(builder, "_inputs", edited_just_before)
    calls = len(model.calls)
    request = LessonBuildCommand(notes=(root,))
    with pytest.raises(MemoryConflict, match="a note changed"):
        lesson_build_command(engine.store, builder, instance, request, Delivery("gap2", False))
    assert len(model.calls) == calls


def test_a_builds_twin_merge_is_stored_as_deferred_so_nothing_is_lost_after_commit(
    lesson_workflow: Any,
) -> None:
    instance, _, engine, root, model, builder = lesson_workflow
    answer(model)
    request = LessonBuildCommand(notes=(root,))
    done = lesson_build_command(engine.store, builder, instance, request, Delivery("twin1", False))
    born = [w["lesson"] for w in done["lessons"]]
    assert done["twin_merge"] == {"state": "deferred", "by": "merge-lessons", "lessons": born}
    # The answer lost right after the commit: the lookup holds the same result, disposition too.
    looked = lesson_build_command(engine.store, builder, instance, request, Delivery("twin1", True))
    assert looked == {"state": "stored", "result": done}
