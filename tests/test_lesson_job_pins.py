"""A lesson build's pinned plan on the real graph: the plan and the source tokens rest on one
state of the notes, a planned lesson that moved before the commit leaves every note owed instead
of an obsolete decision, and a request accepted before plans were pinned still finishes."""

from dataclasses import replace
from typing import Any

import pytest
from test_lesson_workflow import answer, lesson_workflow
from test_memory_workflow import memory_workflow as memory_workflow
from test_model_jobs import lesson_build_command

from anamnema import model_jobs
from anamnema.archive_models import digest
from anamnema.graph_store import MemoryConflict
from anamnema.lesson_builder import LessonBuilder
from anamnema.model_jobs import LessonBuildCommand, look_up_job
from anamnema.receipts import ReceiptUnknown, receipt_for
from anamnema.service_http import Delivery

__all__ = ["lesson_workflow", "memory_workflow"]


def edit_note(engine: Any, instance: str, note: str) -> None:
    label = engine.store.settings.note_label
    engine.store.write(
        lambda tx: tx.run(
            f"MATCH (n:{label} {{instance:$instance, note_id:$id}}) "
            "SET n.text = n.text + ' Edited.'",
            instance=instance,
            id=note,
        )
    )


def test_a_note_edited_between_the_tokens_and_the_plan_is_refused_and_nothing_is_accepted(
    lesson_workflow: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance, _, engine, root, model, builder = lesson_workflow
    plan = builder.plan
    # The tokens are read first; the note changes before the plan's own read of it.
    monkeypatch.setattr(
        builder,
        "plan",
        lambda *given, **how: (edit_note(engine, instance, root), plan(*given, **how))[1],
    )
    calls = len(model.calls)
    request = LessonBuildCommand(notes=(root,))
    with pytest.raises(MemoryConflict, match="changed while the build was planned"):
        lesson_build_command(engine.store, builder, instance, request, Delivery("pin1", False))
    assert len(model.calls) == calls
    receipt = receipt_for(instance, "pin1", type(request).__name__, request.model_dump(mode="json"))
    with pytest.raises(ReceiptUnknown):
        look_up_job(engine.store, receipt)


def test_a_planned_lesson_that_moved_before_the_commit_leaves_every_note_owed(
    lesson_workflow: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance, _, engine, root, model, builder = lesson_workflow
    answer(model)
    lesson = builder.build(instance, (root,))["lessons"][0]["lesson"]
    before = builder.graph.get(instance, lesson)
    request = LessonBuildCommand(notes=(root,), rejudge=True)
    answer(model, statement="A different lesson from the same note.")
    with monkeypatch.context() as patch:

        def crash(*_: object, **__: object) -> dict[str, Any]:
            raise RuntimeError("every page saved, then the service died")

        patch.setattr(LessonBuilder, "commit", crash)
        with pytest.raises(RuntimeError):
            lesson_build_command(engine.store, builder, instance, request, Delivery("pin2", False))
    looked = lesson_build_command(engine.store, builder, instance, request, Delivery("pin2", True))
    assert (looked["parts_saved"], looked["parts"]) == (1, 1)
    label = engine.store.settings.lesson_label
    engine.store.write(
        lambda tx: tx.run(
            f"MATCH (l:{label} {{id:$id}}) SET l.revision = l.revision + 1",
            id=digest([instance, lesson]),
        )
    )
    calls = len(model.calls)
    done = lesson_build_command(
        engine.store, builder, instance, request, Delivery("pin2", False, finish=True)
    )
    assert len(model.calls) == calls
    assert done["lessons"] == [] and done["new"] == [] and done["unresolved"] == []
    assert done["judge_again"] == [root] and done["stale_lessons"] == 1
    after = builder.graph.get(instance, lesson)
    assert after["version"] == before["version"]
    assert after["episodes"] == before["episodes"]
    again = lesson_build_command(
        engine.store, builder, instance, request, Delivery("pin2", False, finish=True)
    )
    assert again == {**done, "replayed": True}


def test_a_request_accepted_before_plans_were_pinned_finishes_as_one_part(
    lesson_workflow: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance, _, engine, root, model, builder = lesson_workflow
    request = LessonBuildCommand(notes=(root,))
    made = model_jobs.lesson_job

    with monkeypatch.context() as patch:
        tokens = model_jobs._tokens(builder.graph, instance, (root,))
        patch.setattr(
            model_jobs,
            "lesson_job",
            lambda *given: replace(made(*given), pin=lambda: {"tokens": tokens}),
        )

        def crash(*_: object, **__: object) -> dict[str, Any]:
            raise RuntimeError("accepted under the old version, then the service died")

        patch.setattr(builder, "draft_build", crash)
        with pytest.raises(RuntimeError):
            lesson_build_command(engine.store, builder, instance, request, Delivery("old1", False))
    looked = lesson_build_command(engine.store, builder, instance, request, Delivery("old1", True))
    assert looked["state"] == "accepted" and looked["parts_saved"] == 0
    answer(model)
    done = lesson_build_command(
        engine.store, builder, instance, request, Delivery("old1", False, finish=True)
    )
    assert done["status"] == "success" and len(done["lessons"]) == 1
    assert "stale_lessons" not in done
