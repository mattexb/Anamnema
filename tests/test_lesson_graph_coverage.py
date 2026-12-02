"""Lesson graph bounds and refusals: inputs, history, evidence, counterexamples."""

from typing import Any

import pytest
from test_graph import check, note
from test_lesson_graph import document, tokens
from test_lesson_graph import lessons as lessons

from anamnema.archive_models import canonical
from anamnema.graph_corrections import correct
from anamnema.graph_store import GraphStore, MemoryConflict, MemoryDenied
from anamnema.lesson_graph import LessonGraph
from anamnema.lesson_models import (
    LessonAgainst,
    LessonEpisode,
    LessonJudgement,
    LessonRoute,
    LessonWrite,
)
from anamnema.memory_models import Outcome
from anamnema.setup_config import SetupError


def narrow(graph: LessonGraph, **settings: int) -> LessonGraph:
    store = GraphStore(graph.store.driver, graph.store.settings.model_copy(update=settings))
    return LessonGraph(store)


def nomination(**changes: Any) -> LessonAgainst:
    values: dict[str, Any] = {
        "note": "note-one",
        "records": ("source-one",),
        "condition": "same condition",
        "reason": "No narrower route fits this counterexample",
        "judged_by": "learner",
    }
    return LessonAgainst.model_validate({**values, **changes})


def saved(
    owner: str, graph: LessonGraph, *notes: str, reader: LessonGraph | None = None, **changes: Any
) -> int:
    proposed = document(**changes)
    revision = 0
    try:
        revision = int(graph.get(owner, proposed.id, current=False)["revision"])
    except MemoryDenied:
        revision = 0
    return graph.write(
        owner, proposed, revision, tokens(owner, reader or graph, notes or ("note-one",))
    )


def test_source_inputs_need_an_owner_notes_inside_the_bound_and_no_repeat(lessons: Any) -> None:
    owner, graph = lessons
    too_many = tuple(f"n{i}" for i in range(graph.store.settings.max_items + 1))
    for who, notes in (("", ("note-one",)), (owner, ()), (owner, too_many)):
        with pytest.raises(SetupError, match="source input violates configured graph bounds"):
            graph.sources(who, notes)
    with pytest.raises(SetupError, match="source input repeats a note"):
        graph.sources(owner, ("note-one", "note-one"))


def test_pending_inputs_need_distinct_owned_identities_inside_the_bound(lessons: Any) -> None:
    owner, graph = lessons
    over = tuple(f"n{i}" for i in range(graph.store.settings.max_items + 1))
    for who, identities in (
        ("", ("note-one",)),
        (owner, ()),
        (owner, ("note-one", "note-one")),
        (owner, over),
    ):
        with pytest.raises(SetupError, match="input identities violate configured graph bounds"):
            graph.pending(who, identities)


def test_a_lesson_read_across_a_change_is_refused(lessons: Any) -> None:
    owner, graph = lessons
    with pytest.raises(MemoryDenied, match="absent or belongs to another assistant"):
        graph.assert_revision(owner, "lesson-one", 1, current=True)
    saved(owner, graph)
    graph.assert_revision(owner, "lesson-one", 1, current=True)
    with pytest.raises(MemoryConflict, match="changed while evidence was read; retry"):
        graph.assert_revision(owner, "lesson-one", 0, current=True)


def test_a_lesson_that_changed_more_often_than_the_bound_keeps_no_more_history(
    lessons: Any,
) -> None:
    owner, graph = lessons
    small = narrow(graph, max_items=1)
    for number in range(2):
        saved(owner, small, statement=f"Statement number {number}")
    with pytest.raises(SetupError, match="lesson history exceeds configured graph bound"):
        saved(owner, small, statement="Statement number 2")


def test_a_lesson_with_more_items_than_the_graph_bound_is_refused(lessons: Any) -> None:
    owner, graph = lessons
    small = narrow(graph, max_items=1)
    routes = tuple(
        LessonRoute(
            condition=f"Before using retention {number}",
            correction="Read the source",
            notes=("note-one",),
            exception=False,
        )
        for number in range(2)
    )
    big_document = document(routes=routes)
    note_tokens = tokens(owner, small)
    with pytest.raises(SetupError, match="item count exceeds configured graph bound"):
        small.write(owner, big_document, 0, note_tokens)


def test_a_lesson_text_longer_than_the_note_limit_is_refused(lessons: Any) -> None:
    owner, graph = lessons
    small = narrow(graph, max_note_characters=20)
    long_document = document()
    small_tokens = tokens(owner, small)
    with pytest.raises(SetupError, match="lesson text exceeds configured graph bound"):
        small.write(owner, long_document, 0, small_tokens)


def test_evidence_that_was_found_wrong_cannot_support_a_current_lesson(lessons: Any) -> None:
    owner, graph = lessons
    assert correct(graph.store, owner, check(outcome=Outcome.WRONG))
    wrong_evidence_document = document()
    graph_tokens = tokens(owner, graph)
    with pytest.raises(MemoryDenied, match="wrong or historical evidence cannot support"):
        graph.write(owner, wrong_evidence_document, 0, graph_tokens)


def test_more_evidence_notes_than_the_graph_bound_are_refused(lessons: Any) -> None:
    owner, graph = lessons
    graph.store.put(owner, (note(owner, "note-two"),))
    small = narrow(graph, max_items=1)
    saved(owner, small)
    second = LessonEpisode(
        note="note-two",
        evidence="observed",
        event="event-two",
        event_reason="A second original decision",
        records=("source-one",),
    )
    route = LessonRoute(
        condition="Before using retention",
        correction="Read the source",
        notes=("note-two",),
        exception=False,
    )
    with pytest.raises(SetupError, match="evidence history exceeds configured graph bound"):
        saved(owner, small, "note-two", reader=graph, episodes=(second,), routes=(route,))


def test_history_and_evidence_beyond_the_byte_bound_are_refused(lessons: Any) -> None:
    owner, graph = lessons
    first = document(statement="Statement number 0")
    judgement = LessonJudgement(
        lessons=(LessonWrite(lesson=first, revision=0),),
        source_tokens=tokens(owner, graph),
        model=first.model,
    )
    limit = len(canonical(judgement.model_dump(mode="json"))) + 200
    small = narrow(graph, max_source_bytes=limit)
    saved(owner, small, statement="Statement number 0")
    statements = [f"Statement number {number}" for number in range(1, 10)]
    with pytest.raises(SetupError, match="history/evidence exceed configured byte bound"):
        for statement in statements:
            saved(owner, small, statement=statement)


def test_a_counterexample_needs_an_owned_lesson_revision(lessons: Any) -> None:
    owner, graph = lessons
    saved(owner, graph)
    token = tokens(owner, graph)["note-one"]
    for who, revision in (("", 1), (owner, 0)):
        unowned_counterexample = nomination()
        with pytest.raises(SetupError, match="requires an owned lesson revision"):
            graph.add_against(who, "lesson-one", unowned_counterexample, revision, token)


def test_a_counterexample_needs_a_bounded_condition_reason_and_judge(lessons: Any) -> None:
    owner, graph = lessons
    saved(owner, graph)
    token = tokens(owner, graph)["note-one"]
    for changes in (
        {"condition": "   "},
        {"reason": "x" * (graph.store.settings.max_note_characters + 1)},
        {"judged_by": " "},
    ):
        unbounded_counterexample = nomination(**changes)
        with pytest.raises(SetupError, match="requires bounded condition, reason and judge"):
            graph.add_against(owner, "lesson-one", unbounded_counterexample, 1, token)


def test_a_counterexample_needs_source_backed_evidence_and_a_lesson_that_exists(
    lessons: Any,
) -> None:
    owner, graph = lessons
    saved(owner, graph)
    token = tokens(owner, graph)["note-one"]
    recordless_counterexample = nomination(records=())
    with pytest.raises(MemoryDenied, match="needs eligible source-backed evidence"):
        graph.add_against(owner, "lesson-one", recordless_counterexample, 1, token)
    absent_target_counterexample = nomination()
    with pytest.raises(MemoryDenied, match="target lesson is absent"):
        graph.add_against(owner, "lesson-gone", absent_target_counterexample, 1, token)
    stale_revision_counterexample = nomination()
    with pytest.raises(MemoryConflict, match="lesson changed during judgement"):
        graph.add_against(owner, "lesson-one", stale_revision_counterexample, 5, token)


def test_counterexamples_beyond_the_bounds_are_refused(lessons: Any) -> None:
    owner, graph = lessons
    graph.store.put(owner, (note(owner, "note-two"),))
    saved(owner, graph)
    tokens_all = tokens(owner, graph, ("note-one", "note-two"))
    small = narrow(graph, max_items=1)
    small.add_against(owner, "lesson-one", nomination(), 1, tokens_all["note-one"])
    second_note_counterexample = nomination(note="note-two")
    with pytest.raises(SetupError, match="history exceeds configured graph bound"):
        small.add_against(
            owner, "lesson-one", second_note_counterexample, 2, tokens_all["note-two"]
        )
    tight = narrow(graph, max_source_bytes=100)
    byte_bound_counterexample = nomination(note="note-two")
    with pytest.raises(SetupError, match="history exceeds configured byte bound"):
        tight.add_against(owner, "lesson-one", byte_bound_counterexample, 2, tokens_all["note-two"])
