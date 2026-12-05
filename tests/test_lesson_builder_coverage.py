"""Lesson builder: bounds, ineligible evidence, existing candidates and a misaddressed rebuild."""

import json
from typing import Any

import pytest
from extraction_fixtures import completion
from test_lesson_workflow import answer
from test_lesson_workflow import lesson_workflow as lesson_workflow
from test_memory_workflow import memory_workflow as memory_workflow

from anamnema.concept_store import ConceptStore
from anamnema.concepts import MEMORY_ORIGIN, UNCONFIRMED, Concept
from anamnema.graph_store import GraphStore, MemoryDenied
from anamnema.lesson_builder import LessonBuilder
from anamnema.lesson_search import LessonSearch
from anamnema.lesson_writer import Judgement, LessonWriter, Proposal
from anamnema.memory_models import Correction, Outcome
from anamnema.memory_sources import SourceLookup
from anamnema.setup_config import SetupError

__all__ = ["lesson_workflow", "memory_workflow"]


class FixedSources(SourceLookup):
    """Source context that is exactly what a test says it is."""

    def __init__(self, opened: dict[str, Any]) -> None:
        self.opened = opened

    def open_note(self, store: GraphStore, instance: str, identity: str) -> dict[str, Any]:
        return self.opened


class Proposing(LessonWriter):
    """A writer that also proposes one activity concept, as a later writer might."""

    def judged(self, instance, notes, existing, live, closed=None):
        found = super().judged(instance, notes, existing, live, closed)
        concept = Concept(
            id="schema-migration",
            definition="Changing a database schema with a migration tool.",
            aliases=("alembic upgrade",),
            status=UNCONFIRMED,
            origin=MEMORY_ORIGIN,
        )
        proposal = Proposal(
            concept,
            {"tool": "Bash", "command": "alembic upgrade head"},
            {"tool": "Bash", "command": "alembic history"},
        )
        return Judgement(found.lessons, found.unresolved, [proposal], found.rejected)


def test_a_policy_larger_than_the_graph_batch_bound_is_refused(lesson_workflow):
    _, _, engine, _, _, builder = lesson_workflow
    policy = builder.writer.policy.model_copy(update={"batch": engine.store.settings.max_items + 1})
    oversized_writer = LessonWriter(builder.writer.provider, policy)
    with pytest.raises(SetupError, match="exceed configured graph batch bounds"):
        LessonBuilder(
            builder.graph,
            oversized_writer,
            builder.encoder,
            builder.sources,
        )


def test_rejudging_must_be_an_explicit_boolean(lesson_workflow):
    owner, _, _, root, model, builder = lesson_workflow
    calls = len(model.calls)
    with pytest.raises(SetupError, match="rejudge must be a boolean"):
        builder.build(owner, (root,), rejudge=1)
    assert len(model.calls) == calls


def test_notes_that_are_not_active_are_held_back_and_nothing_is_generated(lesson_workflow):
    owner, original, engine, root, model, builder = lesson_workflow
    engine.check(
        owner,
        Correction(
            id="outdated-root",
            note=root,
            outcome=Outcome.OUTDATED,
            reason="The retention changed",
            against=(original.identity,),
        ),
    )
    calls = len(model.calls)
    with pytest.raises(SetupError, match="no eligible evidence"):
        builder.build(owner, (root,), rejudge=True)
    assert len(model.calls) == calls


def test_a_rejudged_note_is_offered_the_lessons_it_already_belongs_to(lesson_workflow):
    owner, _, _, root, model, builder = lesson_workflow
    answer(model)
    first = builder.build(owner, (root,))["lessons"][0]["lesson"]
    answer(model, "E1", "Verify retention against the source, every time.")
    again = builder.build(owner, (root,), rejudge=True)
    assert again["lessons"][0]["lesson"] == first
    assert "E1" in model.calls[-1]["messages"][0]["content"]


def two_lessons(model: Any) -> None:
    content = {
        "statement": "Verify retention against the source.",
        "mechanism": "Guessing loses the original decision.",
        "routes": [
            {
                "condition": "Before using retention",
                "correction": "Read n1",
                "notes": ["n1"],
                "exception": False,
            }
        ],
        "concepts": [],
        "severity": "normal",
        "status": "reviewed",
        "conflict": "",
    }
    evidence = {"evidence": "ruling", "event": "ev1", "event_reason": ""}
    body = {
        "lessons": {
            "E1": content,
            "L1": {
                **content,
                "mechanism": "A second mechanism.",
                "nearest": "E1",
                "differs": "It covers a second situation",
            },
        },
        "notes": {"n1": [{"lesson": "E1", **evidence}, {"lesson": "L1", **evidence}]},
    }
    model.chat_replies.append(completion(json.dumps(body)))


def test_a_rebuild_must_address_its_own_lesson_and_only_that_one(lesson_workflow):
    owner, _, _, root, model, builder = lesson_workflow
    answer(model)
    identity = builder.build(owner, (root,))["lessons"][0]["lesson"]
    answer(
        model,
        "L1",
        "A different lesson altogether.",
        nearest="E1",
        differs="It covers a different situation",
    )
    with pytest.raises(SetupError, match="did not address its existing target"):
        builder.rebuild(owner, identity)
    two_lessons(model)
    with pytest.raises(SetupError, match="proposed additional lessons"):
        builder.rebuild(owner, identity)
    assert builder.graph.get(owner, identity, current=False)["version"] == 1


def test_a_concept_the_writer_proposes_is_stored_unconfirmed(lesson_workflow):
    owner, _, engine, root, model, builder = lesson_workflow
    builder.writer = Proposing(builder.writer.provider, builder.writer.policy)
    answer(model)
    result = builder.build(owner, (root,))
    assert result["proposed_concepts"] == ["schema-migration"]
    stored = ConceptStore(engine.store).proposed(owner)
    assert [row["name"] for row in stored] == ["schema-migration"]


def test_the_input_notes_must_be_distinct_and_owned(lesson_workflow):
    owner, _, _, root, model, builder = lesson_workflow
    calls = len(model.calls)
    with pytest.raises(SetupError, match="exceeds policy or repeats an identity"):
        builder.build(owner, (root, root), rejudge=True)
    with pytest.raises(MemoryDenied):
        builder.build(owner, ("absent-note",), rejudge=True)
    assert len(model.calls) == calls


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([], "contains no attributed dialogue"),
        ("text", "contains no attributed dialogue"),
        (["not a row"], "contains an invalid dialogue row"),
        ([{"speaker": "m", "text": "x", "cited": False}], "no attributable cited dialogue"),
    ],
)
def test_source_context_without_cited_attributed_rows_never_reaches_the_model(
    lesson_workflow, rows: Any, message: str
):
    owner, _, _, root, model, builder = lesson_workflow
    builder.sources = FixedSources({"context": {"status": "ok"}, "rows": rows})
    calls = len(model.calls)
    with pytest.raises(SetupError, match=message):
        builder.build(owner, (root,))
    assert len(model.calls) == calls


def test_a_candidate_lesson_offered_twice_is_given_to_the_writer_once(lesson_workflow):
    owner, _, _, root, model, builder = lesson_workflow
    answer(model)
    first = builder.build(owner, (root,))["lessons"][0]["lesson"]

    class Twice:
        def candidates(self, instance: str, vector: Any, count: int) -> list[str]:
            return [first, first]

    builder.search = Twice()
    answer(model, "E1", "Verify retention against the source, every time.")
    again = builder.build(owner, (root,), rejudge=True)
    assert again["lessons"][0]["lesson"] == first


class _NoneNear(LessonSearch):
    """No lesson is near in meaning."""

    def candidates(self, instance: str, vector: tuple[float, ...], count: int) -> list[str]:
        return []


class _Activity:
    """The concept road of a builder, recorded."""

    def __init__(self, found: list[str]) -> None:
        self.found = found
        self.asked: list[tuple[list[str], int, int]] = []

    def on_activity(
        self, instance: str, notes: list[str], all_up_to: int, limit: int
    ) -> tuple[list[str], int]:
        self.asked.append((notes, all_up_to, limit))
        return self.found, 3


def test_a_ruling_also_meets_the_lessons_on_its_activity(lesson_workflow):
    # the source project 0.14.0, a task: a decision note meets every lesson sharing its activity.
    owner, _, _, root, model, builder = lesson_workflow
    answer(model)
    first = builder.build(owner, (root,))["lessons"][0]["lesson"]
    activity = _Activity([first])
    builder.roads = activity
    near = builder.search
    builder.search = _NoneNear(near.store)  # only the activity road offers it now
    answer(model, "E1", "Verify retention against the source, every time.")
    again = builder.build(owner, (root,), rejudge=True)
    policy = builder.writer.policy
    assert activity.asked == [([root], policy.concept_all_up_to, policy.concept_candidates)]
    assert again["lessons"][0]["lesson"] == first
    off = builder.writer.policy.model_copy(update={"concept_candidates": 0})
    builder.writer = LessonWriter(builder.writer.provider, off)
    builder.search = near
    answer(model, "E1", "Verify retention against the source, every time.")
    builder.build(owner, (root,), rejudge=True)
    assert len(activity.asked) == 1


def test_every_note_of_a_batch_meets_its_own_nearest_lesson() -> None:
    # the source project a task: the batch's lessons were filled note by note up to the cap, so the
    # first note's nearest took every place and the other notes never met their twin.
    from anamnema.lesson_search import nearest_lessons

    ranked = [[f"twin-{n}", *(f"other-{n}-{r}" for r in range(19))] for n in range(40)]
    assert nearest_lessons(ranked, 40) == [f"twin-{n}" for n in range(40)]
    assert nearest_lessons([["a", "b"], ["a", "c"]], 3) == ["a", "b", "c"]
    assert nearest_lessons([], 5) == []


def test_a_lesson_just_made_goes_to_the_birth_merge_and_a_rejudge_does_not(lesson_workflow):
    # the source project a task: a new lesson meets the merge judge with its twins in the same run.
    owner, _, _, root, model, builder = lesson_workflow
    born: list[dict[str, int]] = []

    def birth(instance: str, ids: dict[str, int]) -> dict[str, Any]:
        born.append(ids)
        return {"groups_judged": 0}

    builder.birth = birth
    answer(model)
    made = builder.build(owner, (root,))
    first = made["lessons"][0]["lesson"]
    # The revision the build wrote travels with it, so the merge can check it is still that one.
    assert born == [{first: made["lessons"][0]["version"]}]
    assert made["born_with_twins"] == {"groups_judged": 0}
    answer(model, "E1", "Verify retention against the source, every time.")
    again = builder.build(owner, (root,), rejudge=True)
    assert len(born) == 1
    assert "born_with_twins" not in again


def test_a_birth_merge_that_cannot_run_is_reported_never_raised(lesson_workflow):
    owner, _, _, root, model, builder = lesson_workflow

    def birth(instance: str, ids: dict[str, int]) -> dict[str, Any]:
        raise SetupError("the lesson model is out of reach")

    builder.birth = birth
    answer(model)
    made = builder.build(owner, (root,))
    assert made["born_with_twins"] == {"error": "the lesson model is out of reach"}
