"""A lesson build whose candidate lessons do not fit one prompt is judged in pinned pages, one
saved part each: the merged decision rests on every candidate, a finish drafts only the pages
not saved, and no page can make a lesson that competes with another."""

import uuid
from typing import Any, cast

import pytest

from anamnema.graph_store import GraphStore
from anamnema.lesson_builder import LessonBuilder
from anamnema.lesson_graph import LessonGraph
from anamnema.lesson_policy import lesson_policy
from anamnema.lesson_writer import LessonWriter
from anamnema.model_jobs import LessonBuildCommand, lesson_job, model_command
from anamnema.native_judge import JudgePromptError
from anamnema.service_http import Delivery
from anamnema.setup_config import SetupError

NOTE = "target-note"


def write(lesson: str, revision: int, *notes: str) -> dict[str, Any]:
    return {
        "lesson": {"id": lesson, "episodes": [{"note": n} for n in notes]},
        "revision": revision,
    }


def draft(
    lessons: list[dict[str, Any]],
    unresolved: list[str] = (),  # type: ignore[assignment]
    again: list[str] = (),  # type: ignore[assignment]
    tokens: dict[str, str] | None = None,
) -> dict[str, Any]:
    decided = {e["note"] for w in lessons for e in w["lesson"]["episodes"]} | set(unresolved)
    judgement = (
        {
            "lessons": lessons,
            "unresolved": list(unresolved),
            "source_tokens": tokens or {n: f"t-{n}" for n in decided},
            "model": "fixture",
            "pending_only": True,
        }
        if decided
        else None
    )
    return {
        "kind": "build",
        "judgement": judgement,
        "new": [w["lesson"]["id"] for w in lessons if w["revision"] == 0],
        "unresolved": list(unresolved),
        "judge_again": list(again),
        "problems": [],
        "model": "fixture",
    }


def test_a_note_placed_in_an_existing_lesson_on_a_later_page_goes_there() -> None:
    merged = LessonBuilder.merge_pages(
        [draft([write("new-1", 0, "a")]), draft([], unresolved=["a"]), draft([write("C", 3, "a")])]
    )
    assert [w["lesson"]["id"] for w in merged["judgement"]["lessons"]] == ["C"]
    assert merged["new"] == [] and merged["unresolved"] == [] and merged["judge_again"] == []
    assert merged["judgement"]["source_tokens"] == {"a": "t-a"}
    assert merged["pages"] == 3


def test_only_the_nearest_pages_new_lesson_is_made_when_its_notes_went_nowhere_else() -> None:
    pages = [
        draft([write("new-1", 0, "a", "b"), write("new-2", 0, "c")]),
        draft([write("B", 2, "b"), write("new-3", 0, "c")]),
    ]
    merged = LessonBuilder.merge_pages(pages)
    ids = sorted(w["lesson"]["id"] for w in merged["judgement"]["lessons"])
    assert ids == ["B", "new-2"]
    assert merged["new"] == ["new-2"]
    assert merged["judge_again"] == ["a"]
    assert sorted(merged["judgement"]["source_tokens"]) == ["b", "c"]


def test_unresolved_is_the_nearest_pages_decision_and_judge_again_is_never_lost() -> None:
    pages = [
        draft([], unresolved=["a", "b"], again=["c"]),
        draft([write("new-9", 0, "a")], again=["b"]),
    ]
    merged = LessonBuilder.merge_pages(pages)
    assert merged["unresolved"] == ["a"]
    assert merged["judge_again"] == ["b", "c"]
    assert merged["judgement"]["lessons"] == []
    assert merged["judgement"]["source_tokens"] == {"a": "t-a"}


def test_pages_that_decided_nothing_merge_to_no_judgement() -> None:
    merged = LessonBuilder.merge_pages([draft([], again=["a"]), draft([], again=["a"])])
    assert merged["judgement"] is None and merged["pages"] == 2


def test_a_valid_later_placement_wins_over_the_first_pages_refusal() -> None:
    refused = {**draft([], again=["a"]), "refused_tokens": {"a": "t-a"}}
    merged = LessonBuilder.merge_pages([refused, draft([write("E1", 1, "a")])])
    assert merged["refused_tokens"] == {} and merged["judge_again"] == []
    assert merged["judgement"]["source_tokens"] == {"a": "t-a"}


class Provider:
    identity = {"alias": "fixture"}

    def __init__(self, limit: int | None = None) -> None:
        if limit is not None:
            self.max_input_bytes = limit


def lesson(i: int) -> dict[str, Any]:
    return {
        "lesson_id": f"L{i}",
        "statement": f"Lesson {i} statement " + "x" * 300,
        "mechanism": "Because.",
        "routes": [],
        "severity": "normal",
        "status": "reviewed",
        "conflict": "",
        "concepts": [],
    }


NOTES = [{"note": "n", "text": "A note.", "kind": "rule", "source": {}}]


def writer(budget: int) -> LessonWriter:
    policy = lesson_policy().model_copy(update={"max_prompt_bytes": budget})
    return LessonWriter(cast(Any, Provider()), policy)


def test_candidates_are_cut_into_pages_that_each_fit_and_cover_every_lesson() -> None:
    existing = [lesson(i) for i in range(12)]
    concepts = dict(lesson_policy().concepts)
    whole = len(writer(10**7)._payload(NOTES, existing, concepts).encode())
    bare = len(writer(10**7)._payload(NOTES, [], concepts).encode())
    budget = bare + (whole - bare) // 3 + 200
    small = writer(budget)
    pages = small.page_groups(NOTES, existing, [])
    assert len(pages) > 1
    assert [i for page in pages for i in page] == list(range(12))
    for page in pages:
        shown = [existing[i] for i in page]
        assert len(small._payload(NOTES, shown, concepts).encode()) <= budget
    assert writer(10**7).page_groups(NOTES, existing, []) == [list(range(12))]
    assert writer(10**7).page_groups(NOTES, [], []) == [[]]


def test_a_page_that_can_never_fit_is_a_prompt_error_not_a_loop() -> None:
    existing = [lesson(0)]
    bare = len(writer(10**7)._payload(NOTES, [], dict(lesson_policy().concepts)).encode())
    with pytest.raises(JudgePromptError, match="before any existing lesson"):
        writer(bare - 1).page_groups(NOTES, existing, [])
    with pytest.raises(JudgePromptError, match="one existing lesson alone"):
        writer(bare + 10).page_groups(NOTES, existing, [])


def test_a_budget_over_the_judges_own_limit_is_refused() -> None:
    with pytest.raises(SetupError, match="over the judge's input limit"):
        LessonWriter(cast(Any, Provider(limit=100)), lesson_policy())


class Builder:
    """A scripted builder: three pinned pages, the target lesson on the last one."""

    PAGES = [[("L1", 1)], [("L2", 1)], [("L3", 4)]]

    def __init__(self) -> None:
        self.drafted: list[str] = []
        self.committed: list[dict[str, Any]] = []
        self.crash_on: str | None = None
        self.writer = type("W", (), {"identity": "fixture"})()
        self.graph = self

    def sources(self, instance: str, notes: tuple[str, ...]) -> list[dict[str, str]]:
        return [{"note": n, "token": f"t-{n}"} for n in notes]

    def plan(self, instance: str, notes: tuple[str, ...], **how: Any) -> list[Any]:
        return self.PAGES

    def draft_build(self, instance: str, notes: tuple[str, ...], **how: Any) -> dict[str, Any]:
        key = how["page"][0][0]
        if key == self.crash_on:
            self.crash_on = None
            raise RuntimeError("the service died while judging a page")
        self.drafted.append(key)
        if key == "L3":
            return draft([write("L3", 4, NOTE)])
        return draft([write(f"new-{key}", 0, NOTE)] if key == "L1" else [], unresolved=[NOTE])

    merge_pages = staticmethod(LessonBuilder.merge_pages)
    owed_again = staticmethod(LessonBuilder.owed_again)

    def commit(self, instance: str, output: dict[str, Any], held: Any) -> dict[str, Any]:
        self.committed.append(output)
        lessons = [{"lesson": w["lesson"]["id"]} for w in output["judgement"]["lessons"]]
        return {"status": "success", "lessons": lessons, "new": output["new"]}


def test_a_target_on_the_last_page_is_found_after_an_interruption_without_rejudging(
    graph: GraphStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance = "pages-" + uuid.uuid4().hex
    builder = Builder()
    builder.crash_on = "L3"
    checked: list[list[tuple[str, int]]] = []
    monkeypatch.setattr(LessonGraph, "moved", lambda _, __, planned: checked.append(planned) or 0)
    request = LessonBuildCommand(notes=(NOTE,))

    def run(**delivery: bool) -> dict[str, Any]:
        how = Delivery("pages1", delivery.get("resolve", False), delivery.get("finish", False))
        return model_command(
            graph, instance, request, how, lambda: lesson_job(cast(Any, builder), instance, request)
        )

    with pytest.raises(RuntimeError):
        run()
    assert builder.drafted == ["L1", "L2"]
    looked = run(resolve=True)
    assert (looked["state"], looked["parts_saved"], looked["parts"]) == ("accepted", 2, 3)
    done = run(finish=True)
    assert builder.drafted == ["L1", "L2", "L3"]
    assert [w["lesson"]["id"] for w in builder.committed[0]["judgement"]["lessons"]] == ["L3"]
    assert builder.committed[0]["new"] == []
    assert done["lessons"] == [{"lesson": "L3"}]
    assert run(finish=True)["replayed"] is True
    assert builder.drafted == ["L1", "L2", "L3"] and len(builder.committed) == 1
    assert checked == [[("L1", 1), ("L2", 1), ("L3", 4)]]
