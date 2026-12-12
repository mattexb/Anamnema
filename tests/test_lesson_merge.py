"""Merging lessons that are one lesson."""

import json
from typing import Any

import pytest
from pydantic import JsonValue
from test_graph import note
from test_lesson_graph import document, tokens
from test_lesson_graph import lessons as lessons

from anamnema.archive_models import digest
from anamnema.concepts import load_vocabulary
from anamnema.lesson_merge import (
    MERGED,
    Merger,
    MergeServices,
    groups_of,
    lesson_merge_policy,
    merge_lessons,
    survivor_of,
)
from anamnema.lesson_models import LessonEpisode, LessonRoute
from anamnema.llama_provider import LlamaProvider
from anamnema.search_services import CPUEncoder
from anamnema.setup_config import SetupError

VECTOR = (1.0, 0.0, 0.0, 0.0)


class Provider(LlamaProvider):
    """A model that gives one fixed answer and records each prompt."""

    def __init__(self, answer: dict[str, Any]) -> None:
        self.identity = {"alias": "fixture-lesson-model"}
        self.answer, self.prompts = answer, []

    def generate(self, body: dict[str, JsonValue]) -> str:
        messages = body["messages"]
        assert isinstance(messages, list)
        first = messages[0]
        assert isinstance(first, dict)
        content = first["content"]
        assert isinstance(content, str)
        self.prompts.append(content)
        return json.dumps(self.answer)


class Encoder(CPUEncoder):
    def __init__(self) -> None:
        pass

    def encode(
        self, texts: list[str], passage: bool, *, subjects: list[str] | None = None
    ) -> tuple[tuple[float, ...], ...]:
        assert passage
        return tuple(VECTOR for _ in texts)


def _merge(**changes: Any) -> dict[str, Any]:
    item = {
        "lessons": ["L1", "L2"],
        "reason": "Both notes are about reading the source of retention (n1, n2).",
        "statement": "Read the retention source before relying on it.",
        "mechanism": "A guessed value loses the decision.",
        "routes": [
            {
                "condition": "Before using retention",
                "correction": "Read the source",
                "notes": ["n1"],
                "exception": False,
            },
            {
                "condition": "When the source says another value",
                "correction": "Follow the source",
                "notes": ["n2"],
                "exception": False,
            },
        ],
        "concepts": ["source-verification"],
        "severity": "normal",
        "status": "reviewed",
        "conflict": "",
        "discrepancies": [{"note": "n2", "reason": "The owner said thirty days, not fourteen."}],
    }
    return {**item, **changes}


@pytest.fixture
def two(lessons: Any) -> tuple[str, Any]:
    owner, graph = lessons
    graph.store.put(
        owner,
        (note(owner, "note-two", source_ids=("source-two",), text="Retention is thirty days."),),
    )
    graph.write(owner, document(), 0, tokens(owner, graph))
    second = document(
        id="lesson-two",
        statement="Verify retention in the original.",
        routes=(
            LessonRoute(
                condition="Before retention",
                correction="Open the original",
                notes=("note-two",),
                exception=False,
            ),
        ),
        episodes=(
            LessonEpisode(
                note="note-two",
                evidence="observed",
                event="event-two",
                event_reason="",
                records=("source-two",),
            ),
        ),
    )
    graph.write(owner, second, 0, tokens(owner, graph, ("note-two",)))
    return owner, graph


def _services(graph: Any, answer: dict[str, Any]) -> tuple[MergeServices, Provider]:
    provider = Provider(answer)
    merger = Merger(provider, lesson_merge_policy(), load_vocabulary())

    def rows(note_id: str) -> list[str]:
        return [f"owner: the words behind {note_id}"]

    return MergeServices(graph.store, Encoder(), merger, rows), provider


def test_groups_join_the_closest_pairs_within_the_limit() -> None:
    pairs = [("a", "b", 0.99), ("b", "c", 0.98), ("c", "d", 0.97), ("x", "y", 0.96)]
    assert groups_of(pairs, 3) == [["a", "b", "c"], ["x", "y"]]
    assert groups_of([("a", "b", 0.9)], 2) == [["a", "b"]]


def test_a_merge_keeps_one_lesson_with_every_episode_and_marks_the_other(two: Any) -> None:
    owner, graph = two
    services, provider = _services(graph, {"merges": [_merge()]})
    result = merge_lessons(services, owner)  # grouped by closeness: the vectors are equal
    assert result["groups_found"] == 1
    merged = result["calls"][0]["merges"][0]
    assert merged["kept"] == "lesson-one"
    assert merged["absorbed"] == ["lesson-two"]
    assert "owner: the words behind note-two" in provider.prompts[0]
    kept = graph.get(owner, "lesson-one")
    assert kept["statement"] == "Read the retention source before relying on it."
    assert {e["note"] for e in kept["episodes"]} == {"note-one", "note-two"}
    assert len(kept["history"]) == 1  # the earlier version kept
    gone = graph.get(owner, "lesson-two", current=False)
    assert gone["status"] == MERGED
    assert gone["merged_into"] == "lesson-one"
    assert "note-two" in gone["merge_reason"]
    links = graph.store.read(
        f"MATCH (n:{graph.store.settings.note_label} {{instance:$o, note_id:'note-two'}})"
        f"-[e:EPISODE_OF]->(l:{graph.store.settings.lesson_label}) "
        "RETURN l.lesson_id AS lesson, e.discrepancy AS discrepancy",
        o=owner,
    )
    assert [(r["lesson"], r["discrepancy"]) for r in links] == [
        ("lesson-one", "The owner said thirty days, not fourteen.")
    ]
    left = graph.store.read(
        f"MATCH (l:{graph.store.settings.lesson_label} {{id:$id}}) "
        "RETURN l.passage_vector IS NULL AS out",
        id=digest([owner, "lesson-two"]),
    )
    assert left[0]["out"]
    with pytest.raises(SetupError, match="already merged"):
        merge_lessons(services, owner, given=[["lesson-one", "lesson-two"]])


def test_a_dry_run_and_a_bad_answer_change_nothing(two: Any) -> None:
    owner, graph = two
    before = graph.get(owner, "lesson-one")
    services, _ = _services(graph, {"merges": [_merge()]})
    dry = merge_lessons(services, owner, given=[["lesson-one", "lesson-two"]], write=False)
    assert dry["calls"][0]["merges"][0]["kept"] == "lesson-one"
    assert not dry["calls"][0]["written"]
    assert graph.get(owner, "lesson-one")["revision"] == before["revision"]
    bad = {
        "merges": [
            _merge(lessons=["L1", "L9"]),
            _merge(lessons=["L1"]),
            _merge(
                routes=[{"condition": "c", "correction": "k", "notes": ["n7"], "exception": False}]
            ),
        ]
    }
    services, _ = _services(graph, bad)
    result = merge_lessons(services, owner, given=[["lesson-one", "lesson-two"]])
    problems = result["calls"][0]["problems"]
    assert any("unknown lessons" in p for p in problems)
    assert any("fewer than two" in p for p in problems)
    assert any("outside its lessons" in p for p in problems)
    # The third merge's only route cites an outside note, so no route is left: it is refused,
    # nothing is absorbed, and both lessons keep their routes.
    assert any("no route left" in p for p in problems)
    assert not result["calls"][0]["merges"]
    assert graph.get(owner, "lesson-two", current=False)["status"] != MERGED
    assert graph.get(owner, "lesson-one")["routes"] == before["routes"]


@pytest.mark.parametrize(
    ("older", "newer"),
    [
        ("2026-12-10T19:44:34.12Z", "2026-12-10T19:44:34.123Z"),
        ("2026-12-10T19:44:34Z", "2026-12-10T19:44:34.5Z"),
        ("2026-12-10T19:44:34.999999999Z", "2026-12-10T19:44:35Z"),
    ],
)
def test_the_survivor_is_the_older_lesson_by_time_not_by_text(older: str, newer: str) -> None:
    """The graph writes ``created_at`` without trailing fractional zeros, so its text order is
    not its time order; the survivor of an episode tie is the older lesson in time."""
    first = {"lesson_id": "zz-older", "episodes": ["e"], "created_at": older}
    second = {"lesson_id": "aa-newer", "episodes": ["e"], "created_at": newer}
    assert survivor_of([second, first]) == "zz-older"
    assert survivor_of([first, second]) == "zz-older"
