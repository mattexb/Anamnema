"""Lesson search refusals, the pair floor, and a graph batch larger than its bound."""

import uuid
from typing import Any

import pytest

from anamnema.graph_store import GraphStore, query
from anamnema.lesson_search import LessonSearch
from anamnema.setup_config import SetupError


def lessons(graph: Any, owner: str, vectors: dict[str, list[float]]) -> None:
    rows = [
        {
            "id": f"{owner}:{name}",
            "lesson_id": name,
            "instance": owner,
            "valid": True,
            "passage_vector": vector,
        }
        for name, vector in vectors.items()
    ]
    graph.write(
        lambda tx: query(
            tx, f"UNWIND $rows AS row CREATE (l:{graph.settings.lesson_label}) SET l=row", rows=rows
        )
    )


def test_search_needs_an_owner_and_a_count_inside_the_bound(graph: Any) -> None:
    search = LessonSearch(graph)
    vector = (1.0, 0.0, 0.0, 0.0)
    for owner, count in (("", 3), ("owner", 0), ("owner", graph.settings.max_items + 1)):
        with pytest.raises(SetupError, match="requires bounded count and assistant instance"):
            search.candidates(owner, vector, count)


def test_the_pair_floor_must_be_between_zero_and_one(graph: Any) -> None:
    for floor in (-0.1, 1.5):
        target_1 = LessonSearch(graph)
        with pytest.raises(SetupError, match="floor must be between zero and one"):
            target_1.pairs("owner", 1, floor)


def test_neighbours_below_the_floor_make_no_pair(graph: Any) -> None:
    owner = "pairs-" + uuid.uuid4().hex
    lessons(graph, owner, {"a": [1.0, 0.0, 0.0, 0.0], "b": [0.0, 1.0, 0.0, 0.0]})
    search = LessonSearch(graph)
    assert search.pairs(owner, 1, 0.99) == []
    assert [(a, b) for a, b, _ in search.pairs(owner, 1, 0.0)] == [("a", "b")]


def test_more_lessons_than_the_graph_batch_bound_are_refused(graph: Any) -> None:
    owner = "bound-" + uuid.uuid4().hex
    lessons(graph, owner, {name: [1.0, 0.0, 0.0, 0.0] for name in ("a", "b", "c")})
    narrow = GraphStore(graph.driver, graph.settings.model_copy(update={"max_items": 2}))
    target = LessonSearch(narrow)
    with pytest.raises(SetupError, match="exceeds configured graph batch bound"):
        target.pairs(owner, 1, 0.5)
