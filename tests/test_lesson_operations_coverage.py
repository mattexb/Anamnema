"""Lesson commands: a nomination needs verified sources, and a rebuild reaches the builder."""

from typing import Any

import pytest

from anamnema.lesson_builder import LessonBuilder
from anamnema.lesson_graph import LessonGraph
from anamnema.lesson_operations import LessonRequest, lesson_operation
from anamnema.lesson_policy import lesson_policy
from anamnema.setup_config import SetupError


class Rebuilder(LessonBuilder):
    """A builder that records the lesson it is asked to rebuild instead of calling a model."""

    def __init__(self) -> None:
        self.rebuilt: list[tuple[str, str]] = []

    def rebuild(self, instance: str, lesson: str) -> dict[str, Any]:
        self.rebuilt.append((instance, lesson))
        return {"status": "success", "lesson": lesson}


def test_a_counterexample_cannot_be_nominated_without_archive_access(graph: Any):
    request = LessonRequest(
        operation="against",
        lesson="lesson-one",
        note="note-one",
        condition="when the disk is full",
        reason="It failed again.",
    )
    lessongraph = LessonGraph(graph)
    request_policy = lesson_policy()
    with pytest.raises(SetupError, match="verified archive access"):
        lesson_operation(lessongraph, None, "fixture", request, request_policy)


def test_a_rebuild_goes_to_the_builder_with_the_lesson_id(graph: Any):
    builder = Rebuilder()
    request = LessonRequest(operation="rebuild", lesson="lesson-one")
    answer = lesson_operation(LessonGraph(graph), builder, "fixture", request, lesson_policy())
    assert answer == {"status": "success", "lesson": "lesson-one"}
    assert builder.rebuilt == [("fixture", "lesson-one")]


def test_generation_without_a_selected_model_is_refused(graph: Any):
    request = LessonRequest(operation="rebuild", lesson="lesson-one")
    fresh_graph = LessonGraph(graph)
    generation_policy = lesson_policy()
    with pytest.raises(SetupError, match="explicitly selected lesson model"):
        lesson_operation(fresh_graph, None, "fixture", request, generation_policy)
