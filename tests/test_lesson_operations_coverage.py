"""Lesson commands: a nomination needs verified sources, and a build goes elsewhere."""

from typing import Any

import pytest

from anamnema.lesson_graph import LessonGraph
from anamnema.lesson_operations import LessonRequest, lesson_operation
from anamnema.lesson_policy import lesson_policy
from anamnema.setup_config import SetupError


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
        lesson_operation(lessongraph, "fixture", request, request_policy)


def test_generation_without_a_selected_model_is_refused(graph: Any):
    request = LessonRequest(operation="rebuild", lesson="lesson-one")
    fresh_graph = LessonGraph(graph)
    generation_policy = lesson_policy()
    with pytest.raises(SetupError, match="goes by build-lessons"):
        lesson_operation(fresh_graph, "fixture", request, generation_policy)
