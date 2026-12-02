"""Graph full-text search: a blank question and the bounds on the count."""

import uuid
from typing import Any

import pytest

from anamnema.graph_search import GraphSearch
from anamnema.setup_config import SetupError


def test_a_blank_question_has_no_text_candidates(graph: Any):
    assert GraphSearch(graph).words("fixture-" + uuid.uuid4().hex, "   ", 5) == []


@pytest.mark.parametrize("instance,count", [("", 5), ("fixture", 0), ("fixture", 10**9)])
def test_the_instance_and_count_are_bounded_before_any_query(graph: Any, instance: str, count: int):
    target = GraphSearch(graph)
    with pytest.raises(SetupError, match="exceeds configured limit"):
        target.words(instance, "retention", count)
