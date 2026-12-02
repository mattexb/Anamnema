"""Topic placement refuses an absent exemplar and an oversized membership list."""

import uuid

import pytest
from test_graph import note

from anamnema.graph_store import MemoryDenied
from anamnema.graph_topics import GraphTopics
from anamnema.setup_config import SetupError


@pytest.fixture
def owner():
    return "topic-coverage-" + uuid.uuid4().hex


def test_a_note_that_does_not_exist_cannot_be_placed(graph, owner):
    graphtopics = GraphTopics(graph)
    with pytest.raises(MemoryDenied, match="absent or belongs to another assistant"):
        graphtopics.place(owner, "never-stored")


def test_a_note_of_another_owner_cannot_be_placed(graph, owner):
    graph.put(owner, (note(owner, "mine"),))
    topics = GraphTopics(graph)
    with pytest.raises(MemoryDenied, match="absent or belongs to another assistant"):
        topics.place(owner + "-other", "mine")


def test_more_joins_than_the_membership_bound_are_refused(graph, owner):
    graph.put(owner, (note(owner, "first"),))
    bound = graph.settings.topics.max_memberships
    joins = [(f"group-{index}", 0.5) for index in range(bound + 1)]
    topics = GraphTopics(graph)
    with pytest.raises(SetupError, match="exceed configured membership bound"):
        topics.join(owner, "first", joins)
