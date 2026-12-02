"""Regression for global index budgets starving an assistant's own candidates."""

import uuid

from test_graph import note

from anamnema.graph_nearest import owned_nearest, owned_rows
from anamnema.graph_search import GraphSearch
from anamnema.graph_topics import GraphTopics
from anamnema.memory_models import Piece


def test_note_and_word_candidates_widen_past_other_owners(graph):
    owner, other = "owned-" + uuid.uuid4().hex, "other-" + uuid.uuid4().hex
    graph.put(other, tuple(note(other, f"foreign-{i}", pieces=()) for i in range(30)))
    graph.put(owner, (note(owner, "mine", passage_vector=(0.99, 0.01, 0.0, 0.0), pieces=()),))
    search = GraphSearch(graph)
    assert [identity for identity, _ in search.meaning(owner, (1.0, 0.0, 0.0, 0.0), 6)] == ["mine"]
    assert search.words(owner, "fourteen", 6) == ["mine"]
    assert search.meaning("absent-" + owner, (1.0, 0.0, 0.0, 0.0), 6) == []


def test_piece_candidates_widen_past_other_owners(graph):
    owner, other = "piece-" + uuid.uuid4().hex, "other-" + uuid.uuid4().hex
    passage = (0.0, 0.0, 1.0, 0.0)
    graph.put(
        other,
        tuple(
            note(
                other,
                f"foreign-{i}",
                passage_vector=passage,
                pieces=(Piece(offset=10, vector=(1.0, 0.0, 0.0, 0.0)),),
            )
            for i in range(30)
        ),
    )
    graph.put(
        owner,
        (
            note(
                owner,
                "mine",
                passage_vector=passage,
                pieces=(Piece(offset=10, vector=(0.99, 0.01, 0.0, 0.0)),),
            ),
        ),
    )
    hits = GraphSearch(graph).meaning(owner, (1.0, 0.0, 0.0, 0.0), 6)
    assert [identity for identity, _ in hits] == ["mine"]
    assert hits[0][1] > 0.99


def test_topic_placement_reuses_owned_topic_past_foreign_exemplars(graph):
    owner, other = "topic-" + uuid.uuid4().hex, "other-" + uuid.uuid4().hex
    graph.put(other, tuple(note(other, f"foreign-{i}", pieces=()) for i in range(30)))
    foreign = GraphTopics(graph)
    for index in range(30):
        foreign.create(
            other,
            foreign.group_id(other, f"foreign-{index}"),
            f"foreign-{index}",
            (1.0, 0.0, 0.0, 0.0),
        )
    graph.put(owner, (note(owner, "exemplar", pieces=()), note(owner, "new", pieces=())))
    topics = GraphTopics(graph)
    own_group = topics.group_id(owner, "exemplar")
    topics.create(owner, own_group, "exemplar", (0.99, 0.01, 0.0, 0.0))
    # Fresh pass has no exemplar cache to hide an index-scoping error.
    result = GraphTopics(graph).place(owner, "new")
    assert result.joined == 1
    assert result.created == 0
    rows = graph.read(
        f"MATCH (n:{graph.settings.note_label} {{instance:$owner,note_id:'new'}})"
        f"-[:IN_GROUP]->(g:{graph.settings.group_label} {{group_type:'topic'}}) "
        "RETURN g.id AS id",
        owner=owner,
    )
    assert rows == [{"id": own_group}]


def test_owned_budget_growth_exhaustion_and_no_zero_budget_io():
    rows = [{"id": str(i), "score": 1.0 - i / 100, "mine": i >= 20} for i in range(22)]
    calls = []

    def fetch(limit):
        """What an ``owned_rows`` statement answers: the count and at most ``keep`` own rows."""
        calls.append(limit)
        seen = rows[:limit]
        owned = [{"id": row["id"], "score": row["score"]} for row in seen if row["mine"]]
        return [{"seen": len(seen), "owned": owned}]

    assert [row["id"] for row in owned_nearest(fetch, 2)] == ["20", "21"]
    assert calls == [2, 8, 32]
    calls.clear()
    assert owned_nearest(fetch, 0) == []
    assert calls == []
    assert [row["id"] for row in owned_nearest(fetch, 5)] == ["20", "21"]


def test_the_owner_filter_runs_inside_one_wrapped_statement():
    statement = owned_rows(
        "CYPHER 25 MATCH (l:Lesson) SEARCH l IN (VECTOR INDEX lesson_passage FOR $vector "
        "LIMIT $budget) SCORE AS score "
        "RETURN l.lesson_id AS id, score, l.instance=$instance AS mine"
    )
    assert statement.startswith("CYPHER 25\nCALL () {\nMATCH (l:Lesson)")
    assert statement.count("CYPHER 25") == 1
    assert "collect(CASE WHEN mine" in statement
    assert "owned[..$keep]" in statement


def test_a_small_assistant_gets_back_only_its_own_rows(graph, monkeypatch):
    """the source project, 2026-11-30: an assistant with ten notes beside one with 43,000 widened to the
    whole index and every foreign row came back each round. Now each round brings back one row
    holding at most ``count`` own results, whatever the crowd."""
    owner, other = "small-" + uuid.uuid4().hex, "crowd-" + uuid.uuid4().hex
    graph.put(other, tuple(note(other, f"foreign-{i}", pieces=()) for i in range(300)))
    graph.put(owner, (note(owner, "mine", passage_vector=(0.99, 0.01, 0.0, 0.0), pieces=()),))
    answers = []
    original = graph.read

    def recording(statement, **params):
        rows = original(statement, **params)
        if "CALL ()" in statement:
            answers.append(rows)
        return rows

    monkeypatch.setattr(graph, "read", recording)
    search = GraphSearch(graph)
    assert [identity for identity, _ in search.meaning(owner, (1.0, 0.0, 0.0, 0.0), 6)] == ["mine"]
    assert search.words(owner, "fourteen", 6) == ["mine"]
    assert answers
    assert all(len(rows) == 1 and len(rows[0]["owned"]) <= 6 for rows in answers)
    assert all(item["id"] == "mine" for rows in answers for item in rows[0]["owned"])
