"""Actual graph-backed retrieval ordering, floors, paging and visible reranker degradation."""

import json
import uuid
from datetime import UTC, datetime

import pytest
from search_fixtures import SearchHTTP
from test_graph import check, note

from anamnema.graph_corrections import correct
from anamnema.graph_store import GraphStore
from anamnema.memory_models import Facet, Outcome
from anamnema.retrieval import Retriever
from anamnema.retrieval_config import load_retrieval
from anamnema.search_log import write_search
from anamnema.search_services import CPUReranker, LocalJSON, load_search_services
from anamnema.setup_config import Endpoint, SetupError


def test_budget_pages_do_not_lose_notes(graph):
    instance = "pages-" + uuid.uuid4().hex
    proposals = tuple(
        note(instance, f"note-{i}", text=f"Retention fourteen days variant {i}.") for i in range(5)
    )
    graph.put(instance, proposals)
    settings = load_retrieval().model_copy(
        update={"rerank_enabled": False, "page": 2, "header_tokens": 40}
    )
    retrieval = Retriever(graph, settings)
    found = []
    for page in range(1, 7):
        result = retrieval.recall(instance, "fourteen", (1.0, 0.0, 0.0, 0.0), page=page)
        found.extend(row["id"] for row in result["notes"])
        if not result["more"]:
            break
    assert len(found) == len(set(found)) == 5
    assert set(found) == {proposal.id for proposal in proposals}


def test_wrong_floor_and_historical_cutoff(graph):
    instance = "floors-" + uuid.uuid4().hex
    graph.put(instance, (note(instance, said_at="2026-01-02T00:00:00Z"),))
    retrieval = Retriever(graph, load_retrieval().model_copy(update={"rerank_enabled": False}))
    assert retrieval.recall(instance, "fourteen", (1.0, 0.0, 0.0, 0.0))["notes"]
    past = retrieval.recall(
        instance, "fourteen", (1.0, 0.0, 0.0, 0.0), at=datetime(2026, 1, 1, tzinfo=UTC)
    )
    assert past["notes"] == []
    assert "archive itself was not searched" in past["answer"]
    correct(graph, instance, check(outcome=Outcome.WRONG))
    assert retrieval.recall(instance, "fourteen", (1.0, 0.0, 0.0, 0.0))["notes"] == []
    naive_cutoff = datetime(2026, 1, 1)
    with pytest.raises(SetupError, match="timezone"):
        retrieval.recall(instance, "fourteen", (1.0, 0.0, 0.0, 0.0), at=naive_cutoff)


def test_rerank_moves_low_scores_to_next_page_and_failure_keeps_order(graph):
    instance = "rerank-" + uuid.uuid4().hex
    graph.put(
        instance,
        tuple(note(instance, f"n-{i}", text=f"Retention fourteen variant {i}.") for i in range(4)),
    )
    with SearchHTTP() as server:
        policy = load_search_services()
        transport = LocalJSON(
            Endpoint(host="127.0.0.1", port=server.server.server_port),
            policy,
            "fixture-search-token",
            1.0,
        )
        settings = load_retrieval().model_copy(update={"rerank_keep_within": 0.1})
        retrieval = Retriever(graph, settings, CPUReranker(transport))
        first = retrieval.recall(instance, "fourteen", (1.0, 0.0, 0.0, 0.0))
        second = retrieval.recall(instance, "fourteen", (1.0, 0.0, 0.0, 0.0), page=2)
        assert first["rerank"] == {"status": "reranked", "kept": 1}
        assert len(first["notes"]) == 1
        assert len(second["notes"]) == 3
        assert len({n["id"] for n in first["notes"] + second["notes"]}) == 4
        server.override["/v1/rerank"] = {"results": []}
        failed = retrieval.recall(instance, "fourteen", (1.0, 0.0, 0.0, 0.0))
        baseline = Retriever(graph, settings.model_copy(update={"rerank_enabled": False})).recall(
            instance, "fourteen", (1.0, 0.0, 0.0, 0.0)
        )
        assert failed["rerank"]["status"] == "failed"
        assert failed["rerank"]["reason"]
        assert failed["notes"] == baseline["notes"]


def _records(folder):
    """The search records written under the folder, oldest first."""
    return [
        json.loads(line)
        for day in sorted(folder.glob("*.jsonl"))
        for line in day.read_text(encoding="utf-8").splitlines()
    ]


def test_search_record_is_off_by_default(graph, tmp_path):
    """The owner's rule, 2026-12-01: recording searches is a debug switch, shipped off."""
    instance = "record-off-" + uuid.uuid4().hex
    graph.put(instance, (note(instance),))
    shipped = load_retrieval()
    assert shipped.record_searches is False
    settings = shipped.model_copy(
        update={"rerank_enabled": False, "searches": str(tmp_path / "searches")}
    )
    assert Retriever(graph, settings).recall(instance, "fourteen", (1.0, 0.0, 0.0, 0.0))["notes"]
    assert not (tmp_path / "searches").exists()


def test_search_record_keeps_the_first_page_before_and_after_the_cut(graph, tmp_path):
    instance = "record-on-" + uuid.uuid4().hex
    graph.put(
        instance,
        tuple(note(instance, f"n-{i}", text=f"Retention fourteen variant {i}.") for i in range(4)),
    )
    folder = tmp_path / "searches"
    with SearchHTTP() as server:
        transport = LocalJSON(
            Endpoint(host="127.0.0.1", port=server.server.server_port),
            load_search_services(),
            "fixture-search-token",
            1.0,
        )
        settings = load_retrieval().model_copy(
            update={
                "rerank_keep_within": 0.1,
                "record_searches": True,
                "searches": str(folder),
                "search_question_characters": 4,
            }
        )
        first = Retriever(graph, settings, CPUReranker(transport)).recall(
            instance, "fourteen", (1.0, 0.0, 0.0, 0.0)
        )
    (record,) = _records(folder)
    assert record["instance"] == instance
    assert record["question"] == "four"
    assert record["question_characters"] == len("fourteen")
    assert sorted(record["first_page"]) == sorted(i for i, _ in record["candidates"])
    assert record["rerank"]["kept"] == 1
    assert [i for i, _ in record["rerank"]["order"]][:1] == record["delivered"]
    assert record["delivered"] == [n["id"] for n in first["notes"]]
    assert oct(next(folder.glob("*.jsonl")).stat().st_mode & 0o777) == "0o600"


def test_an_unwritable_search_folder_is_logged_not_raised(tmp_path, caplog):
    blocked = tmp_path / "file"
    blocked.write_text("not a folder", encoding="utf-8")
    write_search(blocked, {"question": "q"})
    assert "search record not written" in caplog.text


def test_about_now_a_replaced_note_is_one_line_and_a_past_date_reads_it_whole(graph):
    # the current note comes first; the replaced one is only named, so no hook pushes it, and a past
    # date still reads it.
    instance = "replaced-" + uuid.uuid4().hex
    old = note(instance, "note-one", text="Retention is seven days. " + "x" * 300)
    new = note(instance, "note-two", text="Retention is fourteen days.")
    graph.put(instance, (old, new))
    outdated = check(outcome=Outcome.OUTDATED, superseded_by="note-two")
    correct(graph, instance, outdated)
    retrieval = Retriever(graph, load_retrieval().model_copy(update={"rerank_enabled": False}))
    now = retrieval.recall(instance, "retention", (1.0, 0.0, 0.0, 0.0))
    assert [row["id"] for row in now["notes"]] == ["note-two"]
    (line,) = now["replaced"]
    assert line.startswith("replaced 20") and " by note-two: Retention is seven days. x" in line
    assert line.endswith("… [note-one]") and len(line) < len(old.text)
    later = datetime.now(UTC)
    past = retrieval.recall(instance, "retention", (1.0, 0.0, 0.0, 0.0), at=later)
    assert {row["id"] for row in past["notes"]} == {"note-one", "note-two"}
    assert "replaced" not in past


def test_subject_extras_join_a_search_by_hand_after_its_first_page(graph):
    instance = "subjects-" + uuid.uuid4().hex
    best = note(instance, "best", text="Retention is fourteen days.")
    named = note(
        instance,
        "named",
        text="The cleanup job keeps old copies.",
        query_vector=(0.8, 0.6, 0.0, 0.0),
        passage_vector=(0.8, 0.6, 0.0, 0.0),
    )
    graph.put(instance, (best, named))
    graph.write(
        lambda tx: tx.run(
            f"MATCH (n:{graph.settings.note_label} {{instance:$instance, note_id:'named'}}) "
            "SET n.subject='zebra archive retention'",
            instance=instance,
        ).consume()
    )
    base = load_retrieval().model_copy(update={"rerank_enabled": False, "page": 1})
    question = "fourteen zebra"
    without = Retriever(graph, base).recall(instance, question, (1.0, 0.0, 0.0, 0.0))
    assert [row["id"] for row in without["notes"]] == ["best"]
    with_extras = Retriever(graph, base.model_copy(update={"subject_extras": 1}))
    first = with_extras.recall(instance, question, (1.0, 0.0, 0.0, 0.0))
    assert [row["id"] for row in first["notes"]] == ["best", "named"]
    assert not first["more"]  # the note moved up left its later page
    hook = with_extras.recall(instance, question, (1.0, 0.0, 0.0, 0.0), floor=0.79)
    assert [row["id"] for row in hook["notes"]] == ["best"]


def test_a_name_holding_more_notes_than_a_search_may_read_still_answers(graph):
    instance = "named-" + uuid.uuid4().hex
    graph.put(
        instance,
        tuple(
            note(instance, f"note-{i}", text=f"Retention variant {i} is fourteen days.")
            for i in range(12)
        ),
    )
    small = GraphStore(graph.driver, graph.settings.model_copy(update={"max_items": 8}))
    settings = load_retrieval().model_copy(
        update={
            "rerank_enabled": False,
            "vector_candidates": 2,
            "vector_oversample": 1,
            "text_candidates": 2,
            "pool": 2,
            "meaning_pool": 2,
        }
    )
    found = Retriever(small, settings).recall(
        instance,
        "fourteen",
        (1.0, 0.0, 0.0, 0.0),
        facets=(Facet(kind="project", value="fixture-project"),),
    )
    assert found["notes"]


def test_subject_extras_skip_a_repeat_stop_at_their_count_and_leave_a_full_page(graph):
    instance = "subjects-" + uuid.uuid4().hex
    near = (0.8, 0.6, 0.0, 0.0)
    graph.put(
        instance,
        (
            note(instance, "best", text="Retention is fourteen days."),
            note(
                instance,
                "twin",
                text="Retention is fourteen days.",
                query_vector=near,
                passage_vector=near,
            ),
            note(
                instance,
                "one",
                text="The cleanup job keeps old copies.",
                query_vector=near,
                passage_vector=near,
            ),
            note(
                instance,
                "two",
                text="The archive keeps yearly copies.",
                query_vector=near,
                passage_vector=near,
            ),
        ),
    )
    graph.write(
        lambda tx: tx.run(
            f"MATCH (n:{graph.settings.note_label} {{instance:$instance}}) "
            "WHERE n.note_id IN ['twin','one','two','best'] SET n.subject='zebra archive'",
            instance=instance,
        ).consume()
    )
    base = load_retrieval().model_copy(update={"rerank_enabled": False, "page": 1})
    extras = Retriever(graph, base.model_copy(update={"subject_extras": 1}))
    first = extras.recall(instance, "fourteen zebra", (1.0, 0.0, 0.0, 0.0))
    ids = [row["id"] for row in first["notes"]]
    assert ids[0] == "best"
    assert "twin" not in ids  # the same words as a note already on the page
    assert len(ids) == 2  # one extra, however many the subject names
    roomy = base.model_copy(update={"subject_extras": 2, "page": 10})
    whole = Retriever(graph, roomy).recall(instance, "fourteen zebra", (1.0, 0.0, 0.0, 0.0))
    assert len(whole["notes"]) == len({row["id"] for row in whole["notes"]})


def test_subject_extras_add_nothing_already_shown_and_stop_at_their_count(graph, monkeypatch):
    from anamnema import retrieval

    finder = Retriever(graph, load_retrieval())

    def ordered(_instance, wanted, place, _at):
        return [(0.9, place[i], {"id": i, "text": f"text {i}"}) for i in wanted], []

    monkeypatch.setattr(finder, "_ordered_candidates", ordered)
    monkeypatch.setattr(retrieval, "entity_types", lambda *_args: {})
    monkeypatch.setattr(finder, "_header", lambda note, *_args: dict(note))
    pages = [[{"id": "a", "text": "text a"}], [{"id": "b", "text": "text b"}]]
    similarity = {"a": 0.9, "b": 0.9, "c": 0.9}
    assert finder._add_by_subject("i", pages, ["a"], similarity, 2, None) == pages
    one = finder._add_by_subject("i", pages, ["b", "c"], similarity, 1, None)
    assert one == [[*pages[0], {"id": "b", "text": "text b"}]]
    every = finder._add_by_subject("i", pages, ["b", "c"], similarity, 5, None)
    assert [h["id"] for h in every[0]] == ["a", "b", "c"]
