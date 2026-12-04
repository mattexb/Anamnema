"""Actual graph-backed retrieval ordering, floors, paging and visible reranker degradation."""

import json
import uuid
from datetime import UTC, datetime

import pytest
from search_fixtures import SearchHTTP
from test_graph import check, note

from anamnema.graph_corrections import correct
from anamnema.memory_models import Outcome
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
    # the source project 0.14.0, a task (Matteo, 2026-12-03): the current note comes first; the
    # replaced one is only named, so no hook pushes it, and a past date still reads it.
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
