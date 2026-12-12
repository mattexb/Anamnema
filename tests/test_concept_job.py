"""``link-concepts`` on the service's linking model: the counts and a judge-only run write
nothing, an apply runs once per request id, a crash after a batch is saved is finished without
the model, and a note edited meanwhile is never linked on its old text."""

import argparse
from dataclasses import replace
from typing import Any

import pytest
from service_fixtures import graph_commands
from test_concept_link_cli_coverage import PROPOSAL, linker
from test_concept_link_graph import owner as owner

from anamnema import model_jobs
from anamnema.concept_store import ConceptStore
from anamnema.graph_store import GraphStore, MemoryConflict, StoreUnavailable, query
from anamnema.memory_client import NotSent
from anamnema.model_jobs import LinkConceptsCommand, link_concepts_command
from anamnema.remote_cli import run_remote, through_service
from anamnema.service_http import Delivery
from anamnema.setup_config import SetupError

__all__ = ["owner"]

ANSWER = {
    "links": {"n1": ["log-rotation"], "n2": ["code-quality-gate"]},
    "proposed": {"log-rotation": PROPOSAL},
}


def args(instance: str, **fields: Any) -> argparse.Namespace:
    base = {
        "pending": True,
        "no_fit": False,
        "notes": None,
        "status": False,
        "limit": 200,
        "apply": False,
        "model_file": None,
        "vocabulary": None,
        "request_id": None,
        "finish": False,
    }
    return argparse.Namespace(command="link-concepts", instance=instance, **{**base, **fields})


def apply(graph: GraphStore, judge: Any, instance: str, request_id: str, **how: bool) -> Any:
    request = LinkConceptsCommand(pending=True, apply=True)
    delivery = Delivery(request_id, how.get("resolve", False), how.get("finish", False))
    return link_concepts_command(graph, (judge, None), instance, request, delivery)


def edit(graph: GraphStore, instance: str, note: str) -> None:
    graph.write(
        lambda tx: query(
            tx,
            f"MATCH (n:{graph.settings.note_label} {{instance:$i, note_id:$n}}) "
            "SET n.text = n.text + ' Edited.'",
            i=instance,
            n=note,
        )
    )


def test_a_local_model_or_concept_list_is_refused(owner: str) -> None:
    assert through_service(args(owner))
    with pytest.raises(NotSent, match="--model-file cannot travel"):
        through_service(args(owner, model_file="m.gguf"))
    with pytest.raises(NotSent, match="--vocabulary cannot travel"):
        through_service(args(owner, vocabulary="concepts.json"))


def test_a_judge_only_run_on_the_service_writes_nothing_at_all(
    graph: GraphStore, owner: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    judge, model = linker(ANSWER)
    client = graph_commands(graph, owner, linker=judge)

    def no_write(*_: Any) -> Any:
        raise AssertionError("a judge-only run wrote to the graph")

    monkeypatch.setattr(graph, "write", no_write)
    done = run_remote(args(owner), client)
    assert done["mode"] == "dry-run" and done["notes"] == 2 and len(model.prompts) == 1
    counted = run_remote(args(owner, pending=False, status=True), client)
    assert "counts" in counted


def test_an_apply_runs_once_on_the_service_model(graph: GraphStore, owner: str) -> None:
    judge, model = linker(ANSWER)
    client = graph_commands(graph, owner, linker=judge)
    done = run_remote(args(owner, apply=True), client)
    assert done["calls"][0]["written"] == 2
    assert [row["name"] for row in ConceptStore(graph).proposed(owner)] == ["log-rotation"]
    first = apply(graph, judge, owner, "link1")
    prompts = len(model.prompts)
    assert apply(graph, judge, owner, "link1") == {**first, "replayed": True}
    assert len(model.prompts) == prompts


def test_a_crash_after_the_batch_is_saved_finishes_without_the_model(
    graph: GraphStore, owner: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    judge, model = linker(ANSWER)
    with monkeypatch.context() as patch:

        def dies(*_: Any) -> Any:
            raise RuntimeError("the service died after saving the batch")

        patch.setattr(model_jobs, "write_batch", dies)
        with pytest.raises(RuntimeError):
            apply(graph, judge, owner, "link2")
    looked = apply(graph, judge, owner, "link2", resolve=True)
    assert looked == {"state": "accepted", "parts_saved": 1, "parts": 1, "result": None}
    prompts = len(model.prompts)
    done = apply(graph, judge, owner, "link2", finish=True)
    assert len(model.prompts) == prompts and done["calls"][0]["written"] == 2


def note_row(graph: GraphStore, instance: str, note: str) -> dict[str, Any]:
    (row,) = graph.read(
        f"MATCH (n:{graph.settings.note_label} {{instance:$i, note_id:$n}}) "
        f"OPTIONAL MATCH (n)-[:APPLIES_WHEN]->(c:{graph.settings.concept_label}) "
        "RETURN n.kind AS kind, n.kind_was AS was, collect(c.name) AS concepts",
        i=instance,
        n=note,
    )
    return dict(row)


def edited_during(judge: Any, graph: GraphStore, instance: str, note: str) -> Any:
    asked = judge.link

    def edited_meanwhile(*given: Any) -> Any:
        found = asked(*given)
        edit(graph, instance, note)  # same kind, another meaning
        return found

    return edited_meanwhile


def test_a_batch_with_a_proposal_and_a_note_edited_meanwhile_is_deferred_whole(
    graph: GraphStore, owner: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    answer = {
        **ANSWER,
        # Whichever label the rule note has, its kind check asks for a design.
        "kinds": {
            "n1": {"kind": "design", "why": "the assistant proposed it"},
            "n2": {"kind": "design", "why": "the assistant proposed it"},
        },
    }
    judge, _ = linker(answer)
    monkeypatch.setattr(judge, "link", edited_during(judge, graph, owner, "rule-one"))
    done = apply(graph, judge, owner, "link3")
    call = done["calls"][0]
    assert done["status"] == "partial" and call["deferred"] == ["rule-one"]
    assert call["written"] == 0 and call["relabelled"] == 0 and call["lessons_bound"] == {}
    assert ConceptStore(graph).proposed(owner) == []  # the proposal is not published
    for note in ("rule-one", "fail-one"):
        row = note_row(graph, owner, note)
        assert row["was"] is None and row["concepts"] == []  # kind and links untouched
    assert note_row(graph, owner, "rule-one")["kind"] == "rule"


def test_a_note_edited_meanwhile_is_neither_linked_nor_relabelled(
    graph: GraphStore, owner: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    answer = {
        "links": {"n1": ["code-quality-gate"], "n2": ["code-quality-gate"]},
        "proposed": {},
        # Whichever label the rule note has, its kind check asks for a design.
        "kinds": {
            "n1": {"kind": "design", "why": "the assistant proposed it"},
            "n2": {"kind": "design", "why": "the assistant proposed it"},
        },
    }
    judge, _ = linker(answer)
    monkeypatch.setattr(judge, "link", edited_during(judge, graph, owner, "rule-one"))
    done = apply(graph, judge, owner, "link5")
    call = done["calls"][0]
    assert call["stale"] == ["rule-one"] and call["written"] == 1 and call["relabelled"] == 0
    edited = note_row(graph, owner, "rule-one")
    assert (edited["kind"], edited["was"], edited["concepts"]) == ("rule", None, [])
    assert note_row(graph, owner, "fail-one")["concepts"] == ["code-quality-gate"]


def test_a_note_edited_after_the_request_is_left_out_of_its_draft(
    graph: GraphStore, owner: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    judge, _ = linker(ANSWER)
    with monkeypatch.context() as patch:

        def dies(*_: Any) -> Any:
            raise RuntimeError("accepted, then the service died before the model ran")

        patch.setattr(model_jobs, "judge_batch", dies)
        with pytest.raises(RuntimeError):
            apply(graph, judge, owner, "link4")
    edit(graph, owner, "rule-one")
    done = apply(graph, judge, owner, "link4", finish=True)
    assert done["calls"][0]["changed_since_asked"] == ["rule-one"]


def test_the_same_answer_relabels_the_rule_when_nothing_changed(
    graph: GraphStore, owner: str
) -> None:
    """The kind check the edit test refuses does land on an unchanged note."""
    answer = {
        "links": {"n1": ["code-quality-gate"], "n2": ["code-quality-gate"]},
        "proposed": {},
        "kinds": {
            "n1": {"kind": "design", "why": "the assistant proposed it"},
            "n2": {"kind": "design", "why": "the assistant proposed it"},
        },
    }
    judge, _ = linker(answer)
    done = apply(graph, judge, owner, "link7")
    assert done["calls"][0]["relabelled"] == 1
    assert note_row(graph, owner, "rule-one")["kind"] == "design"


def test_a_store_outage_while_judging_leaves_the_request_resumable(
    graph: GraphStore, owner: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A store that cannot answer is not saved as the batch's error: the request stays accepted
    with nothing saved, and finish after recovery links."""
    judge, _ = linker(ANSWER)
    with monkeypatch.context() as patch:

        def unreachable(*_: Any) -> Any:
            raise StoreUnavailable("the store did not answer")

        patch.setattr(model_jobs, "judge_batch", unreachable)
        with pytest.raises(StoreUnavailable):
            apply(graph, judge, owner, "link8")
    looked = apply(graph, judge, owner, "link8", resolve=True)
    assert looked == {"state": "accepted", "parts_saved": 0, "parts": 1, "result": None}
    done = apply(graph, judge, owner, "link8", finish=True)
    assert done["status"] == "complete" and done["calls"][0]["written"] == 2


def _accepted_then_died(graph: GraphStore, judge: Any, owner: str, request_id: str) -> None:
    """The request accepted and its model never run: the service stopped first."""
    with pytest.MonkeyPatch.context() as patch:

        def dies(*_: Any) -> Any:
            raise RuntimeError("accepted, then the service died before the model ran")

        patch.setattr(model_jobs, "judge_batch", dies)
        with pytest.raises(RuntimeError):
            apply(graph, judge, owner, request_id)


def test_a_batch_whose_every_note_changed_asks_nothing_and_writes_nothing(
    graph: GraphStore, owner: str
) -> None:
    judge, _ = linker(ANSWER)
    _accepted_then_died(graph, judge, owner, "link9")
    for note in ("rule-one", "fail-one"):
        edit(graph, owner, note)
    done = apply(graph, judge, owner, "link9", finish=True)
    call = done["calls"][0]
    assert sorted(call["changed_since_asked"]) == ["fail-one", "rule-one"]
    assert "error" not in call
    assert note_row(graph, owner, "fail-one")["concepts"] == []


def test_a_judge_that_fails_on_a_batch_is_recorded_as_its_error(
    graph: GraphStore, owner: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    judge, _ = linker(ANSWER)

    def refused(*_: Any) -> Any:
        raise SetupError("the linking model gave no valid answer")

    monkeypatch.setattr(model_jobs, "judge_batch", refused)
    done = apply(graph, judge, owner, "link10")
    assert done["status"] == "partial"
    assert done["calls"][0]["error"] == "the linking model gave no valid answer"
    assert done["calls"][0]["error_details"] == {"kind": "SetupError"}


def test_a_concept_list_changed_since_the_request_applies_nothing(
    graph: GraphStore, owner: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    judge, _ = linker(ANSWER)
    _accepted_then_died(graph, judge, owner, "link11")
    current = model_jobs.load_vocabulary()
    monkeypatch.setattr(
        model_jobs, "load_vocabulary", lambda: replace(current, version=current.version + "-next")
    )
    with pytest.raises(MemoryConflict, match="concept list changed"):
        apply(graph, judge, owner, "link11", finish=True)
    assert note_row(graph, owner, "fail-one")["concepts"] == []
