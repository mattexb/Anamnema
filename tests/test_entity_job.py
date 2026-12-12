"""``link-entities`` on the service's entity model: the count writes nothing, an apply runs once
per request id, a crash after a batch is saved is finished without the model, and every effect
of a note edited meanwhile is held back: its links, the entity only it names, and a batch whose
unnamed proposal cannot be traced to a note."""

import argparse
from typing import Any

import pytest
from service_fixtures import graph_commands
from test_entity_link_graph import TEXT, _link, _links, _set_text, linked
from test_graph import note
from test_memory_workflow import memory_workflow as memory_workflow

from anamnema import model_jobs
from anamnema.entity_link_policy import entity_link_policy
from anamnema.entity_link_writer import EntityLinking, EntityProposal
from anamnema.graph_store import GraphStore
from anamnema.memory_client import NotSent
from anamnema.model_jobs import LinkEntitiesCommand, link_entities_command
from anamnema.remote_cli import run_remote, through_service
from anamnema.service_http import Delivery

__all__ = ["linked"]


class Writer:
    """A judge with a fixed answer; ``meanwhile`` runs after it answers, as a concurrent edit."""

    def __init__(self, answer: EntityLinking, meanwhile: Any = None) -> None:
        self.answer, self.meanwhile, self.calls = answer, meanwhile, 0
        self.policy, self.identity = entity_link_policy(), "fixture-entity-model"

    def judge(self, notes: list[dict[str, Any]], roster: Any) -> EntityLinking:
        self.calls += 1
        if self.meanwhile is not None:
            self.meanwhile()
        return self.answer


def args(instance: str, **fields: Any) -> argparse.Namespace:
    base = {"limit": 100, "apply": False, "model_file": None, "request_id": None, "finish": False}
    return argparse.Namespace(command="link-entities", instance=instance, **{**base, **fields})


def apply(graph: GraphStore, writer: Any, instance: str, request_id: str, **how: bool) -> Any:
    delivery = Delivery(request_id, how.get("resolve", False), how.get("finish", False))
    return link_entities_command(graph, writer, instance, LinkEntitiesCommand(apply=True), delivery)


def entities(graph: GraphStore, instance: str) -> list[str]:
    rows = graph.read(
        f"MATCH (e:{graph.settings.entity_label} {{instance:$i}}) RETURN e.name AS name "
        "ORDER BY name",
        i=instance,
    )
    return [row["name"] for row in rows]


def test_a_local_model_is_refused(linked: Any) -> None:
    owner, _, _ = linked
    assert through_service(args(owner)) and through_service(args(owner, apply=True))
    with pytest.raises(NotSent, match="--model-file cannot travel"):
        through_service(args(owner, apply=True, model_file="m.gguf"))


def test_the_count_through_the_service_writes_nothing(
    graph: GraphStore, linked: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, _, _ = linked
    client = graph_commands(graph, owner)

    def no_write(*_: Any) -> Any:
        raise AssertionError("the count wrote to the graph")

    monkeypatch.setattr(graph, "write", no_write)
    assert run_remote(args(owner), client)["due"] == 1


def test_an_apply_runs_once_on_the_service_model(graph: GraphStore, linked: Any) -> None:
    owner, _, _ = linked
    writer = Writer(EntityLinking((_link(),), (), (), "fixture-entity-model"))
    client = graph_commands(graph, owner, entity_writer=writer)
    done = run_remote(args(owner, apply=True), client)
    assert done["written"] == 1 and _links(graph, owner) == [{"name": "Andie", "settled": False}]
    _set_text(graph, owner, TEXT + " Again.")  # due again, so a new apply has work
    first = apply(graph, writer, owner, "ent1")
    calls = writer.calls
    assert apply(graph, writer, owner, "ent1") == {**first, "replayed": True}
    assert writer.calls == calls


def test_a_crash_after_the_batch_is_saved_finishes_without_the_model(
    graph: GraphStore, linked: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, _, _ = linked
    writer = Writer(EntityLinking((_link(),), (), (), "fixture-entity-model"))
    with monkeypatch.context() as patch:

        def dies(*_: Any) -> Any:
            raise RuntimeError("the service died after saving the batch")

        patch.setattr(model_jobs, "commit_linking", dies)
        with pytest.raises(RuntimeError):
            apply(graph, writer, owner, "ent2")
    looked = apply(graph, writer, owner, "ent2", resolve=True)
    assert looked == {"state": "accepted", "parts_saved": 1, "parts": 1, "result": None}
    calls = writer.calls
    done = apply(graph, writer, owner, "ent2", finish=True)
    assert writer.calls == calls and done["written"] == 1


def test_a_note_edited_meanwhile_gets_no_link_and_names_no_new_entity(
    graph: GraphStore, linked: Any
) -> None:
    owner, _, _ = linked
    named = _link(proposed=("Bram",))
    answer = EntityLinking((named,), (EntityProposal(name="Bram", type="person"),), (), "m")
    writer = Writer(answer, lambda: _set_text(graph, owner, "Retention is thirty days."))
    done = apply(graph, writer, owner, "ent3")
    call = done["calls"][0]
    assert call["stale"] == ["note-one"] and call["written"] == 0 and call["created"] == []
    assert _links(graph, owner) == [] and entities(graph, owner) == ["Andie"]


def test_an_unnamed_proposal_with_a_note_edited_meanwhile_defers_the_batch(
    graph: GraphStore, linked: Any
) -> None:
    owner, _, _ = linked
    answer = EntityLinking((_link(),), (EntityProposal(name="Cleo", type="person"),), (), "m")
    writer = Writer(answer, lambda: _set_text(graph, owner, "Retention is thirty days."))
    done = apply(graph, writer, owner, "ent4")
    assert done["status"] == "partial" and done["calls"][0]["deferred"] == ["note-one"]
    assert _links(graph, owner) == [] and entities(graph, owner) == ["Andie"]


def test_a_note_edited_after_the_request_is_left_out_of_its_draft(
    graph: GraphStore, linked: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, _, _ = linked
    writer = Writer(EntityLinking((_link(),), (), (), "fixture-entity-model"))
    with monkeypatch.context() as patch:

        def dies(*_: Any) -> Any:
            raise RuntimeError("accepted, then the service died before the model ran")

        patch.setattr(writer, "judge", dies)
        with pytest.raises(RuntimeError):
            apply(graph, writer, owner, "ent5")
    _set_text(graph, owner, "Retention is thirty days.")
    done = apply(graph, writer, owner, "ent5", finish=True)
    assert done["calls"][0]["changed_since_asked"] == ["note-one"] and done["written"] == 0


def second_note(graph: GraphStore, instance: str) -> None:
    """A second due note the model will leave unanswered."""
    graph.put(instance, (note(instance, "note-two", kind="fact", text="The office is upstairs."),))


def attempts(graph: GraphStore, instance: str, identity: str) -> int:
    (row,) = graph.read(
        f"MATCH (n:{graph.settings.note_label} {{instance:$i, note_id:$n}}) "
        "RETURN coalesce(n.entity_link_attempts, 0) AS tried",
        i=instance,
        n=identity,
    )
    return int(row["tried"])


def edit_two(graph: GraphStore, instance: str) -> None:
    graph.write(
        lambda tx: tx.run(
            f"MATCH (n:{graph.settings.note_label} {{instance:$i, note_id:'note-two'}}) "
            "SET n.text = 'The office moved downstairs.'",
            i=instance,
        ).consume()
    )


def test_an_unanswered_input_edited_meanwhile_defers_an_unnamed_proposal(
    graph: GraphStore, linked: Any
) -> None:
    """The model answers note-one only and proposes an entity no note names; note-two, given to
    the judge but left unanswered, changes during the call: the batch is deferred whole."""
    owner, _, _ = linked
    second_note(graph, owner)
    answer = EntityLinking((_link(),), (EntityProposal(name="Cleo", type="person"),), (), "m")
    writer = Writer(answer, lambda: edit_two(graph, owner))
    done = apply(graph, writer, owner, "ent6")
    assert done["status"] == "partial" and done["deferred"] == ["note-two"]
    assert done["written"] == 0 and done["created"] == []
    assert _links(graph, owner) == [] and entities(graph, owner) == ["Andie"]
    assert attempts(graph, owner, "note-two") == 0  # the changed note is not rotated


def test_the_same_answer_with_nothing_edited_proposes_and_rotates(
    graph: GraphStore, linked: Any
) -> None:
    owner, _, _ = linked
    second_note(graph, owner)
    answer = EntityLinking((_link(),), (EntityProposal(name="Cleo", type="person"),), (), "m")
    done = apply(graph, Writer(answer), owner, "ent7")
    assert done["status"] == "complete" and done["created"] == ["Cleo"] and done["written"] == 1
    assert entities(graph, owner) == ["Andie", "Cleo"]
    assert attempts(graph, owner, "note-two") == 1  # unanswered and unchanged: rotated


def test_an_unanswered_input_edited_meanwhile_is_reported_stale_and_not_rotated(
    graph: GraphStore, linked: Any
) -> None:
    owner, _, _ = linked
    second_note(graph, owner)
    answer = EntityLinking((_link(),), (), (), "m")
    done = apply(graph, Writer(answer, lambda: edit_two(graph, owner)), owner, "ent8")
    assert done["status"] == "partial" and done["stale"] == ["note-two"] and done["written"] == 1
    assert _links(graph, owner) == [{"name": "Andie", "settled": False}]
    assert attempts(graph, owner, "note-two") == 0
