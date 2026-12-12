"""``name-notes --apply`` on the service's naming model: a client with no model, once per
request id, a crash after a batch is saved resumed without calling the model again, and a note
rewritten during the model call left unnamed."""

import argparse
from typing import Any

import pytest
from service_fixtures import graph_commands
from test_memory_workflow import memory_workflow as memory_workflow
from test_naming_workflow import answer, naming_workflow

from anamnema.graph_corrections import correct
from anamnema.memory_client import NotSent
from anamnema.memory_models import Correction, Outcome, Rewrite
from anamnema.model_jobs import NamingCommand, model_command, naming_job
from anamnema.naming_builder import NamingBuilder
from anamnema.remote_cli import run_remote, through_service
from anamnema.service_http import Delivery

__all__ = ["memory_workflow", "naming_workflow"]


def name(engine: Any, builder: Any, owner: str, identity: str, request_id: str, **how: bool) -> Any:
    request = NamingCommand(notes=(identity,))
    delivery = Delivery(request_id, how.get("resolve", False), how.get("finish", False))
    return model_command(
        engine.store, owner, request, delivery, lambda: naming_job(builder, owner, request)
    )


def command(owner: str, **fields: Any) -> argparse.Namespace:
    base = {
        "note": None,
        "pending": False,
        "sample": None,
        "seed": 0,
        "apply": True,
        "model_file": None,
        "request_id": None,
        "finish": False,
    }
    return argparse.Namespace(command="name-notes", instance=owner, **{**base, **fields})


def test_a_client_with_no_model_names_notes_on_the_service_once(naming_workflow: Any) -> None:
    owner, _, engine, identity, model, builder = naming_workflow
    args = command(owner, note=[identity])
    assert through_service(args)
    assert not through_service(command(owner, note=[identity], apply=False))
    with pytest.raises(NotSent, match="--model-file cannot travel"):
        through_service(command(owner, note=[identity], model_file="m.gguf"))
    with pytest.raises(Exception, match="no model for this build"):
        run_remote(args, graph_commands(engine.store, owner))  # a service with no naming model
    answer(model)
    done = run_remote(args, graph_commands(engine.store, owner, naming=builder))
    assert done["stored"] == 1 and engine.store.note(owner, identity)["subject_state"] == "named"
    answer(model)
    first = name(engine, builder, owner, identity, "name1")
    calls = len(model.calls)
    assert name(engine, builder, owner, identity, "name1") == {**first, "replayed": True}
    assert len(model.calls) == calls


def test_a_crash_after_the_batch_is_saved_finishes_without_the_model(
    naming_workflow: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, _, engine, identity, model, builder = naming_workflow
    answer(model)
    with monkeypatch.context() as patch:

        def dies(*_: Any) -> Any:
            raise RuntimeError("the service died after saving the batch")

        patch.setattr(NamingBuilder, "write", dies)
        with pytest.raises(RuntimeError):
            name(engine, builder, owner, identity, "name2")
    looked = name(engine, builder, owner, identity, "name2", resolve=True)
    assert looked == {"state": "accepted", "parts_saved": 1, "parts": 1, "result": None}
    assert engine.store.note(owner, identity).get("subject_state") != "named"
    calls = len(model.calls)
    done = name(engine, builder, owner, identity, "name2", finish=True)
    assert len(model.calls) == calls and done["stored"] == 1


def rewritten(engine: Any, owner: str, original: Any, identity: str, label: str) -> None:
    correct(
        engine.store,
        owner,
        Correction(
            id=label,
            note=identity,
            outcome=Outcome.PARTLY,
            risks=("the source says otherwise",),
            reason="Compared the original",
            against=(original.identity,),
            rewrite="Retention is fourteen days.",
        ),
        Rewrite(
            query_vector=(0.0, 0.0, 1.0, 0.0),
            passage_vector=(0.0, 0.0, 1.0, 0.0),
            embedded_with="synthetic-encoder",
        ),
    )


def test_a_note_rewritten_after_the_request_is_left_out_of_its_draft(
    naming_workflow: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, original, engine, identity, model, builder = naming_workflow
    with monkeypatch.context() as patch:

        def dies(*_: Any) -> Any:
            raise RuntimeError("accepted, then the service died before the model ran")

        patch.setattr(NamingBuilder, "draft", dies)
        with pytest.raises(RuntimeError):
            name(engine, builder, owner, identity, "name4")
    rewritten(engine, owner, original, identity, "naming-job-after")
    done = name(engine, builder, owner, identity, "name4", finish=True)
    assert done["calls"][0]["changed_since_asked"] == [identity] and done["stored"] == 0


def test_a_note_rewritten_during_the_model_call_is_left_unnamed(naming_workflow: Any) -> None:
    owner, original, engine, identity, model, builder = naming_workflow
    answer(model)

    def rewrite() -> None:
        model.after_chat = None
        rewritten(engine, owner, original, identity, "naming-job-rewrite")

    model.after_chat = rewrite
    done = name(engine, builder, owner, identity, "name3")
    assert done["stored"] == 0 and done["calls"][0]["stale_or_absent"] == 1
    assert engine.store.note(owner, identity).get("subject_state") != "named"


def test_a_note_edited_right_after_the_drafts_read_is_never_written(
    naming_workflow: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The note is corrected the moment the draft has read it: the draft judges the object it
    compared with the pin, so the old text is judged, and the commit refuses it as stale."""
    owner, original, engine, identity, model, builder = naming_workflow
    answer(model)
    read = engine.store.note
    reads: list[int] = []

    def edited_after_the_second_read(*given: Any, **named: Any) -> Any:
        found = read(*given, **named)
        reads.append(1)
        if len(reads) == 2:  # the pin reads first; the draft reads second
            rewritten(engine, owner, original, identity, "naming-job-boundary")
        return found

    monkeypatch.setattr(engine.store, "note", edited_after_the_second_read)
    done = name(engine, builder, owner, identity, "name5")
    monkeypatch.setattr(engine.store, "note", read)
    assert done["stored"] == 0 and done["calls"][0]["stale_or_absent"] == 1
    assert engine.store.note(owner, identity).get("subject_state") != "named"
