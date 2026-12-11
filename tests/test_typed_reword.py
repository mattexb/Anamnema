"""A reword through the service: one change per request id, whichever site the request reaches."""

from __future__ import annotations

import argparse
import json
import threading
import uuid
from typing import Any

import pytest
from neo4j import ManagedTransaction
from service_fixtures import free_port, serve_app, service_settings
from test_memory_workflow import memory_workflow as memory_workflow
from test_typed_writes import Gateway, receipts_of

from anamnema import receipts
from anamnema.archive_models import digest
from anamnema.graph_reword import reword_once
from anamnema.graph_store import MemoryDenied, query
from anamnema.memory_client import MemoryClient, NotSent, Unresolved, Write, new_request_id
from anamnema.memory_engine import MemoryEngine
from anamnema.memory_models import RewordRequest
from anamnema.receipts import receipt_for
from anamnema.remote_cli import run_remote
from anamnema.service_http import Delivery, JsonService
from anamnema.service_protocol import REWORD_ONCE
from anamnema.setup_config import SetupError
from anamnema.typed_commands import RewordCommand, reword_command
from anamnema.web_notes import WEB_KIND

NEW = "Aura keeps the retention period at fourteen days, not seven."
REASON = "memory voice: one voice, the assistant named"


def reword_app(engine: MemoryEngine, settings: Any, tokens: dict[str, str]) -> Any:
    """The service's reword route, registered exactly as the memory service registers it."""
    service = JsonService(settings, tokens, "test memory")
    service.post(
        settings.reword_command_path,
        RewordCommand,
        lambda instance, body, delivery: reword_command(engine, instance, body, delivery),
        "reword",
        REWORD_ONCE,
    )
    return service.app


@pytest.fixture
def sites(memory_workflow: tuple[object, ...]) -> Any:
    """A home and an away service over the one store, a gateway in front, two instances."""
    owner, _, engine = memory_workflow[:3]
    assert isinstance(owner, str) and isinstance(engine, MemoryEngine)
    other = f"b{uuid.uuid4().hex}"
    tokens = {owner: f"token-{uuid.uuid4().hex}", other: f"token-{uuid.uuid4().hex}"}
    ports = {"home": free_port(), "away": free_port()}
    for port in ports.values():
        serve_app(reword_app(engine, service_settings(owner, port), tokens), port)
    gateway = Gateway(ports, "home")
    settings = service_settings(owner, gateway.port, client_timeout_seconds=30.0)
    rows = engine.store.read(
        f"MATCH (n:{engine.store.settings.note_label} {{instance:$owner}}) RETURN n.note_id AS id",
        owner=owner,
    )
    yield engine, gateway, settings, owner, other, tokens, str(rows[0]["id"])
    gateway.close()


def body(note: str, text: str = NEW) -> dict[str, Any]:
    return {"note": note, "text": text, "reason": REASON, "by": None}


def kept(engine: MemoryEngine, owner: str, note: str) -> list[str]:
    """The words the note had before each reword, oldest first."""
    entries: list[str] = list(engine.store.note(owner, note).get("text_history") or [])
    return [str(json.loads(entry)["text"]) for entry in entries]


def test_a_reword_applies_once_and_its_lookup_reads_the_stored_outcome(sites: Any) -> None:
    engine, _, settings, owner, _, tokens, note = sites
    before = engine.store.note(owner, note)["text"]
    memory, request = MemoryClient(settings, tokens[owner]), new_request_id()
    applied = memory.write(settings.reword_command_path, body(note), Write(request))
    assert applied == {"note": note, "reworded": True, "text": NEW, "was": before}
    looked = memory.write(settings.reword_command_path, body(note), Write(request, resolve=True))
    assert looked == applied
    assert kept(engine, owner, note) == [before]
    assert engine.store.note(owner, note)["reworded_by"] == owner
    assert receipts_of(engine.store, owner) == 1


@pytest.mark.parametrize(("first", "second"), [("home", "away"), ("away", "home")])
def test_a_lost_answer_is_unresolved_and_the_other_site_finds_it(
    sites: Any, first: str, second: str
) -> None:
    engine, gateway, settings, owner, _, tokens, note = sites
    memory, request = MemoryClient(settings, tokens[owner]), new_request_id()
    gateway.target, gateway.lose = first, True
    with pytest.raises(Unresolved, match=f"--request-id {request}"):
        memory.write(settings.reword_command_path, body(note), Write(request))
    assert engine.store.note(owner, note)["text"] == NEW  # it did commit; nothing guessed
    gateway.target, gateway.lose = second, False
    looked = memory.write(settings.reword_command_path, body(note), Write(request, resolve=True))
    assert looked["reworded"] is True
    assert len(kept(engine, owner, note)) == 1


def test_concurrent_rewords_with_one_id_change_the_note_once(sites: Any) -> None:
    engine, _, _, owner, _, _, note = sites
    request, start = new_request_id(), threading.Barrier(4)
    results: list[dict[str, Any]] = []

    def send() -> None:
        start.wait()
        results.append(
            reword_command(
                engine, owner, RewordCommand.model_validate(body(note)), Delivery(request, False)
            )
        )

    threads = [threading.Thread(target=send) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    # Every duplicate answers with what the first one did; none is refused or applied again.
    assert len(results) == 4
    assert all(r["text"] == NEW for r in results)
    assert len(kept(engine, owner, note)) == 1
    assert receipts_of(engine.store, owner) == 1


def test_a_crash_between_the_reword_and_its_receipt_leaves_neither(
    sites: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, _, _, owner, _, _, note = sites
    before = engine.store.note(owner, note)["text"]

    def crash(*_: Any) -> None:
        raise RuntimeError("the process died after the effect, before the receipt")

    monkeypatch.setattr(receipts, "record", crash)
    with pytest.raises(RuntimeError):
        reword_command(
            engine,
            owner,
            RewordCommand.model_validate(body(note)),
            Delivery(new_request_id(), False),
        )
    assert engine.store.note(owner, note)["text"] == before
    assert receipts_of(engine.store, owner) == 0


def test_a_reused_id_another_instance_and_an_unknown_id_change_nothing(sites: Any) -> None:
    engine, _, settings, owner, other, tokens, note = sites
    memory, request = MemoryClient(settings, tokens[owner]), new_request_id()
    memory.write(settings.reword_command_path, body(note), Write(request))
    with pytest.raises(SetupError, match="HTTP 409"):
        memory.write(settings.reword_command_path, body(note, "Other words."), Write(request))
    intruder = MemoryClient(settings, tokens[other])
    with pytest.raises(SetupError, match="HTTP 404"):
        intruder.write(settings.reword_command_path, body(note), Write(request, resolve=True))
    with pytest.raises(SetupError, match="HTTP 403"):
        intruder.write(settings.reword_command_path, body(note, "Theirs."), Write("x1"))
    with pytest.raises(SetupError, match=r"HTTP 404.*applies nothing"):
        memory.write(
            settings.reword_command_path, body(note), Write(new_request_id(), resolve=True)
        )
    assert engine.store.note(owner, note)["text"] == NEW
    assert receipts_of(engine.store, owner) == 1
    assert receipts_of(engine.store, other) == 0


def test_the_reword_command_still_refuses_what_the_command_line_refused(sites: Any) -> None:
    engine, _, settings, owner, _, tokens, note = sites
    memory = MemoryClient(settings, tokens[owner])
    before = engine.store.note(owner, note)["text"]
    with pytest.raises(SetupError, match="HTTP 422.*already reads that way"):
        memory.write(settings.reword_command_path, body(note, before), Write(new_request_id()))
    with pytest.raises(SetupError, match="HTTP 422"):
        memory.write(settings.reword_command_path, {**body(note), "reason": ""}, Write("x2"))
    with pytest.raises(SetupError, match="needs a request id"):
        reword_command(
            engine, owner, RewordCommand.model_validate(body(note)), Delivery(None, False)
        )
    assert kept(engine, owner, note) == []
    assert receipts_of(engine.store, owner) == 0


def test_the_command_line_rewords_through_the_service_and_looks_up_by_id(sites: Any) -> None:
    engine, _, settings, owner, _, tokens, note = sites
    args = argparse.Namespace(
        command="reword", note=note, text=NEW, reason=REASON, by="aura", request_id=None
    )
    done = run_remote(args, MemoryClient(settings, tokens[owner]))
    assert done["reworded"] is True
    assert engine.store.note(owner, note)["reworded_by"] == "aura"
    entry = engine.store.read(
        "MATCH (r:AnamnemaReceipt {instance:$owner}) RETURN r.result AS result", owner=owner
    )
    assert json.loads(entry[0]["result"]) == done


def test_a_reword_on_a_service_without_the_capability_sends_nothing() -> None:
    instance = f"e{uuid.uuid4().hex}"
    port = free_port()
    serve_app(JsonService(service_settings(instance, port), {instance: "token-e"}, "old").app, port)
    gateway = Gateway({"old": port}, "old")
    try:
        settings = service_settings(instance, gateway.port)
        args = argparse.Namespace(
            command="reword", note="n", text=NEW, reason=REASON, by=None, request_id=None
        )
        with pytest.raises(NotSent, match="does not offer 'reword-once'"):
            run_remote(args, MemoryClient(settings, "token-e"))
        assert [f.split(" -> ")[0] for f in gateway.forwarded] == [f"GET {settings.health_path}"]
    finally:
        gateway.close()


def test_a_web_note_or_a_missing_note_is_refused_inside_the_transaction(sites: Any) -> None:
    engine, _, settings, owner, _, tokens, note = sites

    def as_web(tx: ManagedTransaction) -> None:
        query(
            tx,
            f"MATCH (n:{engine.store.settings.note_label} {{id:$key}}) SET n.kind=$web",
            key=digest([owner, note]),
            web=WEB_KIND,
        )

    engine.store.write(as_web)
    memory = MemoryClient(settings, tokens[owner])
    with pytest.raises(SetupError, match="HTTP 422.*web note"):
        memory.write(settings.reword_command_path, body(note), Write(new_request_id()))
    asked = RewordRequest(note="no-such-note", text=NEW, reason=REASON, by=owner)
    receipt = receipt_for(owner, new_request_id(), "reword", body("no-such-note"))
    with pytest.raises(MemoryDenied):
        reword_once(engine.store, owner, asked, engine.encoder.embed_note(NEW), receipt)
    assert receipts_of(engine.store, owner) == 0
