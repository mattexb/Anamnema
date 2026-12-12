"""``remember`` and ``decide`` through the service: staged across the archive and the graph.

A request is reserved as accepted before any effect, its archived original is written again
harmlessly, and its note, topic placement and hand card links commit with the receipt marked
stored. A lookup only reads; a finish completes an accepted request from what was reserved.
"""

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
from test_typed_writes import Gateway

from anamnema.archive_mongo import MongoArchive
from anamnema.card_graph import CardGraph
from anamnema.card_policy import card_policy
from anamnema.graph_store import GraphStore, StoreUnavailable
from anamnema.graph_topics import GraphTopics
from anamnema.manual_once import Manual, RememberCommand, remember_command
from anamnema.memory_client import MemoryClient, NotSent, Unresolved, Write, new_request_id
from anamnema.memory_engine import MemoryEngine
from anamnema.memory_models import Rewrite
from anamnema.receipts import ReceiptUnknown, RequestInProgress, locked, receipt_for, settle
from anamnema.remote_cli import run_remote
from anamnema.search_services import CPUEncoder
from anamnema.service_http import Delivery, JsonService
from anamnema.service_protocol import REMEMBER_ONCE
from anamnema.setup_config import SetupError
from anamnema.speech_policy import speech_policy

FACT = {"kind": "fact", "text": "The build cache holds fourteen days of artifacts."}
CHAIN = "left to the finishing chain"


class Counting(CPUEncoder):
    """The fixture's encoder, counting every model call."""

    def __init__(self, inner: CPUEncoder) -> None:
        self.inner, self.calls = inner, 0

    def embed_note(self, text: str) -> Rewrite:
        self.calls += 1
        return self.inner.embed_note(text)


def broken(*_: object) -> None:
    raise RuntimeError("the process died here")


def remember_app(manual: Manual, settings: Any, tokens: dict[str, str]) -> Any:
    """The service's remember route, registered exactly as the memory service registers it."""
    service = JsonService(settings, tokens, "test memory")
    service.post(
        settings.remember_command_path,
        RememberCommand,
        lambda instance, body, delivery: remember_command(manual, instance, body, delivery),
        "remember",
        REMEMBER_ONCE,
    )
    return service.app


@pytest.fixture
def sites(memory_workflow: tuple[object, ...]) -> Any:
    """A home and an away service over the one graph and archive, a gateway, two instances."""
    owner, engine, archive = memory_workflow[0], memory_workflow[2], memory_workflow[7]
    assert isinstance(owner, str) and isinstance(engine, MemoryEngine)
    assert isinstance(archive, MongoArchive)
    encoder = Counting(engine.encoder)
    manual = Manual(engine.store, engine.sources, encoder, speech_policy())
    other = f"b{uuid.uuid4().hex}"
    tokens = {owner: f"token-{uuid.uuid4().hex}", other: f"token-{uuid.uuid4().hex}"}
    ports = {"home": free_port(), "away": free_port()}
    for port in ports.values():
        serve_app(remember_app(manual, service_settings(owner, port), tokens), port)
    gateway = Gateway(ports, "home")
    settings = service_settings(owner, gateway.port, client_timeout_seconds=30.0)
    yield manual, archive, gateway, settings, owner, other, tokens
    gateway.close()


def state(manual: Manual, archive: MongoArchive, owner: str) -> dict[str, Any]:
    """Everything a remember can change, in both stores, and the model calls made."""
    graph = manual.store
    notes = graph.read(
        f"MATCH (n:{graph.settings.note_label} {{instance:$owner, substrate:'manual'}}) "
        "RETURN n.note_id AS id, n.placement_pending AS pending ORDER BY id",
        owner=owner,
    )
    kept = graph.read(
        "MATCH (r:AnamnemaReceipt {instance:$owner}) "
        "RETURN r.state AS state, r.result AS result, r.locked_at AS locked ORDER BY r.id",
        owner=owner,
    )
    originals = archive.database[archive.settings.collections["conversation"]].count_documents(
        {"instance": owner, "substrate": "manual"}
    )
    calls = manual.encoder.calls if isinstance(manual.encoder, Counting) else -1
    return {"notes": notes, "receipts": kept, "originals": originals, "calls": calls}


def run(manual: Manual, owner: str, request: str, **how: bool) -> dict[str, Any]:
    delivery = Delivery(request, how.get("resolve", False), how.get("finish", False))
    return remember_command(manual, owner, RememberCommand.model_validate(FACT), delivery)


def test_a_remember_stores_once_and_repeated_lookups_change_nothing(sites: Any) -> None:
    manual, archive, _, settings, owner, _, tokens = sites
    memory, request = MemoryClient(settings, tokens[owner]), new_request_id()
    path = settings.remember_command_path
    done = memory.write(path, FACT, Write(request, expect=("note", "state")))
    assert done["state"] == "stored"
    assert done["note"].startswith("manual-")
    assert "lesson_step" not in done  # a fact is not advice
    before = state(manual, archive, owner)
    assert before["originals"] == 1
    assert [n["pending"] for n in before["notes"]] == [None]  # placed in the same transaction
    for _ in range(3):
        assert memory.write(path, FACT, Write(request, resolve=True)) == done
    assert state(manual, archive, owner) == before


def test_a_crash_before_the_archive_write_leaves_an_accepted_request_a_finish_completes(
    sites: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    manual, archive, _, _, owner, _, _ = sites
    request = new_request_id()

    def crash(*_: Any) -> Any:
        raise RuntimeError("the process died after the reservation")

    with monkeypatch.context() as patch:
        patch.setattr(MongoArchive, "write", crash)
        with pytest.raises(RuntimeError):
            run(manual, owner, request)
    looked = run(manual, owner, request, resolve=True)
    assert looked["state"] == "accepted" and looked["stored"] is False
    accepted = state(manual, archive, owner)
    assert accepted["originals"] == 0 and accepted["notes"] == []
    assert run(manual, owner, request, resolve=True) == looked
    assert state(manual, archive, owner) == accepted  # a lookup finishes nothing
    with pytest.raises(RequestInProgress, match="second submission does not run it"):
        run(manual, owner, request)
    finished = run(manual, owner, request, finish=True)
    assert finished["state"] == "stored"
    assert finished["note"] == looked["note"]
    assert finished["manual_entry"] == looked["manual_entry"]
    again = run(manual, owner, request, finish=True)
    assert again == {**finished, "replayed": True}
    after = state(manual, archive, owner)
    assert after["originals"] == 1 and len(after["notes"]) == 1


def test_a_crash_after_the_archive_write_keeps_one_original_and_a_finish_stores_the_note(
    sites: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    manual, archive, _, _, owner, _, _ = sites
    request = new_request_id()

    def crash(*_: Any) -> Any:
        raise RuntimeError("the process died inside the note's transaction")

    with monkeypatch.context() as patch:
        patch.setattr(GraphTopics, "place_in", crash)
        with pytest.raises(RuntimeError):
            run(manual, owner, request)
    half = state(manual, archive, owner)
    assert half["originals"] == 1 and half["notes"] == []  # the note rolled back with it
    assert [r["state"] for r in half["receipts"]] == ["accepted"]
    assert run(manual, owner, request, finish=True)["state"] == "stored"
    after = state(manual, archive, owner)
    assert after["originals"] == 1 and len(after["notes"]) == 1


def test_an_original_changed_in_the_archive_is_not_taken_as_the_reserved_one(
    sites: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    manual, archive, _, _, owner, _, _ = sites
    request = new_request_id()
    with monkeypatch.context() as patch:
        patch.setattr(GraphTopics, "place_in", broken)
        with pytest.raises(RuntimeError):
            run(manual, owner, request)
    collection = archive.database[archive.settings.collections["conversation"]]
    collection.update_one(
        {"instance": owner, "substrate": "manual"}, {"$set": {"source.text": "Other words."}}
    )
    with pytest.raises(StoreUnavailable, match="stays accepted"):
        run(manual, owner, request, finish=True)
    assert state(manual, archive, owner)["notes"] == []


def test_simultaneous_finishes_store_one_note(sites: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    manual, archive, _, _, owner, _, _ = sites
    request = new_request_id()
    with monkeypatch.context() as patch:
        patch.setattr(MongoArchive, "write", broken)
        with pytest.raises(RuntimeError):
            run(manual, owner, request)
    start = threading.Barrier(4)
    results: list[dict[str, Any]] = []

    def finish() -> None:
        start.wait()
        results.append(run(manual, owner, request, finish=True))

    threads = [threading.Thread(target=finish) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 4
    assert len({r["note"] for r in results}) == 1
    assert sum(1 for r in results if not r.get("replayed")) == 1
    after = state(manual, archive, owner)
    assert after["originals"] == 1 and len(after["notes"]) == 1


def test_concurrent_submissions_with_one_id_store_one_note(sites: Any) -> None:
    manual, archive, _, _, owner, _, _ = sites
    request, start = new_request_id(), threading.Barrier(4)
    results: list[dict[str, Any]] = []
    refused: list[SetupError] = []

    def send() -> None:
        start.wait()
        try:
            results.append(run(manual, owner, request))
        except (RequestInProgress, StoreUnavailable) as exc:
            # A contender is told the id is in progress, or, when the store does not answer in
            # time under load, that it is unavailable and safe to resume: never a second note.
            refused.append(exc)

    threads = [threading.Thread(target=send) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) + len(refused) == 4
    assert {r["note"] for r in results} and len({r["note"] for r in results}) == 1
    after = state(manual, archive, owner)
    assert after["originals"] == 1 and len(after["notes"]) == 1


def test_an_archive_outage_answers_unresolved_and_the_request_is_finished_later(
    sites: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    manual, archive, _, settings, owner, _, tokens = sites
    memory, request = MemoryClient(settings, tokens[owner]), new_request_id()
    path = settings.remember_command_path

    def down(*_: Any) -> Any:
        raise SetupError("archive write failed (ServerSelectionTimeoutError); safe to rerun")

    with monkeypatch.context() as patch:
        patch.setattr(MongoArchive, "write", down)
        with pytest.raises(Unresolved, match="HTTP 503"):
            memory.write(path, FACT, Write(request, expect=("note", "state")))
    looked = memory.write(path, FACT, Write(request, resolve=True))
    assert looked["state"] == "accepted"
    finished = memory.write(path, FACT, Write(request, finish=True, expect=("note", "state")))
    assert finished["state"] == "stored" and finished["note"] == looked["note"]
    assert state(manual, archive, owner)["originals"] == 1


@pytest.mark.parametrize(("first", "second"), [("home", "away"), ("away", "home")])
def test_a_lost_answer_is_looked_up_at_the_other_site(sites: Any, first: str, second: str) -> None:
    manual, archive, gateway, settings, owner, _, tokens = sites
    memory, request = MemoryClient(settings, tokens[owner]), new_request_id()
    path = settings.remember_command_path
    gateway.target, gateway.lose = first, True
    with pytest.raises(Unresolved, match=f"--request-id {request}"):
        memory.write(path, FACT, Write(request, expect=("note", "state")))
    gateway.target, gateway.lose = second, False
    looked = memory.write(path, FACT, Write(request, resolve=True))
    assert looked["state"] == "stored"
    assert len(state(manual, archive, owner)["notes"]) == 1


def test_a_reused_id_another_instance_and_an_unknown_id_create_nothing(sites: Any) -> None:
    manual, archive, _, settings, owner, other, tokens = sites
    memory, request = MemoryClient(settings, tokens[owner]), new_request_id()
    path = settings.remember_command_path
    memory.write(path, FACT, Write(request))
    with pytest.raises(SetupError, match="HTTP 409"):
        memory.write(path, {**FACT, "text": "Other words."}, Write(request))
    intruder = MemoryClient(settings, tokens[other])
    with pytest.raises(SetupError, match="HTTP 404"):
        intruder.write(path, FACT, Write(request, resolve=True))
    with pytest.raises(SetupError, match="HTTP 404"):
        intruder.write(path, FACT, Write(request, finish=True))
    unknown = new_request_id()
    with pytest.raises(SetupError, match=r"HTTP 404.*applies nothing"):
        memory.write(path, FACT, Write(unknown, finish=True))
    after = state(manual, archive, owner)
    assert after["originals"] == 1 and len(after["receipts"]) == 1
    assert state(manual, archive, other)["receipts"] == []


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"kind": "rumour"}, "one of"),
        ({"kind": "rule"}, "--said-by"),
        ({"event_time": "2026-11-01T09:00"}, "time zone"),
        ({"entities": ["nobody-by-this-name"]}, "fits 0 entities"),
    ],
)
def test_a_bad_entry_is_refused_before_any_effect(
    sites: Any, change: dict[str, Any], why: str
) -> None:
    manual, archive, _, settings, owner, _, tokens = sites
    memory = MemoryClient(settings, tokens[owner])
    with pytest.raises(SetupError, match=f"HTTP 422.*{why}"):
        memory.write(settings.remember_command_path, {**FACT, **change}, Write(new_request_id()))
    after = state(manual, archive, owner)
    assert after["receipts"] == [] and after["originals"] == 0 and after["calls"] == 0


def test_advice_and_hand_card_links_are_stored_and_the_model_steps_left_to_the_chain(
    sites: Any,
) -> None:
    manual, _, _, _, owner, _, _ = sites
    CardGraph(manual.store, card_policy()).create(owner, "Build cache", "tool", "fixture")
    asked = RememberCommand.model_validate(
        {"kind": "failure", "text": "The cache filled the disk.", "entities": ["build cache"]}
    )
    done = remember_command(manual, owner, asked, Delivery(new_request_id(), False))
    assert done["cards"] == [
        {"entity": "Build cache", "linked": True, "rebuilt": False, "why": CHAIN}
    ]
    assert done["link_step"] == {"notes": 1, "linked": False, "reason": CHAIN}
    assert done["lesson_step"] == {"notes": 1, "placed": False, "reason": CHAIN}
    linked = manual.store.read(
        f"MATCH (n:{manual.store.settings.note_label} {{note_id:$note}})-[r:ABOUT_ENTITY]->(e) "
        "RETURN e.name AS name, r.settled AS settled, e.card_valid AS valid",
        note=done["note"],
    )
    assert linked == [{"name": "Build cache", "settled": True, "valid": False}]


def remote_args(command_name: str, **fields: Any) -> argparse.Namespace:
    base: dict[str, Any] = {
        "command": command_name,
        "author": None,
        "session": None,
        "record": None,
        "project": None,
        "request_id": None,
        "finish": False,
        "card_model_file": None,
        "lesson_model_file": None,
    }
    return argparse.Namespace(**{**base, **fields})


def test_decide_goes_through_the_service_as_one_decision_note(sites: Any) -> None:
    manual, _, _, settings, owner, _, tokens = sites
    args = remote_args(
        "decide",
        decision="Keep the cache for fourteen days.",
        case_for="Rebuilds are slow.",
        risk=["The disk fills."],
        verdict="Keep it, with a size cap.",
        holds=0.8,
    )
    done = run_remote(args, MemoryClient(settings, tokens[owner]))
    assert done["state"] == "stored"
    note = manual.store.note(owner, done["note"])
    assert note["kind"] == "decision"
    assert note["text"].startswith("Decision: Keep the cache for fourteen days.")
    kept = manual.store.read(
        "MATCH (r:AnamnemaReceipt {instance:$owner}) RETURN r.result AS result", owner=owner
    )
    shown = {key: value for key, value in done.items() if key != "request_id"}
    assert json.loads(kept[0]["result"]) == shown  # the client adds its request id


def test_the_command_line_finishes_by_id_and_refuses_what_cannot_travel(sites: Any) -> None:
    manual, archive, _, settings, owner, _, tokens = sites
    memory = MemoryClient(settings, tokens[owner])
    fields: dict[str, Any] = {
        "kind": "fact",
        "text": FACT["text"],
        "entity": [],
        "event_time": None,
    }
    with pytest.raises(NotSent, match="--lesson-model-file.*nothing was sent"):
        run_remote(remote_args("remember", lesson_model_file="/m", **fields), memory)
    with pytest.raises(NotSent, match="--finish needs the --request-id"):
        run_remote(remote_args("remember", finish=True, **fields), memory)
    assert state(manual, archive, owner)["receipts"] == []
    request = new_request_id()
    with pytest.raises(SetupError, match="HTTP 404"):
        run_remote(remote_args("remember", request_id=request, finish=True, **fields), memory)
    run(manual, owner, request)
    looked = run_remote(remote_args("remember", request_id=request, **fields), memory)
    assert looked["state"] == "stored" and "next" not in looked


def test_a_lookup_of_an_accepted_request_tells_how_to_finish_it(
    sites: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    manual, _, _, settings, owner, _, tokens = sites
    request = new_request_id()
    with monkeypatch.context() as patch:
        patch.setattr(MongoArchive, "write", broken)
        with pytest.raises(RuntimeError):
            run(manual, owner, request)
    fields: dict[str, Any] = {
        "kind": "fact",
        "text": FACT["text"],
        "entity": [],
        "event_time": None,
    }
    looked = run_remote(
        remote_args("remember", request_id=request, **fields),
        MemoryClient(settings, tokens[owner]),
    )
    assert looked["state"] == "accepted"
    assert looked["next"] == f"finish it: the same command with --request-id {request} --finish"


def test_a_remember_on_a_service_without_the_capability_sends_nothing() -> None:
    instance = f"e{uuid.uuid4().hex}"
    port = free_port()
    serve_app(JsonService(service_settings(instance, port), {instance: "token-e"}, "old").app, port)
    gateway = Gateway({"old": port}, "old")
    try:
        settings = service_settings(instance, gateway.port)
        fields: dict[str, Any] = {"kind": "fact", "text": "x", "entity": [], "event_time": None}
        with pytest.raises(NotSent, match="does not offer 'remember-once'"):
            run_remote(remote_args("remember", **fields), MemoryClient(settings, "token-e"))
        assert [f.split(" -> ")[0] for f in gateway.forwarded] == [f"GET {settings.health_path}"]
    finally:
        gateway.close()


def test_an_encoder_outage_keeps_the_request_accepted_until_it_is_finished(
    sites: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    manual, archive, _, _, owner, _, _ = sites
    request = new_request_id()

    def down(*_: object) -> Rewrite:
        raise SetupError("encoder unreachable")

    with monkeypatch.context() as patch:
        patch.setattr(Counting, "embed_note", down)
        with pytest.raises(StoreUnavailable, match="stays accepted"):
            run(manual, owner, request)
    assert run(manual, owner, request, resolve=True)["state"] == "accepted"
    assert state(manual, archive, owner)["originals"] == 1
    assert run(manual, owner, request, finish=True)["state"] == "stored"


def test_a_graph_outage_at_the_reservation_reserves_nothing(
    sites: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    manual, archive, _, _, owner, _, _ = sites

    def down(*_: object) -> None:
        raise StoreUnavailable("graph write failed (ServiceUnavailable); safe to resume")

    with monkeypatch.context() as patch:
        patch.setattr(GraphStore, "write", down)
        with pytest.raises(StoreUnavailable, match="safe to resume"):
            run(manual, owner, new_request_id())
    assert state(manual, archive, owner)["receipts"] == []
    with pytest.raises(SetupError, match="needs a request id"):
        remember_command(manual, owner, RememberCommand.model_validate(FACT), Delivery(None, False))


def test_a_reservation_gone_before_the_note_commits_applies_nothing(sites: Any) -> None:
    manual, archive, _, _, owner, _, _ = sites
    gone = receipt_for(owner, new_request_id(), "remember", FACT)
    label = manual.store.settings.receipt_label

    def lock(tx: ManagedTransaction) -> None:
        locked(tx, label, gone)

    def mark(tx: ManagedTransaction) -> None:
        settle(tx, label, gone, {"note": "n"})

    for step in (lock, mark):
        with pytest.raises(ReceiptUnknown, match="reservation is gone"):
            manual.store.write(step)
    assert state(manual, archive, owner)["receipts"] == []


def test_a_second_submission_of_an_accepted_id_is_refused_over_http(
    sites: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    manual, archive, _, settings, owner, _, tokens = sites
    request = new_request_id()
    with monkeypatch.context() as patch:
        patch.setattr(MongoArchive, "write", broken)
        with pytest.raises(RuntimeError):
            run(manual, owner, request)
    memory = MemoryClient(settings, tokens[owner])
    with pytest.raises(SetupError, match="HTTP 409.*second submission does not run it"):
        memory.write(settings.remember_command_path, FACT, Write(request))
    assert state(manual, archive, owner)["notes"] == []
