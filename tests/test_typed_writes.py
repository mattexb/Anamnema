"""Typed commands through the service: one effect per write, and no guessing about lost answers.

Two service apps share one test graph, as a home and an away service share one store. A small
gateway stands where a switch or a tunnel stands: it picks the service, and it can lose an
answer after the service committed, or answer as an intermediary would. The client never
reaches the graph.
"""

from __future__ import annotations

import argparse
import http.client
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from service_fixtures import free_port, serve_app, service_settings

from anamnema import receipts
from anamnema.concept_store import ConceptStore
from anamnema.concepts import MEMORY_ORIGIN, UNCONFIRMED, Concept
from anamnema.graph_store import GraphStore
from anamnema.memory_client import (
    MemoryClient,
    NotSent,
    ServiceFailed,
    Unresolved,
    Write,
    new_request_id,
)
from anamnema.memory_engine import MemoryEngine
from anamnema.memory_models import Correction, Outcome
from anamnema.receipts import receipt_for
from anamnema.remote_cli import CONCEPT_FIELDS, run_remote
from anamnema.service_config import ServiceSettings
from anamnema.service_http import Delivery, JsonService
from anamnema.service_protocol import API_HEADER, CONCEPT_REVIEW
from anamnema.setup_config import SetupError
from anamnema.typed_commands import (
    ConceptRequest,
    UnmergeCommand,
    check_command,
    concept_command,
    unmerge_command,
)

DROP = {"drop": "deploy-gate", "reason": "never fired; the lessons name it wrongly"}


class Gateway:
    """Forwards each request to the service it points at, like the switch, unless told to fail.

    ``lose``: forward, let the service answer, then close without passing the answer on.
    ``status``: forward, then answer this status itself, without the service's version.
    ``version``: pass the answer on with this version header instead of the service's.
    """

    def __init__(self, ports: dict[str, int], target: str) -> None:
        self.ports, self.target = ports, target
        self.lose = False
        # With ``lose``, only the answers of this path are lost; None loses every answer.
        self.lose_only: str | None = None
        self.status: int | None = None
        self.status_only: str | None = None
        self.version: str | None = None
        self.forwarded: list[str] = []
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                gateway.forward(self)

            def do_POST(self) -> None:
                gateway.forward(self)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self.server.server_address[1])
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def forward(self, handler: BaseHTTPRequestHandler) -> None:
        length = int(handler.headers.get("Content-Length") or 0)
        body = handler.rfile.read(length) if length else None
        passed = {k: v for k, v in handler.headers.items() if k.lower() != "host"}
        upstream = http.client.HTTPConnection("127.0.0.1", self.ports[self.target], timeout=10)
        upstream.request(handler.command, handler.path, body=body, headers=passed)
        answer = upstream.getresponse()
        payload, version = answer.read(), answer.getheader(API_HEADER)
        upstream.close()
        self.forwarded.append(f"{handler.command} {handler.path} -> {self.target}")
        if self.lose and (self.lose_only is None or handler.path == self.lose_only):
            handler.close_connection = True
            handler.connection.close()
            return
        override = self.status if self.status_only in (None, handler.path) else None
        handler.send_response(override or answer.status)
        if override is None and version is not None:
            handler.send_header(API_HEADER, self.version or version)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        handler.wfile.write(payload)

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def concept_app(store: GraphStore, settings: ServiceSettings, tokens: dict[str, str]) -> Any:
    """The service's concept route, registered exactly as the memory service registers it."""
    service = JsonService(settings, tokens, "test memory")
    service.post(
        settings.concept_command_path,
        ConceptRequest,
        lambda instance, body, delivery: concept_command(store, instance, body, delivery),
        "concept",
        CONCEPT_REVIEW,
    )
    return service.app


@pytest.fixture
def sites(graph: GraphStore) -> Any:
    """A home and an away service over one graph, a gateway in front, two instances."""
    owner, other = f"a{uuid.uuid4().hex}", f"b{uuid.uuid4().hex}"
    tokens = {owner: f"token-{owner}", other: f"token-{other}"}
    ports = {"home": free_port(), "away": free_port()}
    for port in ports.values():
        serve_app(concept_app(graph, service_settings(owner, port), tokens), port)
    gateway = Gateway(ports, "home")
    examples = ({"tool": "Bash", "command": "deploy"}, {"tool": "Bash"})
    concept = Concept(
        id="deploy-gate",
        definition="a deploy",
        aliases=("deploy",),
        status=UNCONFIRMED,
        origin=MEMORY_ORIGIN,
    )
    ConceptStore(graph).write_proposed(owner, concept, examples, "fixture", "fixture")
    settings = service_settings(owner, gateway.port, client_timeout_seconds=5.0)
    yield graph, gateway, settings, owner, other, tokens
    gateway.close()


def client(settings: ServiceSettings, tokens: dict[str, str], instance: str) -> MemoryClient:
    return MemoryClient(settings, tokens[instance])


def reviews(graph: GraphStore, instance: str) -> list[str]:
    rows = graph.read(
        "MATCH (c:AnamnemaConcept {instance:$instance, name:'deploy-gate'}) "
        "RETURN c.reviews AS reviews",
        instance=instance,
    )
    return list(rows[0]["reviews"]) if rows else []


def receipts_of(graph: GraphStore, instance: str) -> int:
    rows = graph.read(
        "MATCH (r:AnamnemaReceipt {instance:$instance}) RETURN count(r) AS n", instance=instance
    )
    return int(rows[0]["n"])


def test_a_decision_applies_once_and_its_lookup_reads_the_stored_outcome(sites: Any) -> None:
    graph, _, settings, owner, _, tokens = sites
    memory = client(settings, tokens, owner)
    request = new_request_id()
    path = settings.concept_command_path
    applied = memory.write(path, DROP, Write(request))
    assert applied == {"concept": "deploy-gate", "decision": "drop"}
    looked = memory.write(path, DROP, Write(request, resolve=True))
    assert looked == {"concept": "deploy-gate", "decision": "drop"}
    assert len(reviews(graph, owner)) == 1
    assert receipts_of(graph, owner) == 1


def test_an_answer_lost_after_the_commit_is_unresolved_and_the_lookup_finds_it(
    sites: Any,
) -> None:
    graph, gateway, settings, owner, _, tokens = sites
    memory = client(settings, tokens, owner)
    request = new_request_id()
    gateway.lose = True
    with pytest.raises(Unresolved) as lost:
        memory.write(settings.concept_command_path, DROP, Write(request))
    assert f"--request-id {request}" in str(lost.value)
    assert len(reviews(graph, owner)) == 1  # it did commit; the client did not guess
    gateway.lose = False
    looked = memory.write(settings.concept_command_path, DROP, Write(request, resolve=True))
    assert looked["decision"] == "drop"
    assert len(reviews(graph, owner)) == 1


@pytest.mark.parametrize("status", [429, 502, 503, 504])
def test_an_intermediary_status_after_the_commit_is_never_read_as_nothing_applied(
    sites: Any, status: int
) -> None:
    graph, gateway, settings, owner, _, tokens = sites
    gateway.status = status
    with pytest.raises(Unresolved):
        client(settings, tokens, owner).write(
            settings.concept_command_path, DROP, Write(new_request_id())
        )
    assert len(reviews(graph, owner)) == 1


def test_an_unknown_request_id_fails_closed_and_applies_nothing(sites: Any) -> None:
    graph, _, settings, owner, _, tokens = sites
    with pytest.raises(SetupError, match=r"HTTP 404.*applies nothing"):
        client(settings, tokens, owner).write(
            settings.concept_command_path, DROP, Write(new_request_id(), resolve=True)
        )
    assert reviews(graph, owner) == []
    assert receipts_of(graph, owner) == 0


def test_a_request_id_reused_for_another_payload_is_refused(sites: Any) -> None:
    graph, _, settings, owner, _, tokens = sites
    memory, request = client(settings, tokens, owner), new_request_id()
    memory.write(settings.concept_command_path, DROP, Write(request))
    other = {**DROP, "reason": "a different reason"}
    with pytest.raises(SetupError, match="HTTP 409"):
        memory.write(settings.concept_command_path, other, Write(request))
    assert len(reviews(graph, owner)) == 1


def test_concurrent_requests_with_one_id_commit_one_effect(sites: Any) -> None:
    graph, _, _, owner, _, _ = sites
    request = new_request_id()
    request_body = ConceptRequest.model_validate(DROP)
    start = threading.Barrier(4)
    results: list[dict[str, Any]] = []
    errors: list[BaseException] = []

    def send() -> None:
        start.wait()
        try:
            results.append(concept_command(graph, owner, request_body, Delivery(request, False)))
        except SetupError as exc:
            errors.append(exc)

    threads = [threading.Thread(target=send) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(reviews(graph, owner)) == 1
    assert receipts_of(graph, owner) == 1
    # A request that lost the race either answers with the stored outcome or is refused
    # because the concept is no longer open; none applies a second effect.
    assert all(r["decision"] == "drop" for r in results)
    assert all("no proposed concept" in str(e) for e in errors)


def test_a_crash_between_the_effect_and_its_receipt_leaves_neither(
    sites: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph, _, _, owner, _, _ = sites

    def crash(*_: Any) -> None:
        raise RuntimeError("the process died after the effect, before the receipt")

    monkeypatch.setattr(receipts, "record", crash)
    with pytest.raises(RuntimeError):
        concept_command(
            graph, owner, ConceptRequest.model_validate(DROP), Delivery(new_request_id(), False)
        )
    assert reviews(graph, owner) == []
    assert receipts_of(graph, owner) == 0


def test_another_instance_can_neither_read_nor_decide_nor_look_up(sites: Any) -> None:
    graph, _, settings, owner, other, tokens = sites
    request = new_request_id()
    client(settings, tokens, owner).write(settings.concept_command_path, DROP, Write(request))
    intruder = client(settings, tokens, other)
    with pytest.raises(SetupError, match="HTTP 404"):
        intruder.write(settings.concept_command_path, DROP, Write(request, resolve=True))
    with pytest.raises(SetupError, match="HTTP 422.*no proposed concept"):
        intruder.write(settings.concept_command_path, DROP, Write(new_request_id()))
    shown = intruder.read(settings.concept_command_path, {"status": True})
    assert shown["list"] == []
    assert len(reviews(graph, owner)) == 1


@pytest.mark.parametrize(("first", "second"), [("away", "home"), ("home", "away")])
def test_one_copy_answers_whichever_site_a_request_reaches(
    sites: Any, first: str, second: str
) -> None:
    graph, gateway, settings, owner, _, tokens = sites
    memory, request = client(settings, tokens, owner), new_request_id()
    gateway.target, gateway.lose = first, True
    with pytest.raises(Unresolved):
        memory.write(settings.concept_command_path, DROP, Write(request))
    gateway.target, gateway.lose = second, False
    looked = memory.write(settings.concept_command_path, DROP, Write(request, resolve=True))
    assert looked["decision"] == "drop"
    status = memory.read(settings.concept_command_path, {"status": True})
    assert status["list"] == [{"name": "deploy-gate", "status": "dropped", "fired": 0}]
    assert [f.split(" -> ")[1] for f in gateway.forwarded[-2:]] == [second, second]
    assert len(reviews(graph, owner)) == 1


def test_a_service_that_is_down_fails_visibly_with_nothing_sent(sites: Any) -> None:
    _, _, settings, owner, _, tokens = sites
    down = settings.model_copy(
        update={"bind": settings.bind.model_copy(update={"port": free_port()})}
    )
    with pytest.raises(NotSent, match="nothing was sent"):
        client(down, tokens, owner).write(down.concept_command_path, DROP, Write(new_request_id()))
    with pytest.raises(NotSent):
        client(down, tokens, owner).read(down.search_path, {"question": "anything"})


def test_another_major_version_is_refused_and_a_write_left_unresolved(sites: Any) -> None:
    graph, gateway, settings, owner, _, tokens = sites
    gateway.version = "2"
    memory = client(settings, tokens, owner)
    with pytest.raises(ServiceFailed, match="version mismatch"):
        memory.read(settings.concept_command_path, {"status": True})
    with pytest.raises(Unresolved, match="version mismatch"):
        memory.write(settings.concept_command_path, DROP, Write(new_request_id()))
    assert len(reviews(graph, owner)) == 1


def test_a_write_the_service_does_not_offer_is_refused_before_sending(graph: GraphStore) -> None:
    instance = f"c{uuid.uuid4().hex}"
    port = free_port()
    settings = service_settings(instance, port)
    serve_app(JsonService(settings, {instance: "token-c"}, "older service").app, port)
    with pytest.raises(NotSent, match="does not offer 'concept-review'"):
        MemoryClient(settings, "token-c").require(CONCEPT_REVIEW)


def test_a_receipt_binds_the_instance_operation_and_normalized_payload() -> None:
    one = receipt_for("x", "abc", "concept", {"drop": "n", "reason": "r"})
    same = receipt_for("x", "abc", "concept", {"reason": "r", "drop": "n"})
    assert one == same
    assert receipt_for("y", "abc", "concept", {"drop": "n", "reason": "r"}).key != one.key
    assert receipt_for("x", "abc", "other", {"drop": "n", "reason": "r"}).digest != one.digest
    with pytest.raises(SetupError, match="request id"):
        receipt_for("x", "not/an/id", "concept", {})


def test_the_concept_command_still_refuses_what_the_command_line_refused(sites: Any) -> None:
    graph, _, settings, owner, _, tokens = sites
    memory = client(settings, tokens, owner)
    no_reason = {"drop": "deploy-gate", "reason": ""}
    with pytest.raises(SetupError, match="HTTP 422"):
        memory.write(settings.concept_command_path, no_reason, Write(new_request_id()))
    with pytest.raises(SetupError, match="HTTP 422"):
        memory.write(settings.concept_command_path, {"drop": "a", "fix": "b"}, Write("x1"))
    with pytest.raises(SetupError, match="needs a request id"):
        concept_command(graph, owner, ConceptRequest.model_validate(DROP), Delivery(None, False))
    assert reviews(graph, owner) == []


def test_a_decision_on_a_service_without_the_capability_sends_nothing(graph: GraphStore) -> None:
    """The command asks the service what it offers first; only the health read goes out."""
    instance = f"e{uuid.uuid4().hex}"
    port = free_port()
    serve_app(JsonService(service_settings(instance, port), {instance: "token-e"}, "old").app, port)
    gateway = Gateway({"old": port}, "old")
    try:
        settings = service_settings(instance, gateway.port)
        args = argparse.Namespace(
            command="concept",
            request_id=None,
            **{field: None for field in CONCEPT_FIELDS},
        )
        args.drop, args.reason, args.status = "deploy-gate", "it never fired", False
        with pytest.raises(NotSent, match="nothing was sent"):
            run_remote(args, MemoryClient(settings, "token-e"))
        assert [f.split(" -> ")[0] for f in gateway.forwarded] == [f"GET {settings.health_path}"]
    finally:
        gateway.close()


def test_an_unmerge_needs_an_id_and_a_check_is_looked_up_by_its_history(graph: GraphStore) -> None:
    undo = UnmergeCommand(note="n1", reason="restored by hand")
    with pytest.raises(SetupError, match="needs a request id"):
        unmerge_command(graph, "x", undo, Delivery(None, False))
    check = Correction(
        id="c1", note="n1", outcome=Outcome.RIGHT, reason="read the source", against=("r1",)
    )
    unused = MemoryEngine.__new__(MemoryEngine)  # a lookup is refused before the engine is used
    with pytest.raises(SetupError, match="anamnema history --note n1"):
        check_command(unused, "x", check, Delivery("a1", True))
