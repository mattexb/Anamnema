"""The typed client's reading of every answer: refusal, unresolved, or a plain read failure."""

from __future__ import annotations

import argparse
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from service_fixtures import service_settings
from test_typed_writes import DROP, client, receipts_of, reviews
from test_typed_writes import sites as sites

from anamnema.graph_store import GraphStore, StoreUnavailable
from anamnema.memory_client import MemoryClient, NotSent, ServiceFailed, Unresolved, Write
from anamnema.receipts import apply_once, receipt_for
from anamnema.remote_cli import CONCEPT_FIELDS, client_for, run_remote
from anamnema.service_protocol import API_HEADER


class Scripted:
    """A server that answers every request with one scripted status, version and body."""

    def __init__(self, status: int, body: bytes, version: str | None = "1") -> None:
        self.status, self.body, self.version = status, body, version
        scripted = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def answer(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(length)
                self.send_response(scripted.status)
                if scripted.version is not None:
                    self.send_header(API_HEADER, scripted.version)
                self.send_header("Content-Length", str(len(scripted.body)))
                self.end_headers()
                self.wfile.write(scripted.body)

            do_GET = answer
            do_POST = answer

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.client = MemoryClient(
            service_settings("x", int(self.server.server_address[1]), max_response_bytes=64),
            "token",
        )

    def __enter__(self) -> Scripted:
        return self

    def __exit__(self, *_: object) -> None:
        self.server.shutdown()
        self.server.server_close()


WRITE = Write("abc123")


def test_a_versioned_refusal_on_a_read_is_a_read_failure_with_its_reason() -> None:
    with Scripted(403, b'{"detail": "belongs to another assistant"}') as fake:
        with pytest.raises(ServiceFailed, match="HTTP 403: belongs to another assistant"):
            fake.client.read("/v1/search", {})


@pytest.mark.parametrize(
    ("body", "why"),
    [
        (b"not json", "not JSON"),
        (b"[1, 2]", "not an object"),
        (b'{"x": "' + b"y" * 80 + b'"}', "exceeds the configured limit"),
    ],
)
def test_a_malformed_answer_to_a_write_leaves_it_unresolved(body: bytes, why: str) -> None:
    with Scripted(200, body) as fake:
        with pytest.raises(Unresolved, match=why):
            fake.client.write("/v1/commands/concept", {}, WRITE)


def test_a_write_without_a_request_id_names_the_read_that_shows_its_state() -> None:
    with Scripted(502, b"gateway", version=None) as fake:
        with pytest.raises(Unresolved, match="read it with history"):
            fake.client.write("/v1/unmerge", {}, Write(None, state_hint="read it with history"))
        with pytest.raises(Unresolved, match="read the current state"):
            fake.client.write("/v1/unmerge", {}, Write(None))


def test_an_error_without_a_readable_reason_says_so() -> None:
    with Scripted(409, b"<html>conflict</html>") as fake:
        with pytest.raises(Exception, match="no reason given"):
            fake.client.write("/v1/commands/concept", {}, WRITE)
    with Scripted(409, b'{"other": 1}') as fake:
        with pytest.raises(Exception, match="no reason given"):
            fake.client.write("/v1/commands/concept", {}, WRITE)


def test_a_request_over_the_bound_is_never_sent() -> None:
    with Scripted(200, b"{}") as fake:
        small = MemoryClient(fake.client.service.model_copy(update={"max_request_bytes": 4}), "t")
        with pytest.raises(NotSent, match="nothing was sent"):
            small.write("/v1/commands/concept", {"long": "payload"}, WRITE)


def test_capabilities_come_only_from_a_versioned_health_answer() -> None:
    with Scripted(200, b'{"status": "ok"}') as fake:
        assert fake.client.capabilities() == set()
    with Scripted(503, b"{}") as fake:
        with pytest.raises(ServiceFailed, match="health answered HTTP 503"):
            fake.client.capabilities()
    with Scripted(200, b"{}", version=None) as fake:
        with pytest.raises(ServiceFailed, match="without the service's version"):
            fake.client.capabilities()


def test_the_same_write_sent_again_answers_its_stored_outcome(sites: Any) -> None:
    graph, _, settings, owner, _, tokens = sites
    memory, write = client(settings, tokens, owner), Write("again1")
    first = memory.write(settings.concept_command_path, DROP, write)
    second = memory.write(settings.concept_command_path, DROP, write)
    assert second == {**first, "replayed": True}
    assert len(reviews(graph, owner)) == 1
    assert receipts_of(graph, owner) == 1


def test_a_store_failure_that_is_not_the_constraint_is_reported_as_it_is(
    graph: GraphStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    def down(_operation: Any) -> Any:
        raise StoreUnavailable("graph write failed (ServiceUnavailable); safe to resume")

    monkeypatch.setattr(graph, "write", down)
    with pytest.raises(StoreUnavailable, match="ServiceUnavailable"):
        apply_once(graph, receipt_for("x", "id1", "op", {}), lambda _tx: {})


def test_a_command_without_an_access_entry_sends_nothing(tmp_path: Any) -> None:
    path = tmp_path / "service.json"
    path.write_text(service_settings("someone", 1).model_dump_json(), encoding="utf-8")
    args = argparse.Namespace(instance="nobody", service_config=path)
    with pytest.raises(NotSent, match="no access entry"):
        client_for(args)


def test_the_remote_commands_check_their_own_input_before_sending() -> None:
    with Scripted(200, b"{}") as fake:
        base = {"question": "q", "page": 1, "at": None}
        bad = argparse.Namespace(command="search", facet=["no-equals"], **base)
        with pytest.raises(Exception, match="kind=value"):
            run_remote(bad, fake.client)
        for at, why in (("yesterday", "ISO"), ("2026-11-01T09:00", "offset")):
            late = argparse.Namespace(command="search", facet=[], **{**base, "at": at})
            with pytest.raises(Exception, match=why):
                run_remote(late, fake.client)
        dated = argparse.Namespace(
            command="search", facet=[], **{**base, "at": "2026-11-01T09:00+01:00"}
        )
        assert run_remote(dated, fake.client) == {}
        with pytest.raises(Exception, match="does not go through"):
            run_remote(argparse.Namespace(command="brief"), fake.client)


def test_a_concept_decision_without_a_reason_is_refused_before_sending() -> None:
    with Scripted(200, b"{}") as fake:
        fields = dict.fromkeys(CONCEPT_FIELDS)
        args = argparse.Namespace(command="concept", request_id=None, **{**fields, "drop": "x"})
        with pytest.raises(Exception, match="needs --reason"):
            run_remote(args, fake.client)


def test_a_command_answers_503_only_when_the_store_failed_and_422_for_bad_input() -> None:
    from fastapi.testclient import TestClient

    from anamnema.service_http import JsonService
    from anamnema.setup_config import SetupError, StrictModel

    class Body(StrictModel):
        fail: str

    def operation(_instance: str, body: Body, _delivery: Any) -> dict[str, Any]:
        if body.fail == "store":
            raise StoreUnavailable("graph write failed (ServiceUnavailable)")
        raise SetupError("a decision needs a reason")

    settings = service_settings("x", 1)
    service = JsonService(settings, {"x": "token-x"}, "probe")
    service.post("/v1/commands/probe", Body, operation, "probe", "probe")
    web = TestClient(service.app)
    headers = {"Authorization": "Bearer token-x"}
    store = web.post("/v1/commands/probe", json={"fail": "store"}, headers=headers)
    bad = web.post("/v1/commands/probe", json={"fail": "input"}, headers=headers)
    assert (store.status_code, bad.status_code) == (503, 422)
    assert store.headers[API_HEADER] == bad.headers[API_HEADER] == "1"


@pytest.mark.parametrize(
    ("status", "body"),
    [(302, b'{"concept": "x", "decision": "drop"}'), (200, b'{"concept": "x"}')],
)
def test_only_a_2xx_with_the_operation_result_counts_as_applied(status: int, body: bytes) -> None:
    with Scripted(status, body) as fake:
        with pytest.raises(Unresolved):
            fake.client.write(
                "/v1/commands/concept", {}, Write("abc123", expect=("concept", "decision"))
            )


def test_a_lookup_that_is_refused_keeps_the_original_id_and_proves_nothing() -> None:
    with Scripted(404, b'{"detail": "no record"}') as fake:
        with pytest.raises(Unresolved) as looked:
            fake.client.write("/v1/commands/unmerge", {}, Write("abc123", resolve=True))
    said = str(looked.value)
    assert "lookup of request abc123 gave no outcome" in said
    assert "does not show the write failed or applied" in said
    assert "--request-id abc123" in said


def test_a_check_with_a_local_model_file_is_refused_before_anything_is_sent(tmp_path: Any) -> None:
    with Scripted(200, b"{}") as fake:
        for flag in ("card_model_file", "lesson_model_file"):
            args = argparse.Namespace(
                command="check",
                file=tmp_path / "absent.json",
                state_dir=None,
                card_model_file=None,
                lesson_model_file=None,
            )
            setattr(args, flag, tmp_path / "model.gguf")
            with pytest.raises(NotSent, match="service's own models"):
                run_remote(args, fake.client)


@pytest.mark.parametrize("command", ["unmerge", "check"])
def test_a_write_an_older_service_does_not_offer_is_never_sent(command: str, tmp_path: Any) -> None:
    check = tmp_path / "check.json"
    check.write_text(
        '{"id": "c1", "note": "n1", "outcome": "right", "reason": "the source says so", '
        '"against": ["r1"]}',
        encoding="utf-8",
    )
    args = argparse.Namespace(
        command=command,
        note="n1",
        reason="wrong merge",
        request_id=None,
        file=check,
        state_dir=None,
        card_model_file=None,
        lesson_model_file=None,
    )
    with Scripted(200, b'{"status": "ok", "capabilities": []}') as fake:
        with pytest.raises(NotSent, match="does not offer"):
            run_remote(args, fake.client)
