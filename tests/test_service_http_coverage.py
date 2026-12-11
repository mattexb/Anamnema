"""Bounded JSON service: empty credentials, rate window, health, response and error mapping."""

import asyncio
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient

from anamnema.graph_store import MemoryConflict
from anamnema.memory_models import MemoryInputError
from anamnema.service_config import ServiceSettings, load_service
from anamnema.service_http import JsonService
from anamnema.setup_config import SetupError, StrictModel

HEADERS = {"Authorization": "Bearer fixture-token"}


class Probe(StrictModel):
    value: int


def service(operation: Any, **limits: Any) -> tuple[JsonService, TestClient, ServiceSettings]:
    settings = load_service().model_copy(update=limits)
    http = JsonService(settings, {"fixture": "fixture-token"}, "Synthetic")
    http.post("/probe", Probe, operation, "Synthetic probe")
    return http, TestClient(http.app), settings


@pytest.mark.parametrize(
    "tokens",
    [{}, {"a": "same-token", "b": "same-token"}, {"a": ""}, {"": "token"}, {"a": "with space"}],
)
def test_the_service_refuses_missing_or_shared_credentials(tokens: dict[str, str]):
    loaded_service = load_service()
    with pytest.raises(SetupError, match="distinct nonempty"):
        JsonService(loaded_service, tokens, "Synthetic")


def test_the_health_route_answers_only_an_authenticated_caller():
    _, client, settings = service(lambda owner, body: {"ok": True})
    assert client.get(settings.health_path).status_code == 401
    answered = client.get(settings.health_path, headers=HEADERS)
    assert answered.status_code == 200
    assert answered.json() == {"status": "ok", "api": 1, "capabilities": []}
    assert answered.headers["X-Anamnema-API"] == "1"


def test_the_rate_window_resets_after_its_period():
    _, client, _ = service(
        lambda owner, body: {"ok": True}, requests_per_period=1, rate_period_seconds=1.0
    )
    assert client.post("/probe", headers=HEADERS, json={"value": 1}).status_code == 200
    assert client.post("/probe", headers=HEADERS, json={"value": 1}).status_code == 429
    time.sleep(1.1)
    assert client.post("/probe", headers=HEADERS, json={"value": 1}).status_code == 200


def test_an_answer_that_is_not_json_is_a_dependency_failure():
    _, client, _ = service(lambda owner, body: {"payload": object()})
    refused = client.post("/probe", headers=HEADERS, json={"value": 1})
    assert refused.status_code == 503
    assert "invalid response" in refused.text


def test_an_answer_over_the_response_limit_is_refused():
    _, client, _ = service(lambda owner, body: {"text": "x" * 200}, max_response_bytes=64)
    assert client.post("/probe", headers=HEADERS, json={"value": 1}).status_code == 413


def test_conflicts_and_input_errors_map_to_their_statuses():
    def operation(owner: str, body: Probe) -> dict[str, Any]:
        if body.value == 1:
            raise MemoryConflict("secret detail")
        raise MemoryInputError("value out of range")

    _, client, _ = service(operation)
    conflict = client.post("/probe", headers=HEADERS, json={"value": 1})
    assert conflict.status_code == 409
    assert "secret detail" not in conflict.text
    invalid = client.post("/probe", headers=HEADERS, json={"value": 2})
    assert invalid.status_code == 422
    assert "value out of range" in invalid.text


def test_a_body_that_never_arrives_times_out():
    http, _, settings = service(lambda owner, body: {"ok": True}, body_timeout_seconds=0.05)
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        await asyncio.sleep(30)
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/probe",
        "raw_path": b"/probe",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"authorization", b"Bearer fixture-token"), (b"content-length", b"10")],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 80),
    }
    asyncio.run(http.app(scope, receive, send))
    assert sent[0]["status"] == 408
    assert settings.body_timeout_seconds == 0.05
