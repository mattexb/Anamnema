"""The service paths a whole run reaches only on a fault: a held completion, a held or malformed
window store in a batch, a window's deliveries in its request, and creation times that cannot
be read."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_memory_workflow import memory_workflow as memory_workflow

from anamnema import batch_service, transcript_client
from anamnema.archive_models import Snapshot
from anamnema.batch_service import ServiceStages
from anamnema.lesson_merge import created_order
from anamnema.setup_config import SetupError

__all__ = ["memory_workflow"]
HELD = {"held": True, "request_id": "r", "state": "unknown"}


def _snapshot(window: Any, tmp_path: Path) -> Snapshot:
    records = (*window.records, window.boundary)
    return Snapshot(tmp_path / "t.jsonl", "a" * 64, records, 0, 0, True)


def _first(window: Any) -> str:
    return min(record.timestamp for record in window.records)


def test_a_held_completion_is_reported_held(
    memory_workflow: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = memory_workflow[5]
    monkeypatch.setattr(transcript_client, "archive_records", lambda *_: {"held": [], "batches": 1})
    monkeypatch.setattr(
        transcript_client,
        "send_part",
        lambda _client, route, *_: {"part": 0, "records": 1} if route[0] == "/m" else HELD,
    )
    service = {"archive_complete_path": "/c", "archive_manifest_path": "/m"}
    client = SimpleNamespace(service=SimpleNamespace(**service, max_request_bytes=131072))
    done = transcript_client.archive_snapshot(
        client,  # pyright: ignore[reportArgumentType]
        None,  # pyright: ignore[reportArgumentType]
        _snapshot(window, tmp_path),
        (10, False),
    )
    assert done["held"] == [HELD] and "receipt" not in done


def test_a_window_request_carries_its_deliveries(
    memory_workflow: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = memory_workflow[5]
    sent: list[dict[str, Any]] = []
    monkeypatch.setattr(transcript_client, "archive_snapshot", lambda *_: {"held": []})

    def send(_client: Any, _route: Any, body: dict[str, Any], *_: Any) -> dict[str, Any]:
        sent.append(body)
        return HELD

    monkeypatch.setattr(transcript_client, "send_part", send)
    client = SimpleNamespace(service=SimpleNamespace(store_window_path="/w"))
    rows = [{"at": _first(window), "notes": ["n1"]}]
    report = transcript_client.store_windows(
        client,  # pyright: ignore[reportArgumentType]
        None,  # pyright: ignore[reportArgumentType]
        _snapshot(window, tmp_path),
        ("run", 10, False),
        lambda _session: rows,
    )
    assert report["status"] == "partial"
    assert sent[0]["deliveries"] == rows


def _stages(window: Any, tmp_path: Path, deliveries: Any = None) -> ServiceStages:
    stages = object.__new__(ServiceStages)
    payload = tmp_path / "input" / "manifest.json"
    stages.inputs = SimpleNamespace(  # pyright: ignore[reportAttributeAccessIssue]
        load=lambda *_: window,
        path=lambda *_: payload,
        policy=SimpleNamespace(payload_file="payload"),
    )
    stages.instance, stages.identity, stages.run_key = "owner", "input", "run"
    stages.manifest = SimpleNamespace(payload_sha256="b" * 64)  # pyright: ignore[reportAttributeAccessIssue]
    stages.client = SimpleNamespace(  # pyright: ignore[reportAttributeAccessIssue]
        service=SimpleNamespace(store_window_path="/w")
    )
    stages.journal, stages.batch_size, stages.deliveries = None, 10, deliveries  # pyright: ignore[reportAttributeAccessIssue]
    return stages


def test_a_batch_stage_held_or_malformed_on_the_service_fails_the_stage(
    memory_workflow: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = memory_workflow[5]
    monkeypatch.setattr(batch_service, "archive_snapshot", lambda *_: {"held": [HELD]})
    with pytest.raises(SetupError, match="archive is held"):
        _stages(window, tmp_path).archive_input()
    sent: list[dict[str, Any]] = []

    def held(_client: Any, _route: Any, body: dict[str, Any], *_: Any) -> dict[str, Any]:
        sent.append(body)
        return HELD

    rows = [{"at": _first(window), "notes": ["n1"]}]
    monkeypatch.setattr(batch_service, "send_part", held)
    with pytest.raises(SetupError, match="store is held"):
        _stages(window, tmp_path, lambda _session: rows).store()
    assert sent[0]["deliveries"] == rows
    monkeypatch.setattr(batch_service, "send_part", lambda *_: {"notes": "many"})
    with pytest.raises(SetupError, match="invalid verified progress counters"):
        _stages(window, tmp_path).store()


@pytest.mark.parametrize("value", [None, "no time", "2026-13-45T00:00:00Z"])
def test_a_creation_time_that_cannot_be_read_sorts_last(value: object) -> None:
    assert created_order(value) > created_order("2026-12-10T19:44:34Z")
