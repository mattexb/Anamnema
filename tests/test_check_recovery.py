"""A check may be committed even when the response is lost. No automatic second vote."""

import argparse
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from service_fixtures import free_port, serve_app, service_settings
from test_memory_workflow import memory_workflow as memory_workflow
from test_typed_writes import Gateway

from anamnema.graph_corrections import check_fingerprint, history
from anamnema.memory_client import MemoryClient, NotSent, Refused, ServiceFailed, Unresolved
from anamnema.memory_models import Correction, Outcome
from anamnema.memory_service import create_memory_app
from anamnema.remote_cli import run_remote

__all__ = ["memory_workflow"]


def command(folder: Path, check: Correction, owner: str = "fixture") -> argparse.Namespace:
    path = folder / "check.json"
    path.write_text(check.model_dump_json(), encoding="utf-8")
    return argparse.Namespace(
        command="check",
        file=path,
        instance=owner,
        state_dir=folder / "pace",
        card_model_file=None,
        lesson_model_file=None,
    )


@pytest.mark.parametrize("lost", ["502", "disconnect"])
def test_lost_reply_is_resolved_by_exact_history_without_a_second_write(
    memory_workflow: Any, tmp_path: Path, lost: str
) -> None:
    owner, original, engine = memory_workflow[:3]
    note = engine.search(owner, "retention")["notes"][0]["id"]
    check = Correction(
        id="expired",
        note=note,
        outcome=Outcome.OUTDATED,
        against=(original.identity,),
        reason="No longer current.",
    )
    args = command(tmp_path, check, owner)
    port = free_port()
    serve_app(create_memory_app(engine, service_settings(owner, port), {owner: "test"}), port)
    gateway = Gateway({"fixture": port}, "fixture")
    try:
        settings = service_settings(owner, gateway.port)
        client = MemoryClient(settings, "test")
        route = settings.check_command_path
        if lost == "502":
            gateway.status, gateway.status_only = 502, route
        else:
            gateway.lose, gateway.lose_only = True, route
        result = run_remote(args, client)
        assert result == {
            "check": check.id,
            "note": note,
            "recorded": True,
            "reconciled": "history",
            "applied": None,
            "rebuilds": "unknown",
        }
        assert not args.state_dir.exists()
        assert gateway.forwarded == [
            f"GET {settings.health_path} -> fixture",
            f"POST {route} -> fixture",
            f"POST {settings.history_path} -> fixture",
        ]
        assert engine.store.note(owner, note)["status"] == "outdated"
        # The same id with a changed reason is a conflict, even if its 409 gets lost.
        conflict = command(tmp_path, check.model_copy(update={"reason": "Other reason."}), owner)
        with pytest.raises(Unresolved, match="outcome unknown"):
            run_remote(conflict, client)
        gateway.status, gateway.lose = None, False
        with pytest.raises(Refused, match="409"):
            run_remote(conflict, client)
        assert gateway.forwarded[-1] == f"POST {route} -> fixture"
        assert len(history(engine.store, owner, note)) == 1
    finally:
        gateway.close()


@pytest.mark.parametrize(
    "problem",
    [
        "unavailable",
        "empty",
        "wrong-id",
        "wrong-note",
        "missing-hash",
        "duplicate",
        "malformed",
        "bad-reply",
        "wrong-owner",
    ],
)
def test_uncertainty_survives_absent_or_inconsistent_evidence(
    problem: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    check = Correction(
        id="c1", note="n1", outcome=Outcome.RIGHT, against=("source",), reason="Matches."
    )
    settings = service_settings("fixture", free_port())
    paths: list[str] = []

    def write(_: Any, path: str, *_args: Any) -> dict[str, Any]:
        paths.append(path)
        if problem == "bad-reply":
            return {"check": "different", "note": "n1", "applied": True}
        raise Unresolved("outcome unknown (HTTP 502)")

    def read(_: Any, path: str, body: dict[str, str]) -> dict[str, Any]:
        paths.append(path)
        assert body == {"note": "n1"}
        if problem == "unavailable":
            raise ServiceFailed("offline")
        event = {
            "id": "c1",
            "note": "n1",
            "instance": "fixture",
            "fingerprint": check_fingerprint(check),
        }
        return {
            "checks": {
                "empty": [],
                "bad-reply": [],
                "malformed": {},
                "wrong-id": [{**event, "id": "c2"}],
                "wrong-note": [{**event, "note": "other"}],
                "wrong-owner": [{**event, "instance": "other"}],
                "missing-hash": [{"id": "c1", "note": "n1", "instance": "fixture"}],
                "duplicate": [event, event],
            }[problem]
        }

    monkeypatch.setattr(MemoryClient, "require", lambda *_: None)
    monkeypatch.setattr(MemoryClient, "write", write)
    monkeypatch.setattr(MemoryClient, "read", read)
    with pytest.raises(Unresolved, match="outcome unknown"):
        run_remote(command(tmp_path, check), MemoryClient(settings, "test"))
    assert paths == [settings.check_command_path, settings.history_path]


def test_only_the_check_command_uses_the_longer_timeout() -> None:
    settings = service_settings("fixture", free_port(), check_command_path="/custom/check")
    client = MemoryClient(settings, "test")
    with patch("anamnema.memory_client.http.client.HTTPConnection") as connection:
        connection.return_value.connect.side_effect = OSError
        for path in (settings.check_command_path, settings.history_path):
            with pytest.raises(NotSent):
                client.read(path, {})
        assert [call.kwargs["timeout"] for call in connection.call_args_list] == [70.0, 30.0]
