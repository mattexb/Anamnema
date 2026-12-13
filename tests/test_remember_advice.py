"""``remember`` through the service: a stored advice note is linked to its activities and placed
in a lesson by the same command finishing in the background, each step a model job on the service
under an id drawn from the remember request's; a step that cannot run leaves the note stored and
says how to finish."""

import argparse
import sys
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import pytest
from service_fixtures import free_port, service_settings

from anamnema import remember_background
from anamnema.memory_client import NoRecord, Unresolved, Write
from anamnema.remote_cli import run_remote
from anamnema.setup_config import SetupError

CHAIN = {"notes": 1, "placed": False, "reason": "left to the finishing chain"}


class Client:
    """Records every write; ``refuse`` names the paths the service refuses."""

    def __init__(self, kind_answer: dict[str, Any], refuse: tuple[str, ...] = ()) -> None:
        self.service = service_settings("owner", free_port())
        self.answer, self.refuse = kind_answer, refuse
        self.writes: list[tuple[str, dict[str, Any], Write]] = []
        # What the lookup after a refusal finds: by default, no record of the step.
        self.after: Any = lambda _: NoRecord("HTTP 404: no record of this request id")

    def require(self, _: str) -> None:
        return None

    def write(self, path: str, body: dict[str, Any], write: Write) -> dict[str, Any]:
        self.writes.append((path, body, write))
        if path in self.refuse and write.resolve:
            raise self.after(self)
        if path in self.refuse:
            raise SetupError("memory service answered HTTP 422: no model for this build")
        if path == self.service.remember_command_path:
            return dict(self.answer)
        return {"status": "complete", "path": path}


def args(kind: str, **fields: Any) -> argparse.Namespace:
    base: dict[str, Any] = {
        "command": "remember",
        "instance": "owner",
        "kind": kind,
        "text": "The cache filled the disk.",
        "author": None,
        "session": None,
        "record": None,
        "entity": [],
        "event_time": None,
        "project": None,
        "said_by": None,
        "request_id": None,
        "finish": False,
        "card_model_file": None,
        "lesson_model_file": None,
    }
    return argparse.Namespace(**{**base, **fields})


STORED = {"state": "stored", "note": "n1", "link_step": CHAIN, "lesson_step": CHAIN}
# The model steps run in the finishing run; a first send leaves them to it in the background.
FINISHING = {"request_id": "rem3", "finish": True}


def test_a_first_send_stores_the_note_and_leaves_the_steps_to_a_background_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    start = Mock()
    monkeypatch.setattr(remember_background.process_start, "start", start)
    monkeypatch.setattr(sys, "argv", ["anamnema", "remember", "--kind", "rule", "--text", "x"])
    client = Client(STORED)
    done = run_remote(args("rule"), cast(Any, client))
    assert [path for path, _, _ in client.writes] == [client.service.remember_command_path]
    assert done["lesson_step"] == CHAIN and done["note"] == "n1"  # the service answer only
    request = done["request_id"]
    (command,) = [call.args[0] for call in start.call_args_list]
    assert command == [sys.executable, "-m", "anamnema", "remember", "--kind", "rule"] + [
        "--text",
        "x",
        "--request-id",
        request,
        "--finish",
    ]
    steps = done["advice_steps"]
    assert steps["state"] == "running in the background"
    log = Path(steps["log"])
    assert log.name == f"{request}.log" and log.stat().st_mode & 0o777 == 0o600
    assert steps["again"].endswith(f"--request-id {request} --finish")


def test_advice_is_linked_and_placed_on_the_service_under_ids_drawn_from_its_request() -> None:
    client = Client(STORED)
    done = run_remote(args("failure", request_id="rem1", finish=True), cast(Any, client))
    paths = [path for path, _, _ in client.writes]
    service = client.service
    assert paths == [
        service.remember_command_path,
        service.link_concepts_path,
        service.lesson_build_path,
    ]
    assert client.writes[1][1] == {"notes": ["n1"], "apply": True}
    assert client.writes[2][1] == {"notes": ["n1"]}
    assert done["link_step"]["status"] == "complete" and done["lesson_step"]["status"] == "complete"
    again = Client(STORED)
    run_remote(args("failure", request_id="rem1", finish=True), cast(Any, again))
    first_ids = [w.request_id for _, _, w in client.writes[1:]]
    assert first_ids == [w.request_id for _, _, w in again.writes[1:]]  # a replay replays them
    assert len(set(first_ids)) == 2


def test_a_refused_step_is_read_then_given_the_one_way_on_from_its_state() -> None:
    """Never accepted: the parent replays it under the same id. Accepted: finish it by its own
    id. No answer to the lookup either: look it up first. Stored: its result."""
    lesson_path = service_settings("o", 1).lesson_build_path
    client = Client(STORED, refuse=(lesson_path,))
    done = run_remote(args("rule", **FINISHING), cast(Any, client))
    assert done["note"] == "n1" and done["link_step"]["status"] == "complete"
    step = done["lesson_step"]
    assert (step["done"], step["state"]) == (False, "not_accepted")
    assert step["next"].endswith("--finish") and "remember" in step["next"]
    accepted = Client(STORED, refuse=(lesson_path,))
    accepted.after = lambda _: {"state": "accepted", "parts_saved": 0, "parts": 1}

    step = run_remote(args("rule", **FINISHING), cast(Any, _answering(accepted)))["lesson_step"]
    assert step["state"] == "accepted"
    assert step["next"] == (
        f"finish it: anamnema build-lessons --instance owner --note n1 "
        f"--request-id {step['request_id']} --finish"
    )
    silent = Client(STORED, refuse=(lesson_path,))
    silent.after = lambda _: Unresolved("lookup gave no outcome (answer lost)")
    step = run_remote(args("rule", **FINISHING), cast(Any, silent))["lesson_step"]
    assert step["state"] == "unknown" and step["next"].startswith("look it up first:")
    assert not step["next"].endswith("--finish")
    stored = Client(STORED, refuse=(lesson_path,))
    stored.after = lambda _: {"state": "stored", "result": {"status": "complete"}}
    step = run_remote(args("rule", **FINISHING), cast(Any, _answering(stored)))["lesson_step"]
    assert step["status"] == "complete" and step["replayed"]


def _answering(client: Client) -> Client:
    """A client whose lookup after a refusal answers with ``after``'s value, not an error."""
    original = client.write

    def write(path: str, body: dict[str, Any], write: Write) -> dict[str, Any]:
        if path in client.refuse and write.resolve:
            client.writes.append((path, body, write))
            return client.after(client)
        return original(path, body, write)

    vars(client)["write"] = write  # the instance's own write, swapped
    return client


def test_a_fact_or_a_lookup_runs_no_model_step() -> None:
    fact = Client({**STORED})
    run_remote(args("fact"), cast(Any, fact))
    assert len(fact.writes) == 1
    lookup = Client({**STORED})
    done = run_remote(args("failure", request_id="rem2"), cast(Any, lookup))
    assert len(lookup.writes) == 1 and done["lesson_step"] == CHAIN


def test_a_lookup_answer_without_a_known_state_leaves_the_step_unknown() -> None:
    """Only an explicit accepted, or stored with a result object, is acted on: anything else is
    looked up again, never finished, and never breaks the remember that stored the note."""
    lesson_path = service_settings("o", 1).lesson_build_path
    for odd in ({}, {"state": "lost"}, {"state": "stored", "result": "pages"}, {"state": None}):
        client = Client(STORED, refuse=(lesson_path,))
        client.after = lambda _, odd=odd: odd
        done = run_remote(args("rule", **FINISHING), cast(Any, _answering(client)))
        step = done["lesson_step"]
        assert done["note"] == "n1"
        assert step["state"] == "unknown" and step["next"].startswith("look it up first:"), odd
        assert "--finish" not in step["next"]
