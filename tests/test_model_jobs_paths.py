"""The receipt paths of ``model_command`` that only a race or a malformed request reaches: no
request id, one id reused for another payload, a twin that stored first, a finish that finds the
request stored at its claim or at its commit; and the selection checks of the job requests."""

import uuid
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from anamnema import model_jobs
from anamnema.graph_store import GraphStore, MemoryConflict, MemoryDenied
from anamnema.model_jobs import (
    LessonBuildCommand,
    LinkConceptsCommand,
    ModelJob,
    NamingCommand,
    brief_stored,
    lesson_job,
    model_command,
    naming_job,
    read_once,
)
from anamnema.receipts import ReceiptUnknown, receipt_for
from anamnema.service_http import Delivery
from anamnema.setup_config import SetupError, StrictModel


class Ask(StrictModel):
    """A request with one field, for a job that counts its runs."""

    word: str


def _job(counted: list[str], during: Any = None) -> ModelJob:
    def draft(pinned: dict[str, Any], part: int) -> dict[str, Any]:
        if during is not None:
            during()
        counted.append("draft")
        return {"part": part}

    def commit(bound: GraphStore, pinned: dict[str, Any], parts: list[dict[str, Any]]) -> Any:
        counted.append("commit")
        return {"done": len(parts)}

    return ModelJob("fixture-model", lambda: {"pinned": True}, draft, commit)


def _run(graph: GraphStore, owner: str, word: str, delivery: Delivery, job: Any) -> Any:
    return model_command(graph, owner, Ask(word=word), delivery, job)


@pytest.fixture
def owner() -> str:
    return "jobs-" + uuid.uuid4().hex


def test_a_request_without_an_id_or_with_an_id_used_for_another_payload_is_refused(
    graph: GraphStore, owner: str
) -> None:
    counted: list[str] = []
    with pytest.raises(SetupError, match="needs a request id"):
        _run(graph, owner, "a", Delivery(None, False), lambda: _job(counted))
    assert _run(graph, owner, "a", Delivery("reused1", False), lambda: _job(counted))["done"] == 1
    with pytest.raises(MemoryConflict, match="different operation or payload"):
        _run(graph, owner, "b", Delivery("reused1", True), lambda: _job(counted))


def test_a_twin_that_stored_first_is_answered_from_its_receipt(
    graph: GraphStore, owner: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    counted: list[str] = []
    _run(graph, owner, "a", Delivery("twin1", False), lambda: _job(counted))
    real = model_jobs.look_up_job
    looks: list[int] = []

    def missed_once(store: GraphStore, receipt: Any) -> Any:
        looks.append(1)
        if len(looks) == 1:
            raise ReceiptUnknown("the twin had not reserved yet when this one looked")
        return real(store, receipt)

    monkeypatch.setattr(model_jobs, "look_up_job", missed_once)
    again = _run(graph, owner, "a", Delivery("twin1", False), lambda: _job(counted))
    assert again["replayed"] is True and counted == ["draft", "commit"]


def test_a_finish_that_finds_the_request_stored_replays_it(graph: GraphStore, owner: str) -> None:
    counted: list[str] = []
    _run(graph, owner, "a", Delivery("stored1", False), lambda: _job(counted))
    receipt = receipt_for(owner, "stored1", "Ask", {"word": "a"})
    found = model_jobs._finish(graph, receipt, _job(counted))  # pyright: ignore[reportPrivateUsage]
    assert found["replayed"] is True and counted == ["draft", "commit"]


def test_a_finish_whose_commit_finds_the_request_stored_meanwhile_replays_it(
    graph: GraphStore, owner: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The output saved, then the service stopped before its commit. Two finishes: the second
    stores between the first's claim and its commit; the first's commit finds it stored."""
    counted: list[str] = []
    crashed = _job(counted)

    def dies(*_: Any) -> Any:
        raise RuntimeError("the output is saved, then the service died before the commit")

    with pytest.raises(RuntimeError):
        _run(graph, owner, "a", Delivery("race1", False), lambda: replace(crashed, commit=dies))
    receipt = receipt_for(owner, "race1", "Ask", {"word": "a"})
    real = graph.write
    writes: list[int] = []

    def other_first(operation: Any) -> Any:
        writes.append(1)
        if len(writes) == 2:  # the first finish's commit: the other one stores before it
            monkeypatch.setattr(graph, "write", real)
            model_jobs._finish(graph, receipt, _job(counted))  # pyright: ignore[reportPrivateUsage]
        return real(operation)

    monkeypatch.setattr(graph, "write", other_first)
    first = model_jobs._finish(graph, receipt, _job(counted))  # pyright: ignore[reportPrivateUsage]
    assert first["replayed"] is True
    assert counted.count("commit") == 1


def test_the_job_requests_refuse_a_selection_that_is_not_exactly_one() -> None:
    with pytest.raises(ValidationError, match="names its notes or asks for the pending batch"):
        NamingCommand()
    with pytest.raises(ValidationError, match="names exactly one selection"):
        LinkConceptsCommand(pending=True, status=True)
    with pytest.raises(SetupError, match="names one lesson to rebuild"):
        lesson_job(SimpleNamespace(graph=None), "me", LessonBuildCommand())  # pyright: ignore[reportArgumentType]
    settings = SimpleNamespace(max_items=5)
    builder = SimpleNamespace(
        writer=SimpleNamespace(policy=SimpleNamespace(batch=5), identity="fixture-model"),
        graph=SimpleNamespace(store=SimpleNamespace(settings=settings)),
    )
    job = naming_job(builder, "me", NamingCommand(notes=("n1", "n1")))  # pyright: ignore[reportArgumentType]
    with pytest.raises(SetupError, match="repeats an identity"):
        job.pin()


def test_a_note_gone_since_the_pin_is_left_out_of_the_read() -> None:
    def note(instance: str, identity: str) -> dict[str, Any]:
        if identity == "gone":
            raise MemoryDenied("absent")
        return {"id": identity}

    store = SimpleNamespace(note=note)
    assert read_once(store, "me", ["kept", "gone"]) == [{"id": "kept"}]  # pyright: ignore[reportArgumentType]


def test_a_stored_briefing_is_asked_for_by_an_id_it_holds(graph: GraphStore, owner: str) -> None:
    with pytest.raises(SetupError, match="by its request id"):
        brief_stored(graph, owner, Delivery(None, True))
    with pytest.raises(ReceiptUnknown, match="no briefing is stored"):
        brief_stored(graph, owner, Delivery("nobrief1", True))
