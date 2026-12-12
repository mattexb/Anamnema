"""``process --apply`` as a client of ``anamnema serve``: the model runs here, the service keeps
each chunk result once it has rebuilt that chunk from its own archive. A validated answer waits in
the local outbox before it is sent, so a lost reply or a restart never asks the model again; a
chunk the service cannot rebuild, or one of another assistant, is refused and nothing is saved."""

import json
import threading
from typing import Any

import pytest
from test_archive_records import client
from test_extraction import SESSION, attempts, last_attempt
from test_extraction import memory_workflow as memory_workflow
from test_extraction import workflow as workflow

from anamnema import transcript_client
from anamnema.archive_models import Record
from anamnema.cli import main
from anamnema.memory_client import Write
from anamnema.setup_config import SetupError

__all__ = ["memory_workflow", "workflow"]

SOURCE_WORDS = "Keep original sources for every note"


def _apply(workflow: Any) -> int:
    return main([*workflow["args"], "--apply"])


def _sent(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Every chunk body the client sends, recorded as it goes out."""
    bodies: list[dict[str, Any]] = []
    real = transcript_client.send_part

    def spy(remote: Any, route: Any, body: Any, request_id: str, finish: bool) -> Any:
        if "answer" in body:
            bodies.append(dict(body))
        return real(remote, route, body, request_id, finish)

    monkeypatch.setattr(transcript_client, "send_part", spy)
    return bodies


def _stored(workflow: Any) -> list[dict[str, Any]]:
    found = workflow["db"].notes_chunks.find(SESSION, {"attempt": 0})
    return sorted(found, key=lambda document: document["chunk"])


@pytest.mark.parametrize("cut", ["before-send", "after-store"])
def test_a_lost_reply_never_asks_the_model_again(
    workflow: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], cut: str
) -> None:
    """The first chunk's reply is lost, before the service saw it or after it stored it; the
    rerun sends the outbox answer or reads the stored one, and ends where one run would."""
    real = transcript_client.send_part
    lost: list[str] = []

    def cut_once(remote: Any, route: Any, body: Any, request_id: str, finish: bool) -> Any:
        if "answer" in body and not lost:
            lost.append(request_id)
            if cut == "after-store":
                real(remote, route, body, request_id, finish)
            raise SetupError("fixture lost the reply")
        return real(remote, route, body, request_id, finish)

    monkeypatch.setattr(transcript_client, "send_part", cut_once)
    assert _apply(workflow) == 2
    capsys.readouterr()
    assert len(workflow["model"].calls) == 1
    outbox = list(workflow["journal"].glob("*/*.json"))
    assert any(lost[0] in path.read_text(encoding="utf-8") for path in outbox)
    monkeypatch.setattr(transcript_client, "send_part", real)
    assert _apply(workflow) == 0
    report = json.loads(capsys.readouterr().out)
    assert len(workflow["model"].calls) == 2
    assert report["model_calls"] == 1
    assert report["notes"] == 2
    stored = _stored(workflow)
    assert [document["chunk"] for document in stored] == [0, 1]
    assert all(document["notes"][0]["source_ids"] for document in stored)


def test_the_outbox_and_the_run_journal_hold_no_transcript_text(
    workflow: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _apply(workflow) == 0
    capsys.readouterr()
    kept = [path.read_text(encoding="utf-8") for path in workflow["journal"].rglob("*.json")]
    assert kept
    assert not any(SOURCE_WORDS in text for text in kept)
    assert last_attempt(workflow)["state"] == "success"
    assert len(attempts(workflow)) == 1


def test_a_chunk_the_service_cannot_rebuild_is_refused_and_nothing_saved(
    workflow: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    bodies = _sent(monkeypatch)
    assert _apply(workflow) == 0
    capsys.readouterr()
    before = _stored(workflow)
    remote = client(workflow["options"])
    path = remote.service.chunk_path
    sent = bodies[0]
    other_run = {**sent, "run": "another-run"}
    other_chunk = {**sent, "chunk": 1}
    unknown_window = {**sent, "window": "0" * 64}
    past_the_end = {**sent, "chunk": 99}
    for number, body in enumerate((other_run, other_chunk, unknown_window, past_the_end)):
        with pytest.raises(SetupError, match="422"):
            remote.write(path, body, Write(f"tampered{number}"))
    assert _stored(workflow) == before


def test_another_assistants_session_cannot_be_written_through_this_bearer(
    workflow: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The service rebuilds from the bearer's own records: a session archived for another
    assistant is not there to rebuild, so its chunk is refused."""
    bodies = _sent(monkeypatch)
    assert _apply(workflow) == 0
    capsys.readouterr()
    sent = bodies[0]
    archive = workflow["archive"]
    owner_rows = archive.session_records(workflow["instance"], ("claude", "s"), 100)
    foreign = [
        Record(
            "someone-else",
            row.substrate,
            "s-foreign",
            row.kind,
            row.timestamp,
            row.source_line,
            row.source,
        )
        for row in owner_rows
        if row.kind == "conversation"
    ]
    archive.verify(foreign, archive.write(foreign))
    remote = client(workflow["options"])
    body = {**sent, "session": "s-foreign"}
    with pytest.raises(SetupError, match="422"):
        remote.write(remote.service.chunk_path, body, Write("foreign0"))
    assert workflow["db"].notes_chunks.count_documents({"session": "s-foreign"}) == 0


def test_two_runs_at_once_keep_each_chunk_once(workflow: Any) -> None:
    """A run that finds the other one's batch or chunk accepted and in flight holds it for
    ``--finish``; after the finish every chunk is kept once and nothing is asked again."""
    outcomes: list[Any] = []

    def run() -> None:
        outcomes.append(workflow["run"]("--apply"))

    threads = [threading.Thread(target=run) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    codes = sorted(result.returncode for result in outcomes)
    assert codes in ([0, 0], [0, 2]), [result.stderr for result in outcomes]
    for result in outcomes:
        if result.returncode == 2 and result.stdout:
            # Held at the archive: the other run's batch was accepted and in flight.
            held = json.loads(result.stdout)
            assert held["model_calls"] == 0
            assert {h["held"] for h in held["archive"]["held"]} == {"accepted"}
        elif result.returncode == 2:
            # Held at a chunk: its answer waits in the outbox for the finish.
            assert "kept in the local outbox" in result.stderr, result.stderr
    finished = workflow["run"]("--apply", "--finish")
    assert finished.returncode == 0, finished.stderr
    assert json.loads(finished.stdout)["model_calls"] == 0
    # At most each run asked once per chunk; the finish asked nothing.
    assert 2 <= len(workflow["model"].calls) <= 4
    stored = _stored(workflow)
    assert [document["chunk"] for document in stored] == [0, 1]
