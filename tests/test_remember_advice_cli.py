"""``remember`` through the real command line and ``anamnema serve``, the client holding no
model: a stored advice note is linked and placed on the service's models, by the same command
finishing in the background; an interrupted lesson step is finished by the command its answer
prints, and replaying the parent adds nothing; a step the service refuses before accepting it
runs once the model is there, by the parent."""

import json
import shlex
from typing import Any
from unittest.mock import Mock

import pytest
from extraction_fixtures import completion
from test_lesson_workflow import answer as lesson_answer
from test_memory_workflow import _cli_options
from test_memory_workflow import memory_workflow as memory_workflow

from anamnema import remember_background
from anamnema.cli import main
from anamnema.lesson_policy import lesson_policy

__all__ = ["memory_workflow"]

TEXT = "Retention was guessed and the decision was lost; read the source first."
REMEMBER = ["remember", "--kind", "failure", "--text", TEXT]
LINK = {"links": {"n1": ["code-quality-gate"]}, "proposed": {}}


def options(memory_workflow: Any, model_service: Any, tmp_path: Any, models: bool) -> list[str]:
    owner, _, engine, encoder, _, _, _, archive = memory_workflow
    model = str(model_service.model_file)
    serve = ["--concept-links-model-file", model]
    if models:
        serve += ["--lesson-model-file", model]
    model_service.context = lesson_policy().answer_tokens + model_service.token_count
    tmp_path.mkdir(parents=True, exist_ok=True)
    return _cli_options(
        owner,
        engine,
        encoder,
        archive,
        tmp_path,
        model_service.port,
        typed=True,
        serve_args=tuple(serve),
    )


def run(argv: list[str], capsys: Any) -> dict[str, Any]:
    assert main(argv) == 0, capsys.readouterr().err
    return json.loads(capsys.readouterr().out)


def background(argv: list[str], capsys: Any, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A first send stores the note and starts its finishing run; that run, the same command
    with the request id and ``--finish``, is run here in its place and its answer returned."""
    start = Mock()
    monkeypatch.setattr(remember_background.process_start, "start", start)
    monkeypatch.setattr("sys.argv", ["anamnema", *argv])
    first = run(argv, capsys)
    assert first["state"] == "stored"
    assert first["advice_steps"]["state"] == "running in the background"
    (command,) = [call.args[0] for call in start.call_args_list]
    assert command[3:] == [*argv, "--request-id", first["request_id"], "--finish"]
    return run(command[3:], capsys)


def effects(memory_workflow: Any, note: str) -> tuple[int, int]:
    """How many concept links and lesson episodes the note has."""
    _, _, engine, *_ = memory_workflow
    store = engine.store
    (row,) = store.read(
        f"MATCH (n:{store.settings.note_label} {{note_id:$note}}) "
        f"OPTIONAL MATCH (n)-[a:APPLIES_WHEN]->(:{store.settings.concept_label}) "
        "WITH n, count(a) AS links "
        f"OPTIONAL MATCH (n)-[e:EPISODE_OF]->(:{store.settings.lesson_label}) "
        "RETURN links, count(e) AS episodes",
        note=note,
    )
    return int(row["links"]), int(row["episodes"])


def printed(command: str, extra: list[str]) -> list[str]:
    """The command an answer prints, as the command line takes it, with this test's settings."""
    words = shlex.split(command.split(": ", 1)[1])
    assert words[0] == "anamnema"
    return [*words[1:], *extra]


def test_an_advice_note_is_linked_and_placed_and_an_interrupted_step_finished_once(
    memory_workflow: Any,
    model_service: Any,
    tmp_path: Any,
    capsys: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    both = options(memory_workflow, model_service, tmp_path, models=True)
    model_service.chat_replies.append(completion(json.dumps(LINK)))
    model_service.chat_replies.append(completion("not json"))  # the lesson call is cut short
    done = background([*REMEMBER, *both], capsys, monkeypatch)
    note = str(done["note"])
    assert done["state"] == "stored" and done["link_step"]["status"] == "complete"
    step = done["lesson_step"]
    assert step["done"] is False and step["state"] == "accepted", step
    assert effects(memory_workflow, note) == (1, 0)
    lesson_answer(model_service)
    finished = run(printed(step["next"], both), capsys)
    assert finished["status"] == "success", finished
    assert effects(memory_workflow, note) == (1, 1)
    calls = len(model_service.calls)
    again = run([*REMEMBER, "--request-id", done["request_id"], "--finish", *both], capsys)
    assert again["link_step"]["replayed"] and again["lesson_step"]["replayed"]
    assert len(model_service.calls) == calls and effects(memory_workflow, note) == (1, 1)


def test_a_step_refused_before_it_is_accepted_runs_by_the_parent_once_the_model_is_there(
    memory_workflow: Any,
    model_service: Any,
    tmp_path: Any,
    capsys: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    linking = options(memory_workflow, model_service, tmp_path / "a", models=False)
    model_service.chat_replies.append(completion(json.dumps(LINK)))
    done = background([*REMEMBER, *linking], capsys, monkeypatch)
    note, step = str(done["note"]), done["lesson_step"]
    assert step["state"] == "not_accepted" and "no model" in step["reason"]
    assert f"--request-id {done['request_id']} --finish" in step["next"]
    assert effects(memory_workflow, note) == (1, 0)
    both = options(memory_workflow, model_service, tmp_path / "b", models=True)
    lesson_answer(model_service)
    calls = len(model_service.calls)
    again = run([*REMEMBER, "--request-id", done["request_id"], "--finish", *both], capsys)
    assert again["link_step"]["replayed"] and again["lesson_step"]["status"] == "success"
    assert len(model_service.calls) == calls + 1  # the lesson call alone
    assert effects(memory_workflow, note) == (1, 1)
