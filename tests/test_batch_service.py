"""``batch-window run`` through the memory service: this machine keeps the prepared window, its
submission journal and the notes model, and reaches no store; the service archives, keeps each
chunk result and stores the window. A stage cut short is resumed with no effect repeated and no
model call asked again, and the payload stays until the whole job is complete."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_archive_records import isolated
from test_batch_cli import deployment
from test_memory_workflow import _cli_options
from test_memory_workflow import memory_workflow as memory_workflow

from anamnema import transcript_client
from anamnema.batch_config import WindowBatchConfig
from anamnema.batch_prepare import PreparedInputs, preparation_policy
from anamnema.batch_service import PayloadRetirement
from anamnema.cli import main
from anamnema.setup_config import SetupError

__all__ = ["memory_workflow"]


@pytest.fixture
def served_batch(memory_workflow: Any, model_service: Any, tmp_path: Path, capsys: Any) -> Any:
    owner, original, engine, server, _, _, _, archive = memory_workflow
    options = _cli_options(owner, engine, server, archive, tmp_path, model_service.port, typed=True)
    options = isolated(options, tmp_path)
    paths = {
        name: Path(options[options.index("--" + name) + 1])
        for name in ("config", "archive-config", "service-config")
    }
    setup = json.loads(paths["config"].read_text(encoding="utf-8"))
    setup["backend"] = "cpu"
    paths["config"].write_text(json.dumps(setup), encoding="utf-8")
    path, config = deployment(
        tmp_path,
        model_service.model_file,
        owner,
        setup_config=paths["config"],
        archive_config=paths["archive-config"],
        service_config=paths["service-config"],
    )
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps(original.source) + "\n", encoding="utf-8")
    prepare = ["batch-window", "prepare", "--deployment", str(path), "--file", str(source)]
    assert main([*prepare, "--session", "session-one", "--closed", "--apply"]) == 0
    identity = json.loads(capsys.readouterr().out)["inputs"][0]
    run = ["batch-window", "run", "--deployment", str(path), "--input", identity, "--apply"]
    return owner, engine, config, identity, run


def _payload(config: WindowBatchConfig, owner: str, identity: str) -> Path:
    inputs = PreparedInputs(config.inputs_root, preparation_policy())
    return inputs.path(owner, identity).parent / inputs.policy.payload_file


def test_a_window_batch_runs_through_the_service_and_resumes_asking_nothing(
    served_batch: Any, model_service: Any, capsys: Any
) -> None:
    owner, _, config, identity, run = served_batch
    assert main(run) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["complete"] and first["raw_payload_removed"]
    assert [stage["name"] for stage in first["stages"]] == ["archive", "extract", "store"]
    calls = len(model_service.calls)
    assert main([*run, "--resume", first["job"]]) == 0
    assert json.loads(capsys.readouterr().out)["complete"]
    assert len(model_service.calls) == calls
    assert not _payload(config, owner, identity).exists()
    deployment = run[run.index("--deployment") + 1]
    status = ["batch-window", "status", "--deployment", deployment, "--job", first["job"]]
    assert main(status) == 0  # read from the journal alone, no service asked
    assert json.loads(capsys.readouterr().out)
    assert len(model_service.calls) == calls


def test_a_store_cut_short_keeps_the_payload_and_a_resume_finishes_it(
    served_batch: Any, model_service: Any, capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, _, config, identity, run = served_batch
    real = transcript_client.send_part

    def store_lost(remote: Any, route: Any, body: Any, request_id: str, finish: bool) -> Any:
        if route[0].endswith("store-window"):
            raise SetupError("fixture: the service stopped before the window was stored")
        return real(remote, route, body, request_id, finish)

    with monkeypatch.context() as patch:
        patch.setattr(transcript_client, "send_part", store_lost)
        patch.setattr("anamnema.batch_service.send_part", store_lost)
        assert main(run) == 2
    failed = json.loads(capsys.readouterr().err)["error"]
    job = failed.split("window batch ")[1].split(" failed")[0]
    assert _payload(config, owner, identity).exists()
    calls = len(model_service.calls)
    assert main([*run, "--resume", job]) == 0
    done = json.loads(capsys.readouterr().out)
    assert done["complete"] and done["raw_payload_removed"]
    assert len(model_service.calls) == calls


def test_the_payload_is_never_retired_while_a_stage_is_open() -> None:
    removed: list[str] = []
    inputs = SimpleNamespace(remove_payload=lambda *named: removed.append(named[1]) or True)
    journal = SimpleNamespace(
        verify_input=lambda: None, inspect=lambda: SimpleNamespace(complete=False)
    )
    retirement = PayloadRetirement(inputs, "owner", "input")  # pyright: ignore[reportArgumentType]
    assert retirement.retire_payload(journal) is False  # pyright: ignore[reportArgumentType]
    assert removed == []
    journal.inspect = lambda: SimpleNamespace(complete=True)
    assert retirement.retire_payload(journal) is True  # pyright: ignore[reportArgumentType]
    assert removed == ["input"]
