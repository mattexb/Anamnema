"""Window-batch runtime: the repeat-merge judge, a failing stage, and mismatched stores."""

import json
from pathlib import Path
from typing import Any

import pytest
from test_batch_cli import deployment
from test_batch_window import pipeline as pipeline
from test_memory_workflow import _cli_options
from test_memory_workflow import memory_workflow as memory_workflow

from anamnema.batch_config import WindowBatchConfig
from anamnema.batch_runtime import window_runtime
from anamnema.batch_window import WindowStages
from anamnema.cli import main
from anamnema.extraction_store import ExtractionStore
from anamnema.merge_policy import merge_policy
from anamnema.setup_config import SetupError, load_config


def merge_file(tmp_path: Path) -> Path:
    data = json.loads(merge_policy().model_dump_json())
    path = tmp_path / "merge.json"
    path.write_text(json.dumps({**data, "enabled": True}), encoding="utf-8")
    return path


def prepared(
    memory_workflow: Any, model_service: Any, tmp_path: Path, capsys: Any, **changes: Any
) -> tuple[Path, WindowBatchConfig, str]:
    owner, original, engine, server, _, _, _, archive = memory_workflow
    options = _cli_options(owner, engine, server, archive, tmp_path, model_service.port)
    paths = {
        name: Path(options[options.index("--" + name) + 1])
        for name in ("config", "archive-config", "memory-config", "search-config")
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
        memory_config=paths["memory-config"],
        search_config=paths["search-config"],
        **changes,
    )
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps(original.source) + "\n", encoding="utf-8")
    prepare = ["--deployment", str(path), "--file", str(source), "--session", "session-one"]
    assert main(["batch-window", "prepare", *prepare, "--closed", "--apply"]) == 0
    return path, config, json.loads(capsys.readouterr().out)["inputs"][0]


def test_an_enabled_repeat_merge_without_its_model_file_is_refused(tmp_path: Path) -> None:
    config = WindowBatchConfig(
        instance="fixture",
        inputs_root=tmp_path / "inputs",
        jobs_root=tmp_path / "jobs",
        model_file=tmp_path / "model.gguf",
        merge_config=merge_file(tmp_path),
    )
    runtime = window_runtime(config, "a" * 64)
    with pytest.raises(SetupError, match="explicit merge model file"):
        with runtime:
            pytest.fail("the runtime must not open")


@pytest.mark.parametrize("memory_workflow", ["unloaded-three"], indirect=True)
def test_a_run_with_the_repeat_merge_enabled_assembles_its_judge(
    memory_workflow: Any, model_service: Any, tmp_path: Path, capsys: Any
) -> None:
    path, _, identity = prepared(
        memory_workflow,
        model_service,
        tmp_path,
        capsys,
        merge_config=merge_file(tmp_path),
        merge_model_file=model_service.model_file,
    )
    arguments = ["batch-window", "run", "--deployment", str(path), "--input", identity, "--apply"]
    assert main(arguments) == 0
    assert json.loads(capsys.readouterr().out)["complete"]


@pytest.mark.parametrize("memory_workflow", ["unloaded-three"], indirect=True)
def test_a_failing_stage_is_reported_with_the_job_it_belongs_to(
    memory_workflow: Any, model_service: Any, tmp_path: Path, capsys: Any
) -> None:
    path, _, identity = prepared(memory_workflow, model_service, tmp_path, capsys)
    model_service.overrides["/v1/chat/completions"] = (500, {"error": "fixture failure"})
    arguments = ["batch-window", "run", "--deployment", str(path), "--input", identity, "--apply"]
    assert main(arguments) == 2
    assert "window batch" in capsys.readouterr().err


@pytest.mark.parametrize("memory_workflow", ["unloaded-three"], indirect=True)
def test_stages_over_different_stores_are_refused(pipeline: Any) -> None:
    _, _, _, core, _, _ = pipeline
    other = ExtractionStore(
        core.extraction.database,
        core.extraction.config,
        core.extraction.notes,
        core.extraction.speech,
    )
    window_config = load_config()
    with pytest.raises(SetupError, match="share the same verified archive"):
        WindowStages(core.archive, other, core.provider, core.loader, window_config)


@pytest.mark.parametrize("memory_workflow", ["unloaded-three"], indirect=True)
def test_a_stage_that_reports_a_non_integer_counter_is_refused(
    pipeline: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, _, core, _, _ = pipeline
    core.archive.archive_input()

    class Fake:
        def __init__(self, *_: Any) -> None:
            return

        def run(self, _: Any) -> dict[str, Any]:
            return {
                "created_chunks": 1,
                "reused_chunks": 0,
                "model_calls": "two",
                "notes": 1,
                "flagged_notes": 0,
            }

    monkeypatch.setattr("anamnema.batch_window.Extractor", Fake)
    with pytest.raises(SetupError, match="invalid verified progress counters"):
        core.extract()
