"""Actual local CLI preparation, resource assembly, resumable engines and offline status."""

import json

from test_memory_workflow import memory_workflow as memory_workflow

from anamnema.batch_config import WindowBatchConfig
from anamnema.cli import main


def deployment(tmp_path, model_file, owner="fixture", **changes):
    config = WindowBatchConfig(
        instance=owner,
        inputs_root=tmp_path / "inputs",
        jobs_root=tmp_path / "jobs",
        model_file=model_file,
        **changes,
    )
    path = tmp_path / "batch.json"
    path.write_text(config.model_dump_json(), encoding="utf-8")
    return path, config


def test_prepare_and_run_previews_never_load_setup_secrets_or_start_services(tmp_path, capsys):
    path, config = deployment(
        tmp_path, tmp_path / "absent-model.gguf", setup_config=tmp_path / "absent-setup.json"
    )
    source = tmp_path / "source.jsonl"
    source.write_text(
        json.dumps(
            {
                "type": "user",
                "timestamp": "2026-01-01T10:00:00Z",
                "message": "Synthetic owned decision.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    args = [
        "batch-window",
        "prepare",
        "--deployment",
        str(path),
        "--file",
        str(source),
        "--session",
        "session-one",
    ]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["closed_windows"] == 0
    assert report["pending_records"] == 1
    assert not config.inputs_root.exists()
    assert not config.jobs_root.exists()
    assert main([*args, "--closed"]) == 0
    assert json.loads(capsys.readouterr().out)["closed_windows"] == 1
    assert not config.inputs_root.exists()
    original = source.read_bytes()
    assert main([*args, "--closed", "--apply"]) == 0
    identity = json.loads(capsys.readouterr().out)["inputs"][0]
    assert source.read_bytes() == original
    assert main(["batch-window", "run", "--deployment", str(path), "--input", identity]) == 0
    assert json.loads(capsys.readouterr().out)["infrastructure_accessed"] is False
    assert not config.jobs_root.exists()


def test_a_run_without_the_memory_service_is_refused_before_any_store(tmp_path, capsys):
    path, config = deployment(tmp_path, tmp_path / "model.gguf", setup_config=tmp_path / "absent")
    source = tmp_path / "source.jsonl"
    row = {"type": "user", "timestamp": "2026-01-01T10:00:00Z", "message": "Synthetic decision."}
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")
    prepare = ["batch-window", "prepare", "--deployment", str(path), "--file", str(source)]
    assert main([*prepare, "--session", "session-one", "--closed", "--apply"]) == 0
    identity = json.loads(capsys.readouterr().out)["inputs"][0]
    run = ["batch-window", "run", "--deployment", str(path), "--input", identity, "--apply"]
    assert main(run) == 2
    assert "needs the deployment's service_config" in capsys.readouterr().err
    assert not config.jobs_root.exists()


def test_unknown_job_status_is_visible_and_creates_nothing(tmp_path, capsys):
    path, config = deployment(tmp_path, tmp_path / "absent-model.gguf")
    assert main(["batch-window", "status", "--deployment", str(path), "--job", "a" * 64]) == 2
    assert "absent or invalid" in json.loads(capsys.readouterr().err)["error"]
    assert not config.jobs_root.exists()
    assert not config.inputs_root.exists()
