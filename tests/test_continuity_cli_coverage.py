"""The lifecycle commands run in this process: archive sync, precompute and precompact."""

import io
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from test_continuity import continuity as continuity
from test_snapshot_producer import cleaned, transcript
from test_snapshot_producer import producer as producer
from test_snapshot_sync import queued
from test_snapshot_sync import snapshots as snapshots

from anamnema.cli import main
from anamnema.setup_config import load_config
from anamnema.snapshot_archive import MongoSnapshots


def test_sync_apply_uploads_the_spooled_snapshot_through_the_keyring_uri(
    continuity: Any, snapshots: MongoSnapshots, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = queued(continuity)
    client = snapshots.archive.database.client
    uri = f"mongodb://127.0.0.1:{client.address[1]}"
    fixture = tmp_path / "fixture-keyring"
    fixture.write_text(
        f"#!{sys.executable}\nimport sys\nsys.stdout.write({uri!r})\n", encoding="utf-8"
    )
    fixture.chmod(0o700)
    setup = load_config().model_dump(mode="json")
    setup["keyring"]["executable"] = str(fixture)
    setup["services"]["archive"]["port"] = client.address[1]
    setup_file = tmp_path / "setup.json"
    setup_file.write_text(json.dumps(setup), encoding="utf-8")
    config = tmp_path / "continuity.json"
    config.write_text(continuity.config.model_dump_json(), encoding="utf-8")
    archive = tmp_path / "archive.json"
    settings = snapshots.archive.settings.model_copy(
        update={"database": snapshots.archive.database.name}
    )
    archive.write_text(settings.model_dump_json(), encoding="utf-8")
    command = ["continuity", "sync", "--session", "session-one", "--continuity-config", str(config)]
    command += ["--archive-config", str(archive), "--config", str(setup_file), "--apply"]
    assert main(command) == 0
    assert json.loads(capsys.readouterr().out)["removed"] == 1
    assert not target.exists()
    assert snapshots.archive.database[snapshots.policy.collection].count_documents({}) == 1


def _worker_file(producer: Any, tmp_path: Path) -> Path:
    config = tmp_path / "worker.json"
    config.write_text(producer.worker.model_dump_json(), encoding="utf-8")
    return config


def test_precompute_stages_the_snapshot_a_worker_wrote(
    producer: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    core = tmp_path / "core-config.json"
    command = ["continuity", "precompute", "--continuity-config", str(core)]
    command += ["--session", "session-one", "--transcript", str(transcript(tmp_path))]
    command += ["--trigger", "manual", "--worker-config", str(_worker_file(producer, tmp_path))]
    assert main(command) == 0
    output = capsys.readouterr()
    assert json.loads(output.out)["snapshot"]["applied"] is False
    assert "continuity SUCCESS" in output.err
    cleaned(producer)


def test_precompact_reads_the_native_event_and_prints_nothing(
    producer: Any,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {
        "hook_event_name": "PreCompact",
        "session_id": "session-one",
        "transcript_path": str(transcript(tmp_path)),
        "trigger": "auto",
        "cwd": str(tmp_path),
    }
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    command = [
        "continuity",
        "precompact",
        "--continuity-config",
        str(tmp_path / "core-config.json"),
    ]
    command += ["--worker-config", str(_worker_file(producer, tmp_path))]
    assert main(command) == 0
    output = capsys.readouterr()
    assert json.loads(output.out) == {}
    assert "continuity SUCCESS" in output.err
    cleaned(producer)
