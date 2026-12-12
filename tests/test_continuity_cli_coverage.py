"""The lifecycle commands run in this process: archive sync, precompute and precompact."""

import io
import json
from pathlib import Path
from typing import Any

import pytest
from test_continuity import continuity as continuity
from test_snapshot_producer import cleaned, transcript
from test_snapshot_producer import producer as producer
from test_snapshot_sync import snapshots as snapshots

from anamnema.cli import main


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
