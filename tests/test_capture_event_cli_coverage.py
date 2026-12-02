"""capture-events: oversized or damaged hook input, local IO faults, status, retry and archive."""

import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from test_capture_archive import archive as archive
from test_capture_archive import failed
from test_capture_events import event_queue as event_queue
from test_capture_events import payload
from test_capture_queue import queue as queue

from anamnema.capture_queue_config import CaptureDeployment
from anamnema.cli import main
from anamnema.ingest_config import archive_settings
from anamnema.setup_config import load_config


def deployment_file(deployment: CaptureDeployment, tmp_path: Path) -> Path:
    path = tmp_path / "deployment.json"
    path.write_text(deployment.model_dump_json(), encoding="utf-8")
    return path


def hook(path: Path, *flags: str) -> list[str]:
    return ["capture-events", "hook", "--deployment", str(path), "--event", "stop", *flags]


def test_hook_input_beyond_the_bound_is_refused_before_it_is_parsed(
    event_queue, tmp_path, monkeypatch, capsys
):
    path = deployment_file(event_queue.deployment, tmp_path)
    oversized = "x" * (event_queue.policy.max_input_bytes + 1)
    monkeypatch.setattr("sys.stdin", io.StringIO(oversized))
    assert main(hook(path)) == 2
    assert "exceeds configured bound" in capsys.readouterr().err


def test_damaged_hook_input_names_only_where_the_json_broke(
    event_queue, tmp_path, monkeypatch, capsys
):
    path = deployment_file(event_queue.deployment, tmp_path)
    monkeypatch.setattr("sys.stdin", io.StringIO('{"session_id": SECRET_VALUE}'))
    assert main(hook(path, "--apply")) == 0
    message = json.loads(capsys.readouterr().out)["systemMessage"]
    assert "invalid native JSON at line 1, column 16" in message
    assert "SECRET_VALUE" not in message
    monkeypatch.setattr("sys.stdin", io.StringIO("{broken"))
    assert main(hook(path)) == 2
    assert "invalid native JSON" in capsys.readouterr().err


def test_a_queue_that_cannot_be_written_reports_the_system_error_not_the_payload(
    event_queue, tmp_path, monkeypatch, capsys
):
    sealed = tmp_path / "sealed"
    sealed.mkdir()
    deployment = event_queue.deployment.model_copy(update={"state_root": sealed / "queue"})
    path = deployment_file(deployment, tmp_path)
    sealed.chmod(0o500)
    try:
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload(event_queue))))
        assert main(hook(path, "--apply")) == 0
        message = json.loads(capsys.readouterr().out)["systemMessage"]
    finally:
        sealed.chmod(0o700)
    assert "capture hook ERROR (PermissionError): Permission denied" in message


def test_a_drain_without_watch_takes_the_pending_work_once(queue, tmp_path, capsys):
    path = deployment_file(queue.deployment, tmp_path)
    arguments = ["capture-events", "drain", "--deployment", str(path)]
    assert main(arguments) == 0
    assert json.loads(capsys.readouterr().out)["mode"] == "dry-run"
    assert main([*arguments, "--apply"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["completed"] == 0
    assert report["failed"] == 0
    assert report["pending"] == 0


def test_a_watching_drain_ends_when_a_pass_used_up_the_runtime_bound(
    queue, tmp_path, capsys, monkeypatch
):
    policy = queue.policy.model_copy(update={"max_worker_seconds": 0.05, "poll_seconds": 0.01})
    policy_file = tmp_path / "queue-policy.json"
    policy_file.write_text(policy.model_dump_json(), encoding="utf-8")
    path = deployment_file(queue.deployment, tmp_path)

    def slow(_queue, *, deadline=None, seen=None):
        time.sleep(0.1)
        return {"completed": 0, "failed": 0}

    monkeypatch.setattr("anamnema.capture_event_cli.drain_capture", slow)
    arguments = ["capture-events", "drain", "--deployment", str(path), "--queue-policy"]
    assert main([*arguments, str(policy_file), "--apply", "--watch"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["worker_budget_exhausted"] is True
    assert report["busy_encounters"] == 0


def test_status_lists_the_queue_without_opening_a_store(queue, tmp_path, capsys):
    request = failed(queue)
    path = deployment_file(queue.deployment, tmp_path)
    assert main(["capture-events", "status", "--deployment", str(path)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["pending"] == []
    assert status["history"] == []
    assert [item["job"] for item in status["terminal_failed"]] == [request.id]


def test_a_retry_is_only_previewed_until_it_is_applied(queue, tmp_path, capsys):
    request = failed(queue)
    path = deployment_file(queue.deployment, tmp_path)
    base = ["capture-events", "retry", "--deployment", str(path), "--job", request.id]
    assert main([*base, "--reason", "Repaired the input"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "mode": "dry-run",
        "job": request.id,
        "retried": False,
    }
    assert queue.inspect().failed == (request,)


@pytest.mark.parametrize("accept", [False, True])
def test_an_applied_retry_puts_the_exact_job_back_and_may_rebind_the_configuration(
    queue, tmp_path, capsys, accept
):
    queue.deployment.config.write_text(load_config().model_dump_json(), encoding="utf-8")
    request = failed(queue)
    path = deployment_file(queue.deployment, tmp_path)
    arguments = ["capture-events", "retry", "--deployment", str(path), "--job", request.id]
    arguments += ["--reason", "Repaired the input", "--apply"]
    assert main([*arguments, *(["--accept-config-change"] if accept else [])]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert answer["retried"] is True
    assert answer["job"]
    assert len(queue.inspect().pending) == 1
    assert (queue.inspect().failed == (request,)) is accept


def test_archiving_a_failure_in_this_process_keeps_it_in_mongo_and_frees_the_queue(
    queue, archive, tmp_path, capsys
):
    request = failed(queue)
    port = archive.archive.database.client.address[1]
    keyring = tmp_path / "fixture-keyring"
    keyring.write_text(
        f"#!{sys.executable}\nimport sys\nsys.stdout.write('mongodb://127.0.0.1:{port}')\n",
        encoding="utf-8",
    )
    keyring.chmod(0o700)
    setup = load_config().model_dump(mode="json")
    setup["keyring"]["executable"] = str(keyring)
    setup["services"]["archive"]["port"] = port
    queue.deployment.config.write_text(json.dumps(setup), encoding="utf-8")
    archive_path = tmp_path / "archive.json"
    settings = archive.archive.settings.model_copy(
        update={"database": archive.archive.database.name}
    )
    archive_path.write_text(settings.model_dump_json(), encoding="utf-8")
    deployment = queue.deployment.model_copy(update={"archive_config": archive_path})
    path = deployment_file(deployment, tmp_path)
    arguments = ["capture-events", "archive-failure", "--deployment", str(path)]
    arguments += ["--job", request.id, "--reason", "Investigate exact terminal evidence"]
    assert main([*arguments, "--apply"]) == 0
    assert json.loads(capsys.readouterr().out)["retired"] is True
    assert not queue.inspect().failed
    assert archive.get("fixture", request.id).job == request


def test_a_failure_collection_that_shadows_a_native_one_is_refused(queue, tmp_path, capsys):
    queue.deployment.config.write_text(load_config().model_dump_json(), encoding="utf-8")
    request = failed(queue)
    native = next(iter(archive_settings().collections.values()))
    policy = tmp_path / "archive-policy.json"
    policy.write_text(json.dumps(_policy_with(native)), encoding="utf-8")
    path = deployment_file(queue.deployment, tmp_path)
    arguments = ["capture-events", "archive-failure", "--deployment", str(path)]
    arguments += ["--job", request.id, "--reason", "Investigate", "--archive-policy", str(policy)]
    assert main([*arguments, "--apply"]) == 2
    assert "overlaps a native archive collection" in capsys.readouterr().err
    assert queue.inspect().failed == (request,)


def _policy_with(collection: str) -> dict[str, Any]:
    from anamnema.capture_archive import capture_archive_policy

    return {**capture_archive_policy().model_dump(mode="json"), "collection": collection}
