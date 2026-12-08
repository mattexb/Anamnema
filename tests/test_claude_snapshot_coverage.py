"""PreCompact input and snapshot transcripts: every refusal before a worker could start."""

import json
import stat
from pathlib import Path
from typing import Any

import pytest

from anamnema.setup_config import SetupError
from anamnema.snapshot_policy import SnapshotWorkerConfig, producer_policy
from anamnema.speech_policy import speech_policy
from anamnema.substrates.claude_snapshot import precompact_event, snapshot_dialogue

POLICY = producer_policy()


@pytest.fixture
def worker(tmp_path: Path) -> SnapshotWorkerConfig:
    executable = tmp_path / "worker-tool"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(stat.S_IRWXU)
    folder = tmp_path / "work"
    folder.mkdir()
    return SnapshotWorkerConfig(executable=executable, cwd=folder, input_root=tmp_path / "inputs")


def payload(worker: SnapshotWorkerConfig, **changes: Any) -> dict[str, Any]:
    fields = POLICY.hook_fields
    transcript = worker.cwd.parent / "session.jsonl"
    base = {
        fields["event"]: POLICY.hook_event,
        fields["session"]: "session-one",
        fields["transcript"]: str(transcript),
        fields["trigger"]: "manual",
        fields["cwd"]: str(worker.cwd),
    }
    renamed = {fields.get(key, key): value for key, value in changes.items()}
    return {**base, **renamed}


def test_a_valid_precompact_event_names_its_session_transcript_and_trigger(worker):
    event = precompact_event(payload(worker), worker, POLICY)
    assert (event.session, event.trigger) == ("session-one", "manual")
    assert event.transcript == worker.cwd.parent / "session.jsonl"
    assert event.project == worker.cwd


@pytest.mark.parametrize("bad", [[], "text", None, 5])
def test_the_input_must_be_an_object(worker, bad):
    with pytest.raises(SetupError, match="must be an object"):
        precompact_event(bad, worker, POLICY)


def test_another_hook_event_is_refused(worker):
    stop_payload = payload(worker, event="Stop")
    with pytest.raises(SetupError, match="does not match PreCompact"):
        precompact_event(stop_payload, worker, POLICY)


@pytest.mark.parametrize("key", ["session", "transcript", "trigger", "cwd"])
@pytest.mark.parametrize("value", [None, 5, "  "])
def test_every_routing_field_is_required_text(worker, key, value):
    blank_field_payload = payload(worker, **{key: value})
    with pytest.raises(SetupError, match=f"requires {key}"):
        precompact_event(blank_field_payload, worker, POLICY)


@pytest.mark.parametrize("key", ["transcript", "cwd"])
def test_paths_must_be_absolute(worker, key):
    relative_path_payload = payload(worker, **{key: "relative/path"})
    with pytest.raises(SetupError, match="paths must be absolute"):
        precompact_event(relative_path_payload, worker, POLICY)


def test_a_session_in_any_project_compacts_with_the_deployment_worker(worker, tmp_path):
    """The session's cwd is its project; the worker and its folder stay the deployment's."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    event = precompact_event(payload(worker, cwd=str(elsewhere)), worker, POLICY)
    assert event.session and event.transcript.is_absolute()


def test_a_transcript_line_with_a_timestamp_that_is_not_text_is_refused(tmp_path):
    transcript = tmp_path / "session.jsonl"
    line = {"type": "user", "message": {"content": "Keep the sources."}, "timestamp": 5}
    transcript.write_text(json.dumps(line) + "\n", encoding="utf-8")
    speech_rules = speech_policy()
    with pytest.raises(SetupError, match="timestamp must be text"):
        snapshot_dialogue(transcript, "fixture", "session-one", POLICY, speech_rules)


def test_a_synthetic_model_name_is_not_taken_as_the_session_model(tmp_path):
    def line(model, text):
        return json.dumps(
            {
                "type": "assistant",
                "message": {"model": model, "content": [{"type": "text", "text": text}]},
                "timestamp": "2026-12-01T10:00:00Z",
            }
        )

    transcript = tmp_path / "session.jsonl"
    transcript.write_text(
        "\n".join([line("real-model", "First."), line("<synthetic>", "Second.")]) + "\n",
        encoding="utf-8",
    )
    found = snapshot_dialogue(transcript, "fixture", "session-one", POLICY, speech_policy())
    assert found.model == "real-model"
