"""Held briefings rebuilt across a compaction (the source project rebuild port, alignment feature 12)."""

import argparse
import io
import json
import os
from pathlib import Path
from typing import Any

import pytest
from test_nightly import _config

from anamnema import compaction_rebuild, compaction_rebuild_cli
from anamnema.archive_models import digest
from anamnema.briefing_change import Change
from anamnema.briefing_refresh import load_replacements
from anamnema.briefing_stack import HeldBrief, StackState
from anamnema.compaction_merge import Member
from anamnema.compaction_rebuild import DONE, FAILED, REPLACED, RUNNING, begin, lines, read_record
from anamnema.nightly import NightlyBriefings
from anamnema.recall_hook import RecallDeployment
from anamnema.setup_config import SetupError
from anamnema.window_hook import run_window, window_hook_policy


def _held(tmp_path: Path, owner: str, session: str, names: list[str]) -> Path:
    stack = tmp_path / "stack"
    folder = stack / digest([owner, session])
    folder.mkdir(parents=True)
    held = {n: HeldBrief(briefing=n, page=1, content_bytes=10) for n in names}
    state = StackState(instance=owner, session=session, held=held)
    written = folder / "stack.json"
    written.write_text(state.model_dump_json(), encoding="utf-8")
    written.chmod(0o600)  # as the stack writes it
    return stack


def _nightly(tmp_path: Path, owner: str) -> Any:
    briefings = NightlyBriefings(
        briefing_root=tmp_path / "briefings",
        stack_root=_held(tmp_path, owner, "s1", ["b1", "b2"]),
        judge_config=tmp_path / "judge.json",
        max_rebuilds=5,
    )
    return _config(tmp_path, owner, briefings=briefings)


def test_a_compaction_records_the_held_set_once_and_replaces_an_older_one(tmp_path: Path) -> None:
    config = _nightly(tmp_path, "aura")
    first = begin(config, "s1", "100")
    assert first is not None
    assert first["members"] == ["b1", "b2"]
    assert first["status"] == RUNNING
    assert begin(config, "s1", "100") is None  # the same compaction starts nothing
    assert begin(config, "s1", "200") is not None
    older = compaction_rebuild.record_path(config.state_directory, "aura", "s1", "100")
    assert read_record(older)["status"] == REPLACED
    assert begin(config, "s9", "100") is None  # a session holding nothing


def test_the_session_is_told_each_state_once(tmp_path: Path) -> None:
    config = _nightly(tmp_path, "aura")
    begin(config, "s1", "100")
    path = compaction_rebuild.record_path(config.state_directory, "aura", "s1", "100")
    compaction_rebuild.update(path, pid=os.getpid())
    told = lines(config.state_directory, "aura", "s1")
    assert len(told) == 1
    assert "b1, b2 are from before the compaction" in told[0]
    assert lines(config.state_directory, "aura", "s1") == []
    compaction_rebuild.update(path, status=DONE, unchanged=["b2"])
    assert lines(config.state_directory, "aura", "s1") == [
        "Briefings b2 were not rebuilt: no note on their subject was added, checked or "
        "rewritten since they were built, so they are current."
    ]
    begin(config, "s1", "300")
    gone = compaction_rebuild.record_path(config.state_directory, "aura", "s1", "300")
    compaction_rebuild.update(gone, pid=2**22 + 12345)  # no such process: the job is gone
    assert (
        "failed (the rebuild job ended before finishing)"
        in lines(config.state_directory, "aura", "s1")[0]
    )
    assert read_record(gone)["status"] == FAILED


def test_the_window_hook_starts_the_rebuild_detached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _nightly(tmp_path, "aura")
    config_path = tmp_path / "nightly.json"
    config_path.write_text(config.model_dump_json(), encoding="utf-8")
    started: list[list[str]] = []

    class Job:
        pid = 4242

        def __init__(self, command: list[str], **kwargs: Any) -> None:
            assert kwargs["start_new_session"] is True
            started.append(command)

    monkeypatch.setattr(compaction_rebuild.subprocess, "Popen", Job)
    transcript = tmp_path / "t.jsonl"
    transcript.write_text("x" * 77, encoding="utf-8")
    deployment = RecallDeployment(
        instance="aura",
        cwd=tmp_path,
        config=tmp_path / "setup.json",
        state_dir=tmp_path / "s",
        finish_config=config_path,
    )
    payload = {
        "hook_event_name": "SessionStart",
        "source": "compact",
        "session_id": "s1",
        "cwd": str(tmp_path),
        "transcript_path": str(transcript),
    }
    stream = io.StringIO(json.dumps(payload))
    assert run_window(stream, deployment, window_hook_policy()) == {}
    assert started
    assert started[0][1:6] == [
        "rebuild-session",
        "--finish-config",
        str(config_path),
        "--session",
        "s1",
    ]
    record = read_record(compaction_rebuild.record_path(config.state_directory, "aura", "s1", "77"))
    assert record["pid"] == 4242


def test_the_job_records_what_became_of_each_member(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _nightly(tmp_path, "aura")
    config_path = tmp_path / "nightly.json"
    config_path.write_text(config.model_dump_json(), encoding="utf-8")
    begin(config, "s1", "100")

    class Graph:
        def close(self) -> None:
            pass

    changes = {"b1": Change("2 added", 2, 100), "b2": Change("", 0, 100)}
    _job(monkeypatch, Graph, changes, [])
    args = argparse.Namespace(
        finish_config=config_path,
        session="s1",
        generation="100",
        config=None,
        archive_config=None,
        memory_config=None,
    )
    compaction_rebuild_cli.run_rebuild_session(args)
    record = read_record(
        compaction_rebuild.record_path(config.state_directory, "aura", "s1", "100")
    )
    assert record["status"] == DONE
    assert record["groups"] == [["b1", "b2"]]
    assert record["behind"] == {"b1": "2 added"}
    assert record["unchanged"] == ["b2"]
    assert record["resolved"] is False
    assert record["published"] is True


def _job(
    monkeypatch: pytest.MonkeyPatch,
    graph: type,
    changes: dict[str, Change],
    built: list[dict[str, Any]],
) -> None:
    """The job's store, profiles and builds replaced; b2 narrows b1; the lookup cannot run."""

    def member(_files: Any, _instance: str, name: str) -> Member:
        origins = ({"subject": f"subject {name}", "selectors": [f"note:{name}"]},)
        return Member(name, f"subject {name}", "b1" if name == "b2" else "", origins, {})

    def no_lookup(*_a: Any) -> Any:
        raise SetupError("encoder unreachable")

    def brief(_self: Any, _name: str, request: Path) -> dict[str, Any]:
        built.append(json.loads(request.read_text(encoding="utf-8")))
        cited = ["c1", "c2"]
        summary = {"briefing": "merged", "status": "ready", "metadata": {"cited": cited}}
        return {"exit": 0, "summary": summary}

    monkeypatch.setattr(compaction_rebuild_cli, "connect_graph", lambda *_a: graph())
    monkeypatch.setattr(compaction_rebuild_cli, "load_config", lambda _p: None)
    monkeypatch.setattr(compaction_rebuild_cli, "archive_settings", lambda _p: None)
    monkeypatch.setattr(compaction_rebuild_cli, "load_memory", lambda _p: None)
    monkeypatch.setattr(compaction_rebuild_cli, "member_of", member)
    monkeypatch.setattr(compaction_rebuild_cli, "resolver_for", no_lookup)
    monkeypatch.setattr(
        compaction_rebuild_cli, "change_of", lambda _g, _i, m, _p: changes[m.identity]
    )
    monkeypatch.setattr(compaction_rebuild_cli.Nightly, "brief_stage", brief)


def test_a_moved_group_is_merged_and_published_for_its_session_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _nightly(tmp_path, "aura")
    config_path = tmp_path / "nightly.json"
    config_path.write_text(config.model_dump_json(), encoding="utf-8")
    begin(config, "s1", "100")

    class Graph:
        def close(self) -> None:
            pass

    built: list[dict[str, Any]] = []
    _job(monkeypatch, Graph, {"b1": Change("9 added", 9, 10), "b2": Change("", 0, 10)}, built)
    args = argparse.Namespace(
        finish_config=config_path,
        session="s1",
        generation="100",
        config=None,
        archive_config=None,
        memory_config=None,
    )
    compaction_rebuild_cli.run_rebuild_session(args)
    assert len(built) == 1
    assert "1. subject b1\n2. subject b2" in built[0]["subject"]
    assert built[0]["selectors"] == [
        {"kind": "note", "value": "b1"},
        {"kind": "note", "value": "b2"},
    ]
    record = read_record(
        compaction_rebuild.record_path(config.state_directory, "aura", "s1", "100")
    )
    assert record["merged"] == {"b1": "merged", "b2": "merged"}
    assert record["published"] is True
    found = load_replacements(config.state_directory, "aura", 4096)
    assert found.current("b1", digest(["aura", "s1"])) == "merged"
    assert found.current("b1", digest(["aura", "s2"])) == "b1"
    assert found.replaced == {}
    assert not list((compaction_rebuild.records(config.state_directory)).glob("*/*.request.json"))
