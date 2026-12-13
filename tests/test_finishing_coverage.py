"""The finishing pass: an unreadable config, an owner with nothing to do, rebuilds, a command."""

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from test_finishing import Recorder, _config
from test_finishing import owner as owner
from test_memory_workflow import _cli_options
from test_memory_workflow import memory_workflow as memory_workflow

from anamnema.briefing_refresh import load_replacements
from anamnema.cli import main
from anamnema.finishing import FinishingBriefings, FinishingPass, finishing_config
from anamnema.setup_config import SetupError

UNUSED = ("--search-config", "--retrieval-config")


@pytest.mark.parametrize("content", [None, b"\xff\xfe", b'{"unknown": 1}'])
def test_a_finishing_configuration_that_cannot_be_read_is_refused(tmp_path: Path, content) -> None:
    path = tmp_path / "finish.json"
    if content is not None:
        path.write_bytes(content)
    with pytest.raises(SetupError, match="invalid finishing-chain configuration"):
        finishing_config(path)


def briefings(tmp_path: Path, **changes: Any) -> FinishingBriefings:
    values: dict[str, Any] = {
        "briefing_root": tmp_path / "bundles",
        "stack_root": tmp_path / "stacks",
        "judge_config": tmp_path / "judge.json",
        "service_config": tmp_path / "service.json",
        "max_rebuilds": 5,
    }
    return FinishingBriefings(**{**values, **changes})


def test_an_owner_with_nothing_pending_runs_neither_naming_nor_lessons(
    graph: Any, tmp_path: Path
) -> None:
    recorder = Recorder()
    record = FinishingPass(_config(tmp_path, "finishing-empty-owner"), graph, recorder).run()
    verbs = [command[1] for command in recorder.commands]
    assert "name-notes" not in verbs
    assert "build-lessons" not in verbs
    assert record["failed"] == []


def test_a_compaction_rebuild_runs_the_named_bundles_under_the_chain_lock(
    graph: Any, owner: str, tmp_path: Path
) -> None:
    recorder = Recorder()
    config = _config(tmp_path, owner, briefings=briefings(tmp_path))
    results = FinishingPass(config, graph, recorder).rebuild(["bundle-a", "bundle-b"])
    assert [r["exit"] for r in results] == [0, 0]
    rebuilt = [c[c.index("--rebuild") + 1] for c in recorder.commands]
    assert rebuilt == ["bundle-a", "bundle-b"]


def test_a_rebuild_kept_behind_is_recorded_for_the_session_to_hear(
    graph: Any, owner: str, tmp_path: Path
) -> None:
    config = _config(tmp_path, owner, briefings=briefings(tmp_path))

    def runner(command: list[str], _deadline: float, _limit: int) -> dict[str, Any]:
        summary = {"status": "partial", "unchanged": True, "behind": "two notes changed"}
        return {"exit": 0, "seconds": 0.0, "summary": summary}

    FinishingPass(config, graph, runner).rebuild(["bundle-a"])
    recorded = load_replacements(config.state_directory, owner, 4096)
    assert recorded.behind == {"bundle-a": "two notes changed"}
    assert recorded.replaced == {}


def test_a_briefing_stage_builds_one_request_and_needs_a_stage_to_do_it(
    graph: Any, owner: str, tmp_path: Path
) -> None:
    request = tmp_path / "request.json"
    plain = FinishingPass(_config(tmp_path, owner), graph, Recorder())
    with pytest.raises(SetupError, match="no briefing stage"):
        plain.brief_stage("window", request)
    recorder = Recorder()
    config = _config(tmp_path, owner, briefings=briefings(tmp_path))
    result = FinishingPass(config, graph, recorder).brief_stage("window", request)
    assert result["exit"] == 0
    command = recorder.commands[0]
    assert command[1] == "brief"
    assert command[command.index("--request") + 1] == str(request)
    assert command[command.index("--service-config") + 1] == str(tmp_path / "service.json")
    assert "--judge-config" not in command  # the service judges; no local judge is named
    assert command[command.index("--briefing-root") + 1] == str(tmp_path / "bundles")
    unserved = _config(tmp_path, owner, briefings=briefings(tmp_path, service_config=None))
    with pytest.raises(SetupError, match="needs the memory service"):
        FinishingPass(unserved, graph, Recorder()).brief_stage("window", request)


def test_a_chain_opened_without_its_graph_refuses_the_stages_that_read_it(
    tmp_path: Path, owner: str
) -> None:
    with pytest.raises(SetupError, match="opened without the graph"):
        _ = FinishingPass(_config(tmp_path, owner), None, Recorder()).graph


def test_the_command_runs_the_chain_with_real_child_processes(
    memory_workflow, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    instance, _, engine, server, _, _, _, archive = memory_workflow
    child = tmp_path / "fixture-anamnema"
    child.write_text(f"#!{sys.executable}\nprint('{{\"ran\": true}}')\n", encoding="utf-8")
    child.chmod(0o700)
    options = _cli_options(instance, engine, server, archive, tmp_path)
    kept: list[str] = []
    skip = False
    for value in options[2:]:
        if skip:
            skip = False
        elif value in UNUSED:
            skip = True
        else:
            kept.append(value)
    config = _config(tmp_path, instance, executable=child, lesson_model_file=child)
    path = tmp_path / "finish.json"
    path.write_text(config.model_dump_json(), encoding="utf-8")
    assert main(["finish", "--finish-config", str(path), *kept]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["failed"] == []
    assert any(stage["stage"] == "links" for stage in record["stages"])
