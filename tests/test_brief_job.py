"""``brief --apply`` on the memory service's judge: the service composes the briefing once per
request id, the client saves its files under its own briefing root, a rebuild of a current
briefing asks no judge, and a client that failed while saving recovers the composed briefing by
its request id without another judge call."""

import argparse
import json
import re
import shlex
from pathlib import Path
from typing import Any

import pytest
from service_fixtures import graph_commands
from test_briefing_builder import answer
from test_briefing_builder import briefing as briefing
from test_memory_workflow import _cli_options
from test_memory_workflow import memory_workflow as memory_workflow
from test_native_judge import judge as judge
from test_native_judge import reply, success

from anamnema import remote_cli
from anamnema.briefing_builder import BriefBuilder
from anamnema.briefing_files import BriefFiles, brief_file_policy
from anamnema.cli import main
from anamnema.remote_cli import run_remote, through_service
from anamnema.setup_config import SetupError

__all__ = ["briefing", "judge", "memory_workflow"]


def args(root: Path, owner: str, **fields: Any) -> argparse.Namespace:
    base = {
        "apply": True,
        "dry_run": False,
        "judge_config": None,
        "judge_policy": None,
        "rebuild": None,
        "request": None,
        "briefing_root": root,
        "briefing_files_config": None,
        "briefing_config": None,
        "request_id": None,
        "finish": False,
        "materialize": None,
    }
    return argparse.Namespace(command="brief", instance=owner, **{**base, **fields})


def setup(briefing: Any, tmp_path: Path) -> tuple[str, str, Any, Any, Path]:
    owner, identity, builder, worker = briefing
    composer = BriefBuilder(
        builder.graph, builder.sources, worker, builder.policy, builder.speech, None
    )
    client = graph_commands(builder.graph, owner, briefer=composer)
    asked = tmp_path / "request.json"
    asked.write_text(
        json.dumps(
            {"subject": "fixture retention", "selectors": [{"kind": "note", "value": identity}]}
        ),
        encoding="utf-8",
    )
    return owner, identity, client, worker, asked


def called(worker: Any) -> bool:
    """Whether the judge was asked since the marker was last cleared."""
    marker = worker.config.cwd / "args.json"
    found = marker.exists()
    if found:
        marker.unlink()
    return found


def test_an_apply_is_composed_on_the_service_and_the_dry_run_stays_here(tmp_path: Path) -> None:
    assert through_service(args(tmp_path, "o"))
    assert not through_service(args(tmp_path, "o", apply=False, dry_run=True))
    with pytest.raises(SystemExit):
        main(["brief", "--instance", "o", "--judge-config", "j.json"])


def test_a_briefing_is_composed_on_the_service_and_saved_here_once(
    briefing: Any, tmp_path: Path
) -> None:
    owner, identity, client, worker, asked = setup(briefing, tmp_path)
    root = tmp_path / "client-briefings"
    reply(worker, success(structured_output=answer()))
    done = run_remote(args(root, owner, request=asked), client)
    assert done["status"] == "ready" and done["metadata"]["read"] == [identity]
    assert called(worker)
    manifest, pages = BriefFiles(root, brief_file_policy()).read(owner, done["briefing"])
    assert manifest.metadata["subject"] == "fixture retention"
    assert identity in pages[0].read_text(encoding="utf-8")


def test_a_rebuild_of_a_current_briefing_asks_no_judge(briefing: Any, tmp_path: Path) -> None:
    owner, _, client, worker, asked = setup(briefing, tmp_path)
    root = tmp_path / "client-briefings"
    reply(worker, success(structured_output=answer()))
    first = run_remote(args(root, owner, request=asked), client)
    assert called(worker)
    again = run_remote(args(root, owner, rebuild=first["briefing"]), client)
    assert again["unchanged"] and again["briefing"] == first["briefing"]
    assert not called(worker)


def failing_save(monkeypatch: pytest.MonkeyPatch) -> None:
    def disk_full(*_: Any) -> Any:
        raise OSError("no space left on the briefing root")

    monkeypatch.setattr(remote_cli, "saved", disk_full)


def reported_id(error: SetupError) -> str:
    """The request id the failure names, and the recovery command it gives."""
    found = re.search(r"--materialize (\w+) --briefing-root ", str(error))
    assert found, str(error)
    return found.group(1)


def listing(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*")) if root.exists() else []


def test_a_failed_save_names_its_id_and_the_briefing_is_saved_from_that_id_alone(
    briefing: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The id is the client's own random one, never patched: the failure reports it with the
    recovery command, a lookup by it writes nothing, and ``--materialize`` with only the id and
    the target directory saves the briefing without the judge."""
    owner, identity, client, worker, asked = setup(briefing, tmp_path)
    root = tmp_path / "client-briefings"
    reply(worker, success(structured_output=answer()))
    with monkeypatch.context() as patch:
        failing_save(patch)
        with pytest.raises(SetupError, match="composed on the memory service") as caught:
            run_remote(args(root, owner, request=asked), client)
    request_id = reported_id(caught.value)
    assert called(worker)
    before = listing(root)
    looked = run_remote(args(root, owner, request=asked, request_id=request_id), client)
    assert looked["state"] == "stored" and listing(root) == before  # a lookup writes nothing
    done = run_remote(args(root, owner, apply=False, materialize=request_id), client)
    assert not called(worker)
    assert done["status"] == "ready" and done["metadata"]["read"] == [identity]
    assert done["request_id"] == request_id
    assert BriefFiles(root, brief_file_policy()).read(owner, done["briefing"])


def test_a_rebuild_is_saved_from_its_id_where_the_prior_briefing_is_absent(
    briefing: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed briefing rebuilds; its save fails; the composed rebuild is saved into another
    directory that never held the prior briefing."""
    owner, _, client, worker, asked = setup(briefing, tmp_path)
    root = tmp_path / "client-briefings"
    reply(worker, success(is_error=True))
    first = run_remote(args(root, owner, request=asked), client)
    assert first["status"] == "failed" and called(worker)
    reply(worker, success(structured_output=answer()))
    with monkeypatch.context() as patch:
        failing_save(patch)
        with pytest.raises(SetupError) as caught:
            run_remote(args(root, owner, rebuild=first["briefing"]), client)
    request_id = reported_id(caught.value)
    assert called(worker)
    elsewhere = tmp_path / "other-briefings"
    done = run_remote(args(elsewhere, owner, apply=False, materialize=request_id), client)
    assert not called(worker)
    assert done["status"] == "ready" and done["rebuilt_from"] == first["briefing"]
    assert not done["unchanged"]
    assert BriefFiles(elsewhere, brief_file_policy()).read(owner, done["briefing"])


def test_the_command_line_prints_the_recovery_and_materialize_runs_it(
    memory_workflow: Any, judge: Any, tmp_path: Path, capsys: Any
) -> None:
    """Through ``main`` and ``anamnema serve`` with its judge: the root cannot be written, the
    error prints the recovery invocation, and that invocation, once the root is writable,
    saves the briefing with no judge call."""
    owner, _, engine, encoder, _, _, _, archive = memory_workflow
    identity = engine.search(owner, "retention")["notes"][0]["id"]
    deployment = tmp_path / "judge.json"
    deployment.write_text(judge.config.model_dump_json(), encoding="utf-8")
    options = _cli_options(
        owner,
        engine,
        encoder,
        archive,
        tmp_path,
        typed=True,
        serve_args=("--briefing-judge-config", str(deployment)),
    )
    asked = tmp_path / "request.json"
    asked.write_text(
        json.dumps({"subject": "retention", "selectors": [{"kind": "note", "value": identity}]}),
        encoding="utf-8",
    )
    root = tmp_path / "briefings"
    root.mkdir()
    root.chmod(0o500)  # readable, not writable: the save fails after the service composed it
    reply(judge, success(structured_output=answer()))
    argv = ["brief", "--request", str(asked), "--briefing-root", str(root), "--apply"]
    try:
        assert main([*argv, *options]) == 2
    finally:
        root.chmod(0o700)
    error = json.loads(capsys.readouterr().err)["error"]
    assert called(judge) and listing(root) == []
    recovery = shlex.split(error.split("save it with: ", 1)[1])
    assert recovery[:2] == ["anamnema", "brief"] and "--materialize" in recovery
    assert main([*recovery[1:], *options]) == 0
    done = json.loads(capsys.readouterr().out)
    assert not called(judge) and done["status"] == "ready"
    assert BriefFiles(root, brief_file_policy()).read(owner, done["briefing"])
