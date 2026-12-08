"""A typed command fills what it was not given from the installation; a typed option wins."""

import argparse
import json

import pytest

from anamnema import installed, settings_files
from anamnema.cli import main
from anamnema.setup_config import SetupError


def _deployment(tmp_path, finish=None):
    folder = tmp_path / "install"
    folder.mkdir(exist_ok=True)
    data = {
        "instance": "assistant",
        "cwd": str(folder),
        "config": str(folder / "setup.json"),
        "memory_config": str(folder / "memory.json"),
        "state_dir": str(folder / "state"),
        "briefing_root": str(folder / "briefings"),
        "stack_root": str(folder / "stacks"),
        "continuity_config": str(folder / "continuity.json"),
    }
    if finish is not None:
        data["finish_config"] = str(finish)
    path = folder / "recall.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _args(**given):
    return argparse.Namespace(**given)


def test_without_an_install_a_needed_option_names_itself():
    args = _args(instance=None, note="n1", installed_needs=("instance",))
    with pytest.raises(SetupError, match="--instance not given and not installed"):
        installed.complete(args)


def test_nothing_missing_reads_nothing():
    args = _args(instance="mine", note="n1")
    installed.complete(args)
    assert args.instance == "mine"


def test_the_installed_deployment_fills_what_was_not_typed(tmp_path):
    path = _deployment(tmp_path)
    settings_files.save("installation.json", {"recall_deployment": str(path)})
    args = _args(
        instance=None,
        deployment=None,
        memory_config=None,
        state_dir=None,
        briefing_root=tmp_path / "typed",
        archive_config=None,
    )
    installed.complete(args)
    assert args.instance == "assistant"
    assert args.deployment == path
    assert args.memory_config == path.parent / "memory.json"
    assert args.state_dir == path.parent / "state"
    assert args.briefing_root == tmp_path / "typed"
    assert args.archive_config is None


def test_a_typed_deployment_is_the_source_without_an_install(tmp_path):
    path = _deployment(tmp_path)
    args = _args(deployment=path, stack_root=None, continuity_config=None)
    installed.complete(args)
    assert args.stack_root == path.parent / "stacks"
    assert args.continuity_config == path.parent / "continuity.json"


def test_the_judge_comes_from_the_finishing_chain(tmp_path, monkeypatch):
    finish = tmp_path / "finish.json"
    path = _deployment(tmp_path, finish)

    class Briefings:
        judge_config = tmp_path / "judge.json"

    class Chain:
        briefings = Briefings()

    class NoBriefings:
        briefings = None

    monkeypatch.setattr(installed, "nightly_config", lambda _path: Chain())
    args = _args(deployment=path, judge_config=None)
    installed.complete(args)
    assert args.judge_config == tmp_path / "judge.json"
    monkeypatch.setattr(installed, "nightly_config", lambda _path: NoBriefings())
    args = _args(deployment=path, judge_config=None)
    installed.complete(args)
    assert args.judge_config is None


def test_without_a_finishing_chain_there_is_no_judge_to_fill(tmp_path):
    args = _args(deployment=_deployment(tmp_path), judge_config=None)
    installed.complete(args)
    assert args.judge_config is None


def test_a_typed_command_without_its_instance_stops_before_running(capsys):
    assert main(["source", "--note", "n1"]) == 2
    error = json.loads(capsys.readouterr().err)["error"]
    assert "--instance not given and not installed" in error


def test_the_installation_record_must_be_valid():
    settings_files.save("installation.json", {"recall_deployment": 5})
    with pytest.raises(SetupError, match="invalid installation record"):
        installed.installation()
