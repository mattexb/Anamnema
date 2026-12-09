"""A saved web search starts one detached run that extracts and stores it, one run at a time."""

import fcntl
import io
import json
import os
import subprocess
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from anamnema.setup_config import SetupError
from anamnema.web_capture import (
    run_web_capture,
    web_capture_binding,
    web_capture_policy,
    web_kick_binding,
)
from anamnema.web_chain import (
    RUN_COMMAND,
    chain_command,
    chain_ready,
    chain_starter,
    run_chain,
    run_web_kick,
    run_web_run,
    store_round,
    web_chain_policy,
)
from anamnema.web_extract import Outcome

CAPTURE = web_capture_policy()
CHAIN = web_chain_policy()


def chain_args(tmp_path, **changed):
    values = {
        "web_dir": tmp_path / "web",
        "facts_dir": tmp_path / "facts",
        "judge_config": tmp_path / "judge.json",
        "instance": "main",
        "chain_executable": Path("/usr/bin/anamnema"),
        "store_arg": ["--config", "/etc/a.json"],
        "web_policy": None,
    }
    return Namespace(**{**values, **changed})


class Steps:
    def __init__(self, extracts, stores):
        self.extracts, self.stores, self.batches = list(extracts), list(stores), []

    def extract(self, batch):
        self.batches.append(batch)
        return self.extracts.pop(0) if self.extracts else []

    def store(self, _batch):
        item = self.stores.pop(0) if self.stores else {"files": 0, "notes": 0}
        if isinstance(item, Exception):
            raise item
        return item


def test_rounds_repeat_until_nothing_waits(tmp_path):
    steps = Steps([[Outcome("a", 2)], [Outcome("b", 1)]], [{"files": 1, "notes": 2}])
    result = run_chain(tmp_path, CAPTURE, CHAIN, (steps.extract, steps.store))
    assert (result["rounds"], result["extracted"], result["notes"]) == (3, 2, 2)
    assert result["stopped"] == "nothing waiting"
    assert set(steps.batches) == {CHAIN.chain_batch}


def test_a_failed_extraction_ends_the_run(tmp_path):
    steps = Steps([[Outcome("a", 0, "model unavailable")], [Outcome("b", 1)]], [])
    result = run_chain(tmp_path, CAPTURE, CHAIN, (steps.extract, steps.store))
    assert (result["rounds"], result["failed"]) == (1, 1)
    assert "failed" in result["stopped"]


def test_a_failed_store_ends_the_run(tmp_path):
    steps = Steps([[Outcome("a", 1)], [Outcome("b", 1)]], [SetupError("store down")])
    result = run_chain(tmp_path, CAPTURE, CHAIN, (steps.extract, steps.store))
    assert result["rounds"] == 1
    assert "store down" in result["stopped"]


def test_a_second_run_exits_while_one_holds_the_lock(tmp_path):
    held = os.open(tmp_path / CHAIN.worker_lock, os.O_WRONLY | os.O_CREAT)
    fcntl.flock(held, fcntl.LOCK_EX)
    try:
        steps = Steps([[Outcome("a", 1)]], [])
        assert run_chain(tmp_path, CAPTURE, CHAIN, (steps.extract, steps.store)) == {
            "running": True
        }
    finally:
        os.close(held)
    assert steps.batches == []


def test_the_run_command_carries_the_hook_arguments(tmp_path):
    args = chain_args(tmp_path)
    command = chain_command(args)
    assert command[:2] == ["/usr/bin/anamnema", RUN_COMMAND]
    assert "--store-arg=--config" in command
    assert "--store-arg=/etc/a.json" in command
    assert command[command.index("--facts-dir") + 1] == str(tmp_path / "facts")


def test_a_save_starts_the_run_detached(tmp_path, monkeypatch):
    started = []
    monkeypatch.setattr(
        subprocess, "Popen", lambda command, **options: started.append((command, options))
    )
    payload = {
        "session_id": "s1",
        "tool_name": "WebSearch",
        "tool_use_id": "toolu_1",
        "tool_input": {"query": "tea"},
        "tool_response": "Tea is a drink.",
    }
    args = chain_args(tmp_path)
    answer = run_web_capture(args, io.StringIO(json.dumps(payload)), chain_starter(args))
    assert answer == {}
    ((command, options),) = started
    assert command[1] == RUN_COMMAND
    assert options["start_new_session"] is True
    again = run_web_capture(args, io.StringIO(json.dumps(payload)), chain_starter(args))
    assert again == {}
    assert len(started) == 1  # the same call saved before starts nothing


def test_without_a_judge_the_save_says_it_waits(tmp_path):
    args = chain_args(tmp_path, judge_config=None)
    assert not chain_ready(args)
    assert "no judge" in str(chain_starter(args)())


def test_a_start_that_fails_is_a_notice(tmp_path, monkeypatch):
    def refuse(*_args, **_options):
        raise OSError("no fork")

    monkeypatch.setattr(subprocess, "Popen", refuse)
    assert "did not start" in str(chain_starter(chain_args(tmp_path))())


def done(returncode=0, stdout=b'{"files": 1, "notes": 4}'):
    return SimpleNamespace(returncode=returncode, stdout=stdout)


def test_a_store_round_calls_web_store_with_the_install_arguments(tmp_path, monkeypatch):
    args = chain_args(tmp_path)
    (args.facts_dir / "s1").mkdir(parents=True)
    (args.facts_dir / "s1" / "c.json").write_text("{}", encoding="utf-8")
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda command, **_: calls.append(command) or done())
    assert store_round(args, CHAIN)(3) == {"files": 1, "notes": 4}
    (command,) = calls
    assert command[:4] == ["/usr/bin/anamnema", "web-store", "--instance", "main"]
    assert command[4:6] == ["--config", "/etc/a.json"]
    assert command[-2:] == ["--limit", "3"]


def test_a_store_round_with_nothing_waiting_starts_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_k: pytest.fail("store started"))
    assert store_round(chain_args(tmp_path), CHAIN)(3) == {"files": 0, "notes": 0}


@pytest.mark.parametrize(
    "answer",
    [done(returncode=2), done(stdout=b"not json"), subprocess.TimeoutExpired("web-store", 1)],
)
def test_a_failed_store_round_is_an_error(tmp_path, monkeypatch, answer):
    args = chain_args(tmp_path)
    (args.facts_dir / "s1").mkdir(parents=True)
    (args.facts_dir / "s1" / "c.json").write_text("{}", encoding="utf-8")

    def run(*_args, **_options):
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(subprocess, "run", run)
    round_runner = store_round(args, CHAIN)
    with pytest.raises(SetupError):
        round_runner(1)


def test_web_run_refuses_missing_arguments(tmp_path):
    no_instance_args = chain_args(tmp_path, instance=None)
    with pytest.raises(SetupError):
        run_web_run(no_instance_args)


def test_the_binding_carries_the_chain(tmp_path):
    binding = web_capture_binding(
        Path("/usr/bin/anamnema"), tmp_path, CAPTURE, ("--instance", "main")
    )
    assert binding.command[-2:] == ("--instance", "main")


def test_unreadable_chain_policy_is_an_error(tmp_path):
    with pytest.raises(SetupError):
        web_chain_policy(tmp_path / "missing.json")


def test_a_capture_saved_after_the_last_round_is_still_taken(tmp_path):
    """once unlocked, the run looks again and takes a late capture."""
    late = tmp_path / "s1" / "late.json"
    calls = []

    def extract(_batch):
        calls.append(1)
        if len(calls) == 1:  # the round finds nothing, then a capture arrives
            late.parent.mkdir(parents=True, exist_ok=True)
            late.write_text("{}", encoding="utf-8")
            return []
        if late.exists():
            late.unlink()
            return [Outcome("late", 1)]
        return []

    result = run_chain(tmp_path, CAPTURE, CHAIN, (extract, lambda _b: {"files": 0, "notes": 0}))
    assert result["stopped"] == "nothing waiting"
    assert not late.exists()


def test_a_session_end_starts_a_run_only_while_a_search_waits(tmp_path, monkeypatch):
    """A run stopped by a failed round leaves searches for the next save; the end starts one."""
    started = []
    monkeypatch.setattr(
        subprocess, "Popen", lambda command, **options: started.append((command, options))
    )
    args = chain_args(tmp_path)
    assert run_web_kick(args) == {}
    assert started == []
    waiting = args.web_dir / "s1" / "waiting.json"
    waiting.parent.mkdir(parents=True)
    waiting.write_text("{}", encoding="utf-8")
    assert run_web_kick(chain_args(tmp_path, judge_config=None)) == {}
    assert started == []
    assert run_web_kick(args) == {}
    ((command, options),) = started
    assert command[1] == RUN_COMMAND
    assert options["start_new_session"] is True


def test_the_session_end_binding_carries_the_chain(tmp_path):
    binding = web_kick_binding(Path("/usr/bin/anamnema"), tmp_path, CAPTURE, ("--instance", "main"))
    assert binding.event == "SessionEnd"
    assert binding.command[1:3] == ("web-kick", "--web-dir")
    assert binding.command[-2:] == ("--instance", "main")
    with pytest.raises(SetupError):
        web_kick_binding(Path("anamnema"), tmp_path, CAPTURE, ())
