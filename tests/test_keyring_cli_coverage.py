"""``anamnema keyring``: refused run commands, a failing start and the environment handed over."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from test_secret_service import command
from test_secret_service import keyring as keyring

from anamnema.cli import main
from anamnema.keyring_cli import add_keyring, run_keyring
from anamnema.setup_config import SetupError

REFERENCE = "FIXTURE_SECRET=fixture/local:password"


def _error(capsys: pytest.CaptureFixture[str]) -> str:
    return str(json.loads(capsys.readouterr().err)["error"])


def _run(path: Path, *tail: str) -> list[str]:
    return ["keyring", "run", "--config", str(path), "--apply", "--secret", REFERENCE, *tail]


def test_run_needs_the_separator_and_a_program(
    keyring: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    _, path, _ = keyring
    assert main(_run(path)) == 2
    assert "requires -- followed by an absolute program" in _error(capsys)
    assert main(_run(path, sys.executable, "-c", "pass")) == 2
    assert "requires -- followed by an absolute program" in _error(capsys)


def test_run_needs_an_absolute_program_that_exists(
    keyring: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    _, path, root = keyring
    assert main(_run(path, "--", "python3")) == 2
    assert "available absolute executable" in _error(capsys)
    assert main(_run(path, "--", str(tmp_path / "absent"))) == 2
    assert "available absolute executable" in _error(capsys)
    assert not (root / "arguments.json").exists()


def test_run_hands_the_exact_secret_to_the_program_environment_only(
    keyring: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _, path, root = keyring
    value = " exact secret \n"
    (root / "fixture-secret.txt").write_text(value, encoding="utf-8")
    started: list[tuple[str, list[str], dict[str, str]]] = []

    def record(program: str, arguments: list[str], environment: dict[str, str]) -> None:
        started.append((program, arguments, environment))

    monkeypatch.setattr(os, "execve", record)
    assert main(_run(path, "--", sys.executable, "-c", "pass")) == 2
    assert "unexpectedly returned without exec" in _error(capsys)
    program, arguments, environment = started[0]
    assert (program, arguments) == (sys.executable, [sys.executable, "-c", "pass"])
    assert environment["FIXTURE_SECRET"] == value
    assert "FIXTURE_SECRET" not in os.environ
    assert value not in capsys.readouterr().out


def test_run_refuses_a_value_that_cannot_live_in_an_environment(
    keyring: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    _, path, root = keyring
    (root / "fixture-secret.txt").write_text("before\x00after", encoding="utf-8")
    assert main(_run(path, "--", sys.executable)) == 2
    assert "cannot be placed in a process environment" in _error(capsys)


def test_run_says_when_the_child_cannot_start_and_withholds_the_value(
    keyring: Any, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    _, path, root = keyring
    (root / "fixture-secret.txt").write_text("synthetic-canary", encoding="utf-8")
    not_executable = tmp_path / "plain-file"
    not_executable.write_text("not a program", encoding="utf-8")
    not_executable.chmod(0o600)
    assert main(_run(path, "--", str(not_executable))) == 2
    message = _error(capsys)
    assert "keyring child cannot start (PermissionError); values withheld" in message
    assert "synthetic-canary" not in message


class _Undecodable:
    def read(self, _size: int) -> str:
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")


def test_a_value_piped_in_that_is_not_utf8_is_refused(keyring: Any) -> None:
    _, path, _ = keyring
    parser = argparse.ArgumentParser()
    add_keyring(parser)
    args = parser.parse_args([*command(path, "put", "--apply", "--confirm-replace", "--stdin")[1:]])
    Undecodable = _Undecodable()
    with pytest.raises(SetupError, match="not valid UTF-8"):
        run_keyring(args, Undecodable)
