"""Every command the parser offers is routed by ``main``, never left to fall through to setup."""

import argparse
import re
from importlib import metadata
from pathlib import Path

import pytest

from anamnema import cli
from anamnema.memory_cli import COMMANDS

HOOKS = {"recall-hook", "action-hook", "result-hook", "window-hook", "review-hook"}


def test_every_parsed_command_has_a_route() -> None:
    source = Path(cli.__file__).read_text(encoding="utf-8")
    routed = set(re.findall(r'args\.command == "([a-z-]+)"', source)) | set(COMMANDS) | HOOKS
    offered: set[str] = set()
    for action in cli._parser()._actions:
        if isinstance(action, argparse._SubParsersAction):
            offered |= set(action.choices)
    # setup is main's own last branch: it takes whatever no earlier branch routed.
    assert offered - routed == {"setup"}


def test_version_names_the_installed_release(capsys: pytest.CaptureFixture[str]) -> None:
    """Matteo, 2026-12-06: the VM test had no way to ask which release was installed."""
    with pytest.raises(SystemExit) as stopped:
        cli._parser().parse_args(["--version"])  # pyright: ignore[reportPrivateUsage]
    assert stopped.value.code == 0
    assert capsys.readouterr().out.strip() == f"anamnema {metadata.version('anamnema')}"
