"""Every command the parser offers is routed by ``main``, never left to fall through to setup."""

import argparse
from importlib import metadata

import pytest

from anamnema import cli
from anamnema.memory_cli import COMMANDS


def test_every_parsed_command_has_a_route() -> None:
    tables = (cli._ROUTES, cli._HOOKS)  # pyright: ignore[reportPrivateUsage]
    routed = {name for table in tables for name in table} | set(COMMANDS)
    offered: set[str] = set()
    for action in cli._parser()._actions:
        if isinstance(action, argparse._SubParsersAction):
            offered |= set(action.choices)
    # setup is main's own last branch: it takes whatever no earlier branch routed.
    assert offered - routed == {"setup"}


def test_version_names_the_installed_release(capsys: pytest.CaptureFixture[str]) -> None:
    """The owner, 2026-12-06: the VM test had no way to ask which release was installed."""
    with pytest.raises(SystemExit) as stopped:
        cli._parser().parse_args(["--version"])  # pyright: ignore[reportPrivateUsage]
    assert stopped.value.code == 0
    assert capsys.readouterr().out.strip() == f"anamnema {metadata.version('anamnema')}"
