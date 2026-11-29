"""Every command the parser offers is routed by ``main``, never left to fall through to setup."""

import argparse
import re
from pathlib import Path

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
