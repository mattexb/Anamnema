"""What the installation knows, filled into a command the user or the assistant types.

The installer records one fact in the settings folder (``installation.json``): the recall
deployment it wrote. That file already names the instance and every path a typed command
needs (the setup, archive and memory configuration, the briefing and stack roots, the
continuity configuration, the finishing chain and its judge). So a printed command can stay
short, such as ``anamnema check --file x.json``, and work as written; an option typed on the
command line always wins.
"""

import argparse
from pathlib import Path

from anamnema.nightly import nightly_config
from anamnema.recall_hook import RecallDeployment, recall_deployment
from anamnema.setup_config import SetupError, StrictModel, load_policy

# Options a typed command takes from the recall deployment when it is not given.
FROM_DEPLOYMENT = (
    "instance",
    "config",
    "archive_config",
    "memory_config",
    "service_config",
    "briefing_root",
    "stack_root",
    "continuity_config",
    "state_dir",
)
# Where a parser lists the options it cannot run without (``needs``).
NEEDS = "installed_needs"


class Installation(StrictModel):
    """The install profile and the recall deployment the installer wrote; None before an install."""

    profile: Path | None = None
    recall_deployment: Path | None = None


def needs(parser: argparse.ArgumentParser, *names: str) -> None:
    """Mark options the command cannot run without, though the installation may supply them."""
    parser.set_defaults(**{NEEDS: (*(parser.get_default(NEEDS) or ()), *names)})


def installation() -> Installation:
    """The installation record in effect.

    Raises:
        SetupError: When it cannot be read or does not validate.
    """
    return load_policy(
        Installation, "installation.json", None, "invalid installation record ({kind})"
    )


def complete(args: argparse.Namespace) -> None:
    """Fill each option the command takes but was not given from the installation.

    Raises:
        SetupError: When an option the command needs is neither given nor installed.
    """
    given = vars(args)
    missing = [name for name in (*FROM_DEPLOYMENT, "deployment", "judge_config") if name in given]
    if any(given[name] is None for name in missing):
        path = given.get("deployment") or installation().recall_deployment
        if path is not None:
            _fill(args, path, recall_deployment(path))
    absent = [name for name in given.get(NEEDS, ()) if getattr(args, name, None) is None]
    if absent:
        flags = ", ".join("--" + name.replace("_", "-") for name in absent)
        raise SetupError(f"{flags} not given and not installed: pass them or run anamnema install")


def _fill(args: argparse.Namespace, path: Path, deployment: RecallDeployment) -> None:
    given = vars(args)
    for name in FROM_DEPLOYMENT:
        if name in given and given[name] is None:
            setattr(args, name, getattr(deployment, name))
    if "deployment" in given and given["deployment"] is None:
        args.deployment = path
    if "judge_config" in given and given["judge_config"] is None and deployment.finish_config:
        briefings = nightly_config(deployment.finish_config).briefings
        args.judge_config = briefings.judge_config if briefings else None
