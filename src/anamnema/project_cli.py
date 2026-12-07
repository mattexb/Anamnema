"""``anamnema project``: retire a deleted project's decisions, or bring them back.

``--retire NAME --reason R`` says what it would retire and what it keeps because it became
general; ``--apply`` does it. ``--restore NAME --apply`` brings back exactly the notes that
project's retire took. Nothing happens because a folder disappeared: a project's folder may be
on another disk.
"""

from __future__ import annotations

import argparse
from typing import Any

from anamnema.graph_store import GraphStore
from anamnema.note_origin import origin_policy
from anamnema.project_retire import ProjectRetire
from anamnema.setup_config import SetupError


def add_project_arguments(parser: argparse.ArgumentParser) -> None:
    """``anamnema project --retire NAME --reason R [--apply]`` or ``--restore NAME [--apply]``."""
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--retire", help="a deleted project: its decisions are brought no more")
    action.add_argument("--restore", help="bring back the decisions this project's retire took")
    parser.add_argument("--reason", help="with --retire: why the project ended")
    parser.add_argument("--apply", action="store_true", help="do it; without, only say what")


def run_project(args: argparse.Namespace, store: GraphStore) -> dict[str, Any]:
    """Retire or restore one project's decisions for this instance.

    Raises:
        SetupError: When ``--retire`` has no reason.
    """
    retire = ProjectRetire(store, origin_policy().decision_kinds)
    if args.restore:
        restored = retire.restore(args.instance, args.restore) if args.apply else None
        return {"project": args.restore, "restored": restored, "applied": args.apply}
    if not args.reason:
        raise SetupError("project --retire needs --reason")
    plan = retire.plan(args.instance, args.retire)
    retiring = plan["retiring"]
    done = retire.retire(args.instance, args.retire, retiring, args.reason) if args.apply else 0
    return {**plan, "retiring": len(retiring), "retired": done, "applied": args.apply}
