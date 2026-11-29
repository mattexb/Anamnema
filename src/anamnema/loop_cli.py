"""``anamnema loop-check``: the loop check of one window or one day (``loop_check``).

Ported from the source project (7b8d1c9, alignment feature 14, 2026-11-28): the ``loop-check`` command
and the detached start at a compaction (``cli/hook_events.py``). ``--session`` with
``--transcript`` checks the window that ends now; ``--day`` a whole local day over every session.
"""

import argparse
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from anamnema.graph_store import GraphStore
from anamnema.loop_check import LoopGraph, day_span, record, window_span, write
from anamnema.recall_hook import recall_deployment
from anamnema.setup_config import SetupError


def add_loop_arguments(parser: argparse.ArgumentParser) -> None:
    """``anamnema loop-check --deployment RECALL.json --reports DIR (--day D | --session S
    --transcript T)``."""
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--reports", type=Path, required=True, help="where the records go")
    parser.add_argument("--day", help="a local day, YYYY-MM-DD, over every session")
    parser.add_argument("--session", help="the session whose window ends now")
    parser.add_argument("--transcript", type=Path, help="the session's transcript")


def run_loop_check(args: argparse.Namespace, store: GraphStore) -> dict[str, Any]:
    """One window's or one day's record, written to ``--reports``."""
    deployment = recall_deployment(args.deployment)
    if deployment.instance != args.instance or deployment.state_dir is None:
        raise SetupError("loop-check needs the instance's recall deployment with its state_dir")
    if args.day:
        zone = datetime.now().astimezone().tzinfo or UTC
        span = day_span(date.fromisoformat(args.day), zone)
    elif args.session and args.transcript:
        span = window_span(args.transcript, args.session, datetime.now(UTC))
    else:
        raise SetupError("loop-check needs --day, or --session with --transcript")
    result = record(LoopGraph(store, args.instance), deployment.state_dir, span)
    result["written_to"] = str(write(args.reports, result))
    return result
