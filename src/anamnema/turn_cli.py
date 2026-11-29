"""``anamnema turn``: what stands behind a turn line.

Ported from the source project (7b8d1c9, alignment feature 14, 2026-11-28): ``cli/turn.py``. The owner's
line at a turn end counts ("3 notes, 1 lesson · 1 left out: faded, never used") and names
nothing. This prints the delivery log's rows of one message: which notes came on which road,
which were left out as faded and which the budget held back, each with its text.
"""

import argparse
from pathlib import Path
from typing import Any, cast

from anamnema.delivery_log import delivery_path
from anamnema.graph_store import GraphStore, MemoryDenied
from anamnema.hook_session import state_path
from anamnema.recall_hook import recall_deployment
from anamnema.setup_config import SetupError
from anamnema.turn_line import FADED, OMITTED, logged

TEXT_CHARACTERS = 160
LESSON_HINT = "a lesson: anamnema lesson --instance {instance} --lesson {id}"


def add_turn_arguments(parser: argparse.ArgumentParser) -> None:
    """``anamnema turn --session ID --deployment RECALL.json [--back N]``."""
    parser.add_argument("--session", required=True)
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--back", type=int, default=0, help="messages before the newest one")


def last_message(rows: list[dict[str, Any]], back: int) -> list[dict[str, Any]]:
    """The rows of the message ``back`` messages before the newest one (0 is the newest). A
    message is a run of rows with one message number; the count starts again at a compaction,
    so the runs are taken from the end of the log, never by number alone."""
    runs: list[list[dict[str, Any]]] = []
    for row in rows:
        if runs and runs[-1][0].get("message") == row.get("message"):
            runs[-1].append(row)
        else:
            runs.append([row])
    if back < 0 or back >= len(runs):
        return []
    return runs[len(runs) - 1 - back]


def _ids(row: dict[str, Any], key: str) -> list[str]:
    value = row.get(key)
    return [str(i) for i in cast(list[object], value)] if isinstance(value, list) else []


def run_turn(args: argparse.Namespace, store: GraphStore) -> dict[str, Any]:
    """The notes behind one message's deliveries, by road, with what was left out and why."""
    deployment = recall_deployment(args.deployment)
    path = state_path(deployment.state_dir, args.session) if deployment.state_dir else None
    if path is None:
        raise SetupError("turn needs the recall deployment's state_dir and a plain session")
    rows = logged(delivery_path(path))
    if not rows:
        raise SetupError(f"session {args.session} has no delivery log")
    chosen = last_message(rows, args.back)
    if not chosen:
        raise SetupError(f"the log holds no message {args.back} back from the newest")
    texts: dict[str, str] = {}
    for row in chosen:
        for note in (*_ids(row, "notes"), *_ids(row, FADED), *_ids(row, OMITTED)):
            if note in texts:
                continue
            try:
                texts[note] = str(store.note(args.instance, note).get("text") or "")
            except MemoryDenied:
                texts[note] = ""

    def shown(notes: list[str]) -> list[dict[str, str]]:
        return [{"id": n, "text": texts.get(n, "")[:TEXT_CHARACTERS]} for n in notes]

    deliveries = [
        {
            "at": str(row.get("at", ""))[:19],
            "road": row.get("channel"),
            **({"briefing": row["briefing"]} if row.get("briefing") else {}),
            "brought": shown(_ids(row, "notes")),
            "lessons": [
                {"id": i, "text": LESSON_HINT.format(instance=args.instance, id=i)}
                for i in _ids(row, "lessons")
            ],
            "left_out_faded": shown(_ids(row, FADED)),
            "held_back_for_budget": shown(_ids(row, OMITTED)),
        }
        for row in chosen
    ]
    return {"session": args.session, "message": chosen[0].get("message"), "deliveries": deliveries}
