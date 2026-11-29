"""``anamnema concept``: the review of the memory's proposed activity concepts.

Ported from the source project (7b8d1c9 and 0.8.4, alignment feature 4, 2026-11-28): ``cli/parser.py``
``_add_concept_command`` and ``cli/lessons.py`` ``run_concept``. One decision per call: confirm a
proposal that fired and recognised its action rightly, fix its definition or recognition, merge
it into another concept, or drop it. ``--status`` counts the decisions: many
merges and drops mean the memory makes bad concepts.
"""

import argparse
import json
from collections import Counter
from typing import Any

from anamnema.concept_store import ConceptStore
from anamnema.concepts import load_vocabulary
from anamnema.graph_store import GraphStore
from anamnema.setup_config import SetupError

REVIEW_USAGE = (
    'anamnema concept --instance <you> --confirm <id> --reason "..." | --fix <id> '
    "[--definition ...] [--aliases ...] [--alias=--x] [--operators ...] [--write-suffixes ...] "
    '--reason "..." | --merge <id> --into <concept> --reason "..." | --drop <id> --reason "..."'
)


def add_concept_arguments(parser: argparse.ArgumentParser) -> None:
    """One decision per call, as the source project' ``concept`` command."""
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--status", action="store_true", help="every proposal and its log")
    action.add_argument("--show", metavar="ID", help="one proposal with its lessons")
    action.add_argument("--confirm", metavar="ID", help="it fired and recognised its action")
    action.add_argument("--fix", metavar="ID", help="correct its definition or recognition")
    action.add_argument("--merge", metavar="ID", help="move its lessons to --into")
    action.add_argument("--drop", metavar="ID", help="remove it from its lessons")
    parser.add_argument("--into", help="with --merge: the concept it joins")
    parser.add_argument("--reason", help="why: what the action or the lessons show")
    parser.add_argument("--definition", help="with --fix: the corrected definition")
    for flag, what in (
        ("--aliases", "the corrected aliases"),
        ("--write-suffixes", "the file types"),
        ("--operators", "the shell operators"),
    ):
        parser.add_argument(flag, nargs="*", help=f"with --fix: {what}")
    # One alias per flag, so one starting with a dash fits: --alias=--re-add (the source project 0.8.4).
    parser.add_argument(
        "--alias", action="append", help="with --fix: one more alias; --alias=--x for a dash"
    )


def run_concept(args: argparse.Namespace, graph: GraphStore) -> dict[str, Any]:
    """One review decision on a proposal, one proposal with its lessons, or the health signal."""
    concepts = ConceptStore(graph)
    instance = str(args.instance)
    if args.status:
        rows = concepts.reviews(instance)
        decisions = Counter(json.loads(log)["decision"] for row in rows for log in row["reviews"])
        return {
            "concepts": dict(Counter(str(row["status"]) for row in rows)),
            "reviews": dict(decisions),
            "fired": sum(int(row["fired"]) for row in rows),
            "list": [
                {"name": row["name"], "status": row["status"], "fired": row["fired"]}
                for row in rows
            ],
        }
    if args.show:
        found = [c for c in concepts.proposed(instance) if c["name"] == args.show]
        if not found:
            raise SetupError(f"no proposed concept {args.show}")
        return {
            **found[0],
            "lessons": concepts.lessons(instance, args.show),
            "notes": concepts.notes(instance, args.show),
        }
    if not args.reason:
        raise SetupError("a review decision needs --reason: what it was judged on")
    name = str(args.confirm or args.fix or args.merge or args.drop)
    decision = next(d for d in ("confirm", "fix", "merge", "drop") if getattr(args, d) == name)
    changes: dict[str, Any] = {}
    if decision == "fix":
        changes = _fix(args)
    if decision == "merge":
        if not args.into:
            raise SetupError("--merge needs --into: the concept it joins")
        changes = {"into": args.into}
    known = set(load_vocabulary().concepts) | {str(c["name"]) for c in concepts.proposed(instance)}
    return concepts.review(instance, name, decision, changes, args.reason, known)


def _fix(args: argparse.Namespace) -> dict[str, Any]:
    """The corrected fields a --fix names; at least one."""
    aliases = (
        None
        if args.aliases is None and args.alias is None
        else [str(a).lower() for a in (*(args.aliases or ()), *(args.alias or ()))]
    )
    fields = {
        "definition": args.definition,
        "aliases": aliases,
        "write_suffixes": args.write_suffixes,
        "operators": args.operators,
    }
    changes = {key: value for key, value in fields.items() if value is not None}
    if not changes:
        raise SetupError("--fix needs at least one corrected field")
    return changes
