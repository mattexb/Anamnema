"""``anamnema clean``: the cleanup pass over stored notes.

Without ``--apply`` it only plans: how many notes it compares, the pairs it would judge, the model
calls and the reading; nothing is written. ``--apply`` judges the pairs with the store-time merge's
own judge and marks each extracted repeat. ``--undo NOTE --reason`` clears one mark, ``--list``
shows every note marked. A subject is a typed selector (``group:<id>``, ``concept:<name>``,
``note:<id>``) until briefings by subject arrive (feature 12); with none, the topic groups that grew
most since the last pass are taken."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anamnema.briefing_select import BriefSelector, brief_selector
from anamnema.extraction_config import extraction_config
from anamnema.ingest_config import ArchiveSettings
from anamnema.local_model import local_model
from anamnema.merge_judge import MergeJudge
from anamnema.merge_policy import MergePolicy, merge_policy
from anamnema.model_choice import runs_locally
from anamnema.note_clean import Outcome, Plan, grown, plan
from anamnema.note_clean_graph import CleanGraph, CleanPolicy, clean_policy
from anamnema.setup_config import SetupConfig

SHOWN_CHARACTERS = 160


def add_clean_arguments(parser: argparse.ArgumentParser) -> None:
    """``anamnema clean [--subject SEL ...] [--apply | --undo NOTE --reason R | --list]``."""
    parser.add_argument(
        "--subject", action="append", default=[], help="group:<id>, concept:<name> or note:<id>"
    )
    parser.add_argument("--apply", action="store_true", help="judge the pairs and mark repeats")
    parser.add_argument("--undo", help="clear the repeat mark on this note")
    parser.add_argument("--reason", help="why a mark is undone (--undo)")
    parser.add_argument("--list", action="store_true", help="every note marked as a repeat")
    parser.add_argument("--clean-config", type=Path)
    parser.add_argument("--merge-config", type=Path)
    parser.add_argument("--merge-model-file", type=Path)
    parser.add_argument("--extraction-config", type=Path)


def _shown(planned: Plan, characters_per_token: float) -> dict[str, Any]:
    return {
        "notes_compared": planned.notes,
        "pairs_to_judge": len(planned.pairs),
        "pairs_already_judged": planned.already_judged,
        "model_calls": planned.calls,
        "reading_tokens": round(planned.characters / characters_per_token),
    }


def _rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "note": r["id"],
            "repeats": r["of"],
            "verdict": r["verdict"],
            "score": r["score"],
            "text": r["text"][:SHOWN_CHARACTERS],
        }
        for r in rows
    ]


@dataclass(frozen=True)
class CleanServices:
    """What a cleanup pass judges with: the store-time merge's judge and policy, and the pass's
    own policy."""

    judge: MergeJudge
    merge: MergePolicy
    policy: CleanPolicy


def clean_services(
    args: argparse.Namespace, setup: SetupConfig, archive: ArchiveSettings
) -> CleanServices | None:
    """The merge judge the arguments select, or None when the merge runs on the installed local
    model and no model file was given."""
    model = getattr(args, "merge_model_file", None)
    if model is None and runs_locally("merge"):
        return None
    merge = merge_policy(getattr(args, "merge_config", None))
    config = extraction_config(getattr(args, "extraction_config", None))
    judge = MergeJudge(local_model(setup, archive, config, model, "merge"), merge)
    return CleanServices(judge, merge, clean_policy(getattr(args, "clean_config", None)))


def applied(answer: dict[str, Any], outcome: Outcome) -> dict[str, Any]:
    """A pass's answer once it judged and marked."""
    return {
        **answer,
        "applied": True,
        "judged": outcome.judged,
        "merged": _rows(outcome.merged),
        "flagged_for_a_check": _rows(outcome.flagged),
        "kept_apart": outcome.different,
        "changed": outcome.changed,
        "deferred": outcome.deferred,
        "line": (
            f"{len(outcome.merged)} marked as repeats, {outcome.different} kept apart, "
            f"{outcome.changed} a newer state, {len(outcome.flagged)} flagged for a check "
            "(handwritten, or the same words judged not a repeat), "
            f"{outcome.deferred} not judged."
        ),
    }


def record(
    graph: CleanGraph, picked: list[str], counts: tuple[int, dict[str, int]], outcome: Outcome
) -> None:
    """Keep the pass's record: what it judged and marked, and the topic sizes it started from."""
    notes, sizes = counts
    graph.record_pass(
        {
            "subjects": picked,
            "notes": notes,
            "judged": outcome.judged,
            "merged": [row["id"] for row in outcome.merged],
            "flagged": [row["id"] for row in outcome.flagged],
            "changed": outcome.changed,
            "different": outcome.different,
            "deferred": outcome.deferred,
        },
        sizes,
    )


def planned_pass(
    graph: CleanGraph,
    subjects: list[str],
    characters_per_token: float,
    policy: CleanPolicy | None = None,
    merge: MergePolicy | None = None,
) -> tuple[dict[str, Any], Plan, dict[str, int]]:
    """The pass a cleanup would make, changing nothing: its answer, its plan and the topic sizes
    it was taken from. With no subject, the topic groups that grew most since the last pass."""
    policy, merge = policy or clean_policy(), merge or merge_policy()
    sizes = graph.topic_sizes()
    selectors: tuple[BriefSelector, ...] = tuple(brief_selector(s) for s in subjects)
    if not selectors:
        groups = grown(sizes, graph.last_sizes(), policy.top_subjects)
        selectors = tuple(BriefSelector(kind="group", value=group) for group in groups)
    picked = [selector.key for selector in selectors]
    notes = graph.subject_notes(selectors, policy.max_notes) if selectors else []
    planned = plan(notes, graph, merge, policy)
    answer: dict[str, Any] = {
        "subjects": picked,
        **_shown(planned, characters_per_token),
        "applied": False,
        "line": (
            f"{len(planned.pairs)} pairs to judge among {planned.notes} notes, "
            f"{planned.calls} model calls, about "
            f"{round(planned.characters / characters_per_token)} tokens to read. "
            "Nothing was changed: run again with --apply to judge and mark."
        ),
    }
    return answer, planned, sizes
