"""``anamnema fit`` and ``anamnema rating``: one link of a note judged, and a note's rating shown.

A note can be wrong for one subject and right for another. Source truth is judged once for the whole
note (``check``); fit is judged per subject link and only when the link itself is incorrect: the
note does not belong to that subject at all. The note is never changed, its other links are
untouched, the verdict's check id, reason, author and time are kept on the link with the previous
verdict, and ``--restore`` reverses it. An incorrect link no longer brings the note into that
subject's search, briefing or cleanup pass.

A verdict judges a note's ``group:<id>`` link to a topic group or its ``concept:<name>`` link to
an activity (the note-to-concept linker's). An incorrect concept link stays through a new
linking judgement, so the verdict survives.
"""

import argparse
from datetime import UTC, datetime
from typing import Any

from neo4j import ManagedTransaction

from anamnema.graph_store import GraphStore, query
from anamnema.memory_rating import effective_trust, priority, rating_of
from anamnema.setup_config import SetupError

INCORRECT, RESTORED = "incorrect", "restored"


def add_fit_arguments(parser: argparse.ArgumentParser) -> None:
    """``anamnema fit --note ID --subject group:<id> --reason R --check-id C [--restore]``."""
    parser.add_argument("--note", required=True)
    parser.add_argument(
        "--subject", required=True, help="the link: group:<topic group id> or concept:<name>"
    )
    parser.add_argument("--reason", required=True, help="why the note does not belong there")
    parser.add_argument("--check-id", required=True, help="unique id of this verdict")
    parser.add_argument("--by", help="who judged (default: the instance)")
    parser.add_argument("--restore", action="store_true", help="undo an incorrect-link verdict")


def run_fit(args: argparse.Namespace, store: GraphStore) -> dict[str, Any]:
    """Mark one link of a note incorrect, or restore it; the note itself is not changed."""
    if not args.reason.strip() or not args.check_id.strip():
        raise SetupError("a fit verdict needs a reason and a check id")
    kind, _, name = str(args.subject).partition(":")
    if kind not in ("group", "concept") or not name:
        raise SetupError("a fit verdict judges a group:<id> or a concept:<name> link")
    fit = {
        "fit": RESTORED if args.restore else INCORRECT,
        "check": args.check_id.strip(),
        "reason": args.reason.strip(),
        "by": args.by or args.instance,
    }
    s = store.settings

    # A topic group by its id; a concept by its name, linked to the note by the linker.
    target = (
        f"-[r:IN_GROUP]->(g:{s.group_label} {{id:$group, instance:$instance}}) "
        if kind == "group"
        else f"-[r:APPLIES_WHEN]->(g:{s.concept_label} {{name:$group, instance:$instance}}) "
    )

    def work(tx: ManagedTransaction) -> list[dict[str, Any]]:
        return query(
            tx,
            f"MATCH (n:{s.note_label} {{note_id:$note, instance:$instance}}){target}"
            # The same verdict sent again, by its check id, changes nothing.
            "WITH r, (r.fit_check = $fit.check AND r.fit = $fit.fit) AS kept "
            "FOREACH (_ IN CASE WHEN kept THEN [] ELSE [1] END | "
            "SET r.fit_history = coalesce(r.fit_history, []) + "
            "CASE WHEN r.fit IS NULL THEN [] ELSE [r.fit + ' ' + coalesce(r.fit_check, '')] END, "
            "r.fit = $fit.fit, r.fit_check = $fit.check, r.fit_reason = $fit.reason, "
            "r.fit_by = $fit.by, r.fit_at = datetime()) "
            "RETURN count(r) AS judged, sum(CASE WHEN kept THEN 1 ELSE 0 END) AS repeated",
            note=args.note,
            instance=args.instance,
            group=name,
            fit=fit,
        )

    rows = store.write(work)
    if not rows or not rows[0]["judged"]:
        raise SetupError(f"note {args.note} has no link to {args.subject}")
    judged = {"judged": int(rows[0]["judged"]), "repeated": int(rows[0]["repeated"])}
    return {"note": args.note, "subject": args.subject, **fit, **judged}


def add_rating_arguments(parser: argparse.ArgumentParser) -> None:
    """``anamnema rating --note ID [--history]``."""
    parser.add_argument("--note", required=True)
    parser.add_argument(
        "--history", action="store_true", help="rated for a question about the past (no freshness)"
    )


def run_rating(args: argparse.Namespace, store: GraphStore) -> dict[str, Any]:
    """A note's text, its trust, usefulness and priority, for a question about now or the past."""
    note = store.note(args.instance, args.note)
    rating = rating_of(note)
    settings = store.settings.rating
    total = rating.positive + rating.negative
    trust = rating.positive / total if total else 0.0
    usefulness = (1 + rating.useful) / (2 + rating.useful + rating.not_useful)
    effective = effective_trust(rating, settings)
    return {
        "note": args.note,
        "text": note["text"],
        "status": rating.status,
        "trust": round(trust, 3),
        "effective_trust": round(effective, 3),
        "above_floor": effective >= settings.floor,
        "wrong_open": rating.wrong_open,
        "usefulness": round(usefulness, 3),
        "use_judged": int(note.get("use_judged") or 0),
        "priority": priority(rating, datetime.now(UTC), not args.history, settings),
        "about_now": not args.history,
    }
