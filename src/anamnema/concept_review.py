"""The turn-end review of the memory's unconfirmed concepts, which cannot be skipped.

Ported from the source project (0.8.4, alignment feature 4, 2026-11-28): ``hooks.py`` ``_concept_review``,
``_owed_review`` and ``concept_shape``. At a review stop, when a proposal fired since the last
review, a page lists every unconfirmed proposal, the fired ones first with the action that fired
them, at most ``concept_review_limit``. The fired ones shown are owed a decision: until each is
confirmed, fixed, merged or dropped, the turn is held again, at every turn end, even one already
held open (the source project 0.8.4: the old page was skipped by answering only part of it). A decision is
read from the store: the proposal is gone, confirmed, or no longer has the shape it was shown in.
The proposals that never fired are listed for reading only, since nothing can confirm them yet.
"""

import json
from pathlib import Path
from typing import Any

from anamnema.concept_cli import REVIEW_USAGE

SHAPE_FIELDS = ("definition", "aliases", "write_suffixes", "operators", "fires_on", "not_on")


def concept_shape(concept: dict[str, Any]) -> str:
    """What a fix can change on a proposal, as one comparable string."""
    return json.dumps({key: concept.get(key) for key in SHAPE_FIELDS}, sort_keys=True, default=str)


def still_owed(owed: dict[str, str], unconfirmed: list[dict[str, Any]]) -> dict[str, str]:
    """The owed proposals with no decision yet: still unconfirmed and in the shape shown."""
    current = {str(c["name"]): c for c in unconfirmed}
    return {
        name: shape
        for name, shape in owed.items()
        if name in current and concept_shape(current[name]) == shape
    }


def owed_line(owed: dict[str, str], page: Path) -> str | None:
    """The pointer that holds the turn while a fired proposal of the review has no decision."""
    if not owed:
        return None
    return (
        f"Memory: {len(owed)} fired concept(s) of the review still have no decision "
        f"({', '.join(sorted(owed))}); confirm, fix, merge or drop each before the turn ends: "
        f"{page}"
    )


def review_page(
    fired: tuple[str, ...], unconfirmed: list[dict[str, Any]], limit: int, page: Path
) -> tuple[str | None, dict[str, str]]:
    """The review of every unconfirmed proposal when one fired since the last review: the
    pointer line, and the fired ones shown, now owed a decision."""
    if not fired:
        return None, {}
    hit = [c for c in unconfirmed if c["name"] in fired]
    rest = [c for c in unconfirmed if c["name"] not in fired]
    shown = (hit + rest)[:limit]
    if not shown:
        return None, {}
    owed = {str(c["name"]): concept_shape(c) for c in shown if c in hit}
    lines = [
        "# Review the memory's unconfirmed activity concepts",
        "",
        "One command per decision. confirm only a concept that fired on a live action below "
        "and recognised it rightly; a concept that did not fire can be fixed, merged or "
        "dropped from its lessons, not confirmed.",
        "",
        REVIEW_USAGE,
        "",
    ]
    for concept in shown:
        mark = "FIRED" if concept in hit else "not fired yet"
        lines += [
            f"## {concept['name']} ({mark})",
            f"- definition: {concept.get('definition')}",
            f"- aliases: {concept.get('aliases') or []}; "
            f"files: {concept.get('write_suffixes') or []}; "
            f"operators: {concept.get('operators') or []}",
            f"- fired on: {concept.get('fired_action') or 'nothing yet'}",
            f"- its lessons: anamnema concept --instance <you> --show {concept['name']}",
            "",
        ]
    if len(unconfirmed) > len(shown):
        lines.append(f"{len(unconfirmed) - len(shown)} more wait for the next review.")
    page.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    page.write_text("\n".join(lines) + "\n", encoding="utf-8")
    line = (
        f"Memory: {len(hit)} unconfirmed activity concept(s) fired; review {len(shown)} of "
        f"{len(unconfirmed)} now: {page}"
    )
    return line, owed
