"""A recalled note brings where its picture is, and a question about pictures finds them.

Ported from KinTools (7b8d1c9, alignment feature 10, 2026-11-28): ``note_pictures.py`` and the
``attach_pictures`` step of ``cli/images.py`` (finding 12 of the 2026-11-04 memory test, and task
#86 of 2026-11-05). A delivered note that has a picture carries the picture's file path in its
line, right after the note's kind, so a line cut to its budget keeps it; the session opens it
when it wants to see it. A question naming one of ``recall_words`` also searches the pictures by
what they show, and the closest ones come with the notes as lines of their own. A failed lookup
leaves the notes as they are: the notes matter more than their pictures.
"""

import logging
import re
from typing import Any, cast

from anamnema.images import ImageRecords
from anamnema.picture_lines import PICTURE

LOGGER = logging.getLogger(__name__)
WORD = re.compile(r"[a-z]+")


def asked_pictures(records: ImageRecords, instance: str, question: str) -> list[dict[str, Any]]:
    """The pictures a question asks about: it names a picture word, and they are at least
    ``recall_floor`` close to it, the best ``recall_limit``."""
    policy = records.policy
    if not set(WORD.findall(question.lower())) & {w.lower() for w in policy.recall_words}:
        return []
    found = records.find(instance, question)
    close = [image for image in found if float(image.get("score", 0)) >= policy.recall_floor]
    return close[: policy.recall_limit]


def attach_pictures(
    found: dict[str, Any], records: ImageRecords, instance: str, question: str, page: int
) -> dict[str, Any]:
    """Each note gets the pictures it is linked to, and page 1 the pictures the question asks
    about as notes of kind ``picture``; a failure says so in ``pictures`` and changes no note."""
    notes = [dict(note) for note in cast(list[dict[str, Any]], found.get("notes") or [])]
    failed: list[str] = []
    # Two separate reads, as KinTools: a failed search by meaning still lets the linked pictures
    # come, and a failed linked lookup still lets the asked ones; neither ever fails the notes,
    # so both catch whatever the store or the encoder raises.
    try:
        linked = records.for_notes(instance, [str(note["id"]) for note in notes])
    except Exception as exc:
        LOGGER.warning("pictures not read: %s", exc)
        linked, failed = {}, [*failed, f"linked: {exc}"]
    try:
        asked = asked_pictures(records, instance, question) if page == 1 else []
    except Exception as exc:
        LOGGER.warning("pictures not searched: %s", exc)
        asked, failed = [], [*failed, f"searched: {exc}"]
    for note in notes:
        pictures = linked.get(str(note["id"]))
        if pictures:
            note["pictures"] = [{**p, "where": records.files.where(p)} for p in pictures]
    for image in asked:
        notes.append(
            {
                "id": image.get("id"),
                "kind": PICTURE,
                "text": str(image.get("description") or ""),
                "pictures": [{"id": image.get("id"), "where": records.files.where(image)}],
                "score": image.get("score"),
            }
        )
    answer = {**found, "notes": notes}
    return {**answer, "pictures": "not read: " + "; ".join(failed)} if failed else answer
