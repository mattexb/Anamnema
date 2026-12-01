"""One record per search, for measuring the reranker's cut on real use: a debug switch.

Ported from the source project 0.9.4 (``search_log.py``, a task). The reranker's cut is judged after
weeks of real searches, as broad-then-narrow pairs; without a record nothing of a search is
kept but its time. With ``record_searches`` on, each search appends one line to the local day's
file in ``searches``: the question (clipped), the candidates with their similarity, the first
page before the reranker, its order with each score, where the cut fell, and what was
delivered. Ids and numbers only besides the question; a note's text is read from the store.

Off by default: a record holds the owner's own questions, so an install writes none until its
owner turns the switch on (the owner's rule, 2026-12-01: a debug switch, true or false, the same
in the source project and here). The file is private (0600), as the memory log. Writing never fails a
search: a folder that cannot be written is logged and the search goes on.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

LOG = logging.getLogger(__name__)
PRIVATE_FILE = 0o600
PRIVATE_FOLDER = 0o700


@dataclass
class SearchTrace:
    """What a search saw on its way, gathered while it runs.

    ``candidates`` are ``[id, similarity]`` pairs, ``first_page`` the page's ids before the
    reranker, and ``reranked`` the scored notes as ``[id, score]`` in the reranker's order.
    """

    instance: str
    question: str
    min_similarity: float
    candidates: list[list[Any]]
    first_page: list[str] = field(default_factory=list[str])
    reranked: list[list[Any]] = field(default_factory=list[list[Any]])


def search_record(
    trace: SearchTrace, question_characters: int, result: dict[str, Any]
) -> dict[str, Any]:
    """The line one search leaves: what came in, what the reranker did, what went out.

    Args:
        trace: What the search gathered on its way.
        question_characters: How much of the question the record keeps.
        result: The page the search answered with.

    Returns:
        The record, ready to be written as one JSON line.
    """
    rerank = dict(result["rerank"])
    if rerank.get("status") == "reranked":
        rerank["order"] = trace.reranked
    return {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "instance": trace.instance,
        "question": trace.question[:question_characters],
        "question_characters": len(trace.question),
        "min_similarity": trace.min_similarity,
        "page": result["page"],
        "candidates": trace.candidates,
        "above_floor": result["above_floor"],
        "first_page": trace.first_page,
        "rerank": rerank,
        "delivered": [str(header["id"]) for header in result["notes"]],
    }


def write_search(folder: Path, record: dict[str, Any]) -> None:
    """Append the record to the local day's file; a write that fails is logged, never raised.

    Args:
        folder: The folder holding one file per local day.
        record: The record to append.
    """
    day = datetime.now().astimezone().date().isoformat()
    try:
        folder.mkdir(parents=True, exist_ok=True, mode=PRIVATE_FOLDER)
        descriptor = os.open(
            folder / f"{day}.jsonl", os.O_WRONLY | os.O_APPEND | os.O_CREAT, PRIVATE_FILE
        )
        with os.fdopen(descriptor, "a", encoding="utf-8") as out:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as exc:
        LOG.warning("search record not written folder=%s reason=%s", folder, exc)
