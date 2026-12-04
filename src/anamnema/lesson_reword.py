"""A lesson changed by hand, as a new version with the old one in its history.

Routes reworded, a wrong lesson retired, a conflict settled (KinTools 0.14.0, task #197).

A route condition too narrow for the action it names keeps a fitting lesson away: in the
KinTools replay of 2026-11-28 a condition naming only "the full gate" kept the lint-first lesson
from every scoped gate run, and no command could reword it. The reword goes through the same
revision- and evidence-guarded judgement write as a model judgement: every route still cites the
lesson's own episode notes, each note's current source token is checked again, and the passage
embedding is computed from the new text.
"""

import json
from dataclasses import dataclass
from typing import Any

from anamnema.lesson_graph import LessonGraph
from anamnema.lesson_models import (
    RETIRED,
    REVIEWED,
    LessonDocument,
    LessonEpisode,
    LessonJudgement,
    LessonRoute,
    LessonWrite,
)
from anamnema.search_services import CPUEncoder
from anamnema.setup_config import SetupError

HAND = "hand-reworded"


def reword_routes(
    graph: LessonGraph,
    encoder: CPUEncoder,
    instance: str,
    identity: str,
    routes: tuple[LessonRoute, ...],
    reason: str,
) -> dict[str, Any]:
    """Replace one owned current lesson's routes and return its new version.

    Args:
        graph: The lesson graph.
        encoder: The passage encoder the lesson's embedding is computed with.
        instance: The assistant owning the lesson.
        identity: The lesson id.
        routes: The new routes; each cites notes among the lesson's episodes.
        reason: Why the routes change, kept as the write's model identity.

    Returns:
        ``lesson``, ``version`` and ``routes`` (how many).

    Raises:
        SetupError: No routes, or no reason.
    """
    if not routes or not reason.strip():
        raise SetupError("a reword needs at least one route and a reason")
    version = _by_hand(graph, encoder, instance, identity, reason, Change(routes=routes))
    return {"lesson": identity, "version": version, "routes": len(routes)}


def retire_lesson(
    graph: LessonGraph, encoder: CPUEncoder, instance: str, identity: str, reason: str
) -> dict[str, Any]:
    """Retire a lesson that is wrong now: never delivered again, its notes and history kept.

    A lesson whose rule the owner later changed, or that was a one-time task already done, is
    wrong, not outdated, and a wrong lesson misleads action (Matteo, 2026-12-04; KinTools
    0.14.0, task #197).

    Raises:
        SetupError: No reason.
    """
    if not reason.strip():
        raise SetupError("retiring a lesson needs a reason: what made it wrong")
    version = _by_hand(graph, encoder, instance, identity, reason, Change(status=RETIRED))
    return {"lesson": identity, "version": version, "status": RETIRED}


def settle_lesson(
    graph: LessonGraph,
    encoder: CPUEncoder,
    instance: str,
    identity: str,
    reason: str,
    statement: str | None = None,
) -> dict[str, Any]:
    """Settle a lesson's conflict by hand: reviewed again, the conflict cleared, maybe reworded.

    Raises:
        SetupError: No reason.
    """
    if not reason.strip():
        raise SetupError("settling a lesson needs a reason: the owner's words that settle it")
    change = Change(status=REVIEWED, conflict="", statement=(statement or "").strip() or None)
    version = _by_hand(graph, encoder, instance, identity, reason, change)
    return {"lesson": identity, "version": version, "status": REVIEWED}


@dataclass(frozen=True)
class Change:
    """What a hand write changes on a lesson; ``None`` keeps the current value."""

    routes: tuple[LessonRoute, ...] | None = None
    status: str | None = None
    conflict: str | None = None
    statement: str | None = None


def _by_hand(
    graph: LessonGraph,
    encoder: CPUEncoder,
    instance: str,
    identity: str,
    reason: str,
    change: Change,
) -> int:
    """Write one owned current lesson again with ``change``; its new version.

    The write goes through the same revision- and evidence-guarded judgement write as a model
    judgement, so the previous version is kept in the lesson's history. A retired lesson is
    never written again.
    """
    current = graph.get(instance, identity)
    if current["status"] == RETIRED:
        raise SetupError(f"lesson {identity} is retired")
    # Stored episodes also hold the evidence token the write records; the document takes the rest.
    episodes = tuple(
        LessonEpisode.model_validate_json(
            json.dumps({k: v for k, v in item.items() if k != "content_token"})
        )
        for item in current["episodes"]
    )
    notes = graph.sources(instance, tuple(episode.note for episode in episodes))
    routes = change.routes or tuple(
        LessonRoute.model_validate_json(json.dumps(r)) for r in current["routes"]
    )
    statement = change.statement or current["statement"]
    text = " ".join(
        [
            statement,
            current["mechanism"],
            *(f"{route.condition} {route.correction}" for route in routes),
        ]
    )
    model = f"{HAND}: {reason.strip()}"
    document = LessonDocument(
        id=identity,
        statement=statement,
        mechanism=current["mechanism"],
        routes=routes,
        severity=current["severity"],
        status=change.status or current["status"],
        conflict=current["conflict"] if change.conflict is None else change.conflict,
        concepts=tuple(current.get("concepts") or ()),
        model=model,
        embedding=encoder.encode([text], passage=True)[0],
        episodes=episodes,
    )
    judgement = LessonJudgement(
        lessons=(LessonWrite(lesson=document, revision=current["revision"]),),
        source_tokens={note["note"]: note["token"] for note in notes},
        model=model,
    )
    return graph.write_judgement(instance, judgement)[0]
