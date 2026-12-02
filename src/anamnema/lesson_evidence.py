"""Source event equivalence and lesson votes, with source and judged bases kept distinct."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from anamnema.setup_config import SetupError


@dataclass(frozen=True)
class Episode:
    """One note's lesson evidence, immutable source references and judged equivalence label."""

    note: str
    lesson: str
    evidence: str
    event: str
    records: tuple[str, ...] = ()
    event_reason: str = ""


@dataclass(frozen=True)
class EventClass:
    """One event with auditable source-backed or model-judged equivalence."""

    lesson: str
    notes: tuple[str, ...]
    evidence: tuple[str, ...]
    records: tuple[str, ...]
    basis: Literal["source", "judged"]
    reasons: tuple[str, ...]


def event_classes(episodes: list[Episode], lesson: str) -> list[EventClass]:
    """Shared records merge first; a same-label join across sources remains explicitly judged."""
    mine = [episode for episode in episodes if episode.lesson == lesson]
    joins = _Joins(len(mine))
    for index, episode in enumerate(mine):
        for other in range(index + 1, len(mine)):
            if set(episode.records) & set(mine[other].records):
                joins.join(index, other, False)
    for index, episode in enumerate(mine):
        for other in range(index + 1, len(mine)):
            if episode.event == mine[other].event and joins.root(index) != joins.root(other):
                joins.join(index, other, True)
    groups: dict[int, list[Episode]] = {}
    for index, episode in enumerate(mine):
        groups.setdefault(joins.root(index), []).append(episode)
    result = [
        _event_class(lesson, members, head in joins.judged) for head, members in groups.items()
    ]
    return sorted(result, key=lambda event: event.notes)


class _Joins:
    """Episodes joined into events, each event marked when any join in it was a judgement."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.judged: set[int] = set()

    def root(self, index: int) -> int:
        while self.parent[index] != index:
            self.parent[index] = self.parent[self.parent[index]]
            index = self.parent[index]
        return index

    def join(self, a: int, b: int, by_judge: bool) -> None:
        first, second = self.root(a), self.root(b)
        if first != second:
            self.parent[second] = first
            if by_judge or second in self.judged:
                self.judged.add(first)


def _event_class(lesson: str, members: list[Episode], judged: bool) -> EventClass:
    """One event from the episodes joined into it; only a judged one carries its reasons."""
    reasons = {episode.event_reason for episode in members if episode.event_reason}
    return EventClass(
        lesson,
        tuple(sorted({episode.note for episode in members})),
        tuple(sorted({episode.evidence for episode in members})),
        tuple(sorted({record for episode in members for record in episode.records})),
        "judged" if judged else "source",
        tuple(sorted(reasons)) if judged else (),
    )


def event_count(episodes: list[Episode], lesson: str, kinds: tuple[str, ...]) -> dict[str, int]:
    """Count each class once, using the configured strongest-first evidence categories."""
    classes = event_classes(episodes, lesson)
    count = {"events": len(classes), "judged": sum(event.basis == "judged" for event in classes)}
    count.update(dict.fromkeys(kinds, 0))
    for event in classes:
        kind = next((kind for kind in kinds if kind in event.evidence), event.evidence[0])
        count[kind] = count.get(kind, 0) + 1
    return count


def vote(lesson: dict[str, Any], unbacked_prefix: str) -> dict[str, Any]:
    """Source-backed counterexamples remove their event from support; delivery is no vote."""
    if not unbacked_prefix:
        raise SetupError("lesson vote requires the configured unbacked-record prefix")
    key = str(lesson["id"])
    support = [
        Episode(
            str(item["note"]),
            key,
            str(item["evidence"]),
            str(item["event"]),
            tuple(item.get("records") or ()),
        )
        for item in lesson["episodes"]
        if not item.get("held_back")
    ]
    against = [
        Episode(
            str(item["note"]),
            key,
            "against",
            "against:" + str(item["note"]),
            tuple(item.get("records") or ()),
        )
        for item in lesson.get("against", [])
        if not item.get("held_back")
    ]
    counter = [event for event in event_classes(against, key) if _backed(event, unbacked_prefix)]
    taken = {record for event in counter for record in event.records}
    events = [event for event in event_classes(support, key) if _backed(event, unbacked_prefix)]
    standing = [event for event in events if not taken & set(event.records)]
    return {
        "support": len(standing),
        "against": len(counter),
        "stopped": len(counter) > len(standing),
    }


def _backed(event: EventClass, unbacked_prefix: str) -> bool:
    return any(not record.startswith(unbacked_prefix) for record in event.records)
