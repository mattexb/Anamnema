"""The subject of a session: a subject in words as selectors, the guard against asking what a held
briefing already tells, and the log of what was asked.

Ported from the source project (7b8d1c9, alignment feature 12, 2026-11-28): ``subjects.py`` with its
coverage guard. Code turns
the subject into selectors: the notes close in meaning, plus the topic groups and concepts that
hold several of them, never a facet group (an exact name such as a project holds hundreds of
notes on every subject); a subject with no notes gets "nothing stored yet" and no build.

The coverage guard: a request whose close notes a ready held briefing already accounted for
(cited, or read and judged off its subject, with at least one cited) builds nothing and points to
that briefing; ``--refocus`` builds anyway. A request whose notes a held briefing keeps on a page
not delivered yet is pointed at that page. Each request is logged with the message it came at.
"""

from dataclasses import dataclass
from typing import Any

from anamnema.briefing_select import BriefSelector, brief_selector
from anamnema.graph_search import GraphSearch
from anamnema.graph_store import GraphStore
from anamnema.subject_log import SubjectPolicy


@dataclass(frozen=True)
class Resolved:
    """A subject's selectors, the notes found close in meaning, and the holders chosen."""

    selectors: list[BriefSelector]
    notes: list[str]
    holders: list[dict[str, Any]]


def holders(
    store: GraphStore, instance: str, notes: list[str], policy: SubjectPolicy
) -> list[dict[str, Any]]:
    """The topic groups and concepts holding at least ``min_hits`` of these notes and at most
    ``max_holder_notes`` notes in all, most hits first; facet groups are never offered. A concept
    holds a note through a lesson the note is an episode of (Anamnema links concepts to lessons).
    """
    s = store.settings
    rows = store.read(
        f"MATCH (n:{s.note_label} {{instance:$instance}})-[r:IN_GROUP]->"
        f"(g:{s.group_label} {{instance:$instance, kind:'topic'}}) "
        "WHERE n.note_id IN $notes AND coalesce(r.fit, '') <> 'incorrect' "
        "WITH g, count(DISTINCT n) AS hits WHERE hits >= $min_hits "
        f"MATCH (m:{s.note_label})-[:IN_GROUP]->(g) "
        "WITH g, hits, count(DISTINCT m) AS size WHERE size <= $max_size "
        "RETURN 'group:' + g.id AS selector, hits, size UNION "
        f"MATCH (n:{s.note_label} {{instance:$instance}})-[:EPISODE_OF]->"
        f"(:{s.lesson_label} {{instance:$instance}})-[:APPLIES_WHEN]->"
        f"(c:{s.concept_label} {{instance:$instance}}) "
        "WHERE n.note_id IN $notes "
        "AND coalesce(c.status, '') IN ['', 'confirmed', 'unconfirmed'] "
        "WITH c, count(DISTINCT n) AS hits WHERE hits >= $min_hits "
        f"MATCH (m:{s.note_label})-[:EPISODE_OF]->(:{s.lesson_label})-[:APPLIES_WHEN]->(c) "
        "WITH c, hits, count(DISTINCT m) AS size WHERE size <= $max_size "
        "RETURN 'concept:' + c.name AS selector, hits, size",
        instance=instance,
        notes=notes,
        min_hits=policy.min_hits,
        max_size=policy.max_holder_notes,
    )
    found = [
        {"selector": str(r["selector"]), "hits": int(r["hits"]), "size": int(r["size"])}
        for r in rows
    ]
    return sorted(found, key=lambda r: (-r["hits"], r["size"], r["selector"]))


def resolve(
    store: GraphStore, vector: tuple[float, ...], instance: str, policy: SubjectPolicy
) -> Resolved:
    """The selectors for a subject's vector: its holders, then every close note."""
    count = min(policy.candidates, store.settings.max_items)
    scored = GraphSearch(store).meaning(instance, vector, count)
    notes = [i for i, score in scored if score >= policy.min_similarity][: policy.max_notes]
    if not notes:
        return Resolved([], [], [])
    held = holders(store, instance, notes, policy)
    selectors = [brief_selector(h["selector"]) for h in held]
    selectors += [BriefSelector(kind="note", value=note) for note in notes]
    return Resolved(selectors, notes, held)
