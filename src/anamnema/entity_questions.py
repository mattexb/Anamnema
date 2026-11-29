"""What the entity linker left open, and the decisions that close it.

Ported from the source project (7b8d1c9, alignment feature 6, 2026-11-28): ``graph_entity_links.py``
``entity_questions``, ``settle_ambiguity`` and ``refuse_link``, and the refusal messages of
``cli/entities.py``. A name the linker could not settle ("Camden" is Andie or Saro) was stored
on the note and never read back; now it is listed, and answered by one decision that links the
note to the entity meant, by hand, so every relink keeps it. A link that is wrong is refused on
the note: it goes, settled or not, and no relink writes it again (a removed
link must survive a relink). A link set by hand lifts the refusal of the same entity.
"""

import json
from typing import Any

from neo4j import ManagedTransaction

from anamnema.archive_models import digest
from anamnema.card_graph import CardGraph
from anamnema.graph_store import GraphStore, MemoryDenied, query
from anamnema.setup_config import SetupError

UNCONFIRMED = "unconfirmed"


def ambiguity_line(raw: str) -> tuple[str, str]:
    """A stored ambiguity as its name and its readable line: "Camden -> Andie | Saro"."""
    try:
        item = json.loads(raw)
        name = str(item["name"])
        return name, f"{name} -> {' | '.join(str(c) for c in item['candidates'])}"
    except ValueError, KeyError, TypeError:
        return raw, raw


class EntityQuestions:
    """One assistant's open entity questions, and the hand decisions that answer them."""

    def __init__(self, store: GraphStore) -> None:
        self.store = store
        self.note, self.entity = store.settings.note_label, store.settings.entity_label

    def questions(self, instance: str, limit: int) -> dict[str, list[dict[str, Any]]]:
        """Notes with a name that fits several entities, proposed entities nobody confirmed,
        and card moves a rebuild could not place; at most ``limit`` of each, newest first."""
        ambiguous = self.store.read(
            f"MATCH (n:{self.note} {{instance:$instance}}) "
            "WHERE size(coalesce(n.entity_ambiguous, [])) > 0 AND n.status = 'active' "
            "RETURN n.note_id AS note, n.text AS text, n.entity_ambiguous AS ambiguous "
            "ORDER BY n.said_at DESC, n.note_id LIMIT $limit",
            instance=instance,
            limit=limit,
        )
        unconfirmed = self.store.read(
            f"MATCH (e:{self.entity} {{instance:$instance, status:$status}}) "
            f"OPTIONAL MATCH (n:{self.note})-[:ABOUT_ENTITY]->(e) "
            "RETURN e.name AS name, e.type AS type, count(n) AS notes "
            "ORDER BY notes DESC, name LIMIT $limit",
            instance=instance,
            status=UNCONFIRMED,
            limit=limit,
        )
        moves = self.store.read(
            f"MATCH (m:{self.store.settings.move_label} {{instance:$instance}}) "
            "WHERE coalesce(m.unsettled, false) "
            f"MATCH (e:{self.entity} {{id:m.entity}}) "
            "RETURN m.id AS id, e.name AS entity, m.text AS text, m.front AS front, "
            "m.reason AS reason ORDER BY m.at DESC LIMIT $limit",
            instance=instance,
            limit=limit,
        )
        return {
            "ambiguous": [
                {**row, "ambiguous": [ambiguity_line(a)[1] for a in row["ambiguous"]]}
                for row in ambiguous
            ],
            "unconfirmed": [dict(row) for row in unconfirmed],
            "moves": [dict(row) for row in moves],
        }

    def open_ambiguities(self, instance: str, note: str) -> list[str] | None:
        """A note's open ambiguity lines; None when the assistant has no such note."""
        rows = self.store.read(
            f"MATCH (n:{self.note} {{id:$id, instance:$instance}}) "
            "RETURN coalesce(n.entity_ambiguous, []) AS ambiguous",
            id=digest([instance, note]),
            instance=instance,
        )
        return [ambiguity_line(a)[1] for a in rows[0]["ambiguous"]] if rows else None

    def status(self, instance: str, name: str) -> str | None:
        """An entity's state, or None when the assistant has no entity of that exact name."""
        rows = self.store.read(
            f"MATCH (e:{self.entity} {{id:$id, instance:$instance}}) RETURN e.status AS status",
            id=CardGraph.key(instance, name),
            instance=instance,
        )
        return str(rows[0]["status"]) if rows else None

    def settle(self, instance: str, note: str, name: str, entity: str, reason: str) -> None:
        """Answer one ambiguity: the note's ``name`` means ``entity`` (any live entity of the
        assistant, not only a listed candidate); its open line goes and a settled link is set."""

        key = digest([instance, note])

        def work(tx: ManagedTransaction) -> None:
            found = query(
                tx,
                f"MATCH (n:{self.note} {{id:$note, instance:$instance}}) "
                "SET n.entity_lock=true RETURN coalesce(n.entity_ambiguous, []) AS ambiguous",
                note=key,
                instance=instance,
            )
            stored = list(found[0]["ambiguous"]) if found else []
            kept = [a for a in stored if ambiguity_line(a)[0] != name]
            rows = (
                query(
                    tx,
                    f"MATCH (n:{self.note} {{id:$note, instance:$instance}}) "
                    f"MATCH (e:{self.entity} {{id:$entity, instance:$instance}}) "
                    "WHERE e.status <> 'dropped' "
                    "SET n.entity_ambiguous=$kept, "
                    "n.entity_refused=CASE WHEN n.entity_refused IS NULL THEN null "
                    "ELSE [x IN n.entity_refused WHERE x <> e.name] END, "
                    # Its reason goes with it (as the hand link in card_graph).
                    "n.entity_refused_why=CASE WHEN n.entity_refused_why IS NULL THEN null "
                    "ELSE [x IN n.entity_refused_why WHERE NOT x STARTS WITH e.name + ': '] END "
                    "MERGE (n)-[r:ABOUT_ENTITY]->(e) "
                    "SET r.settled=true, r.pinned=coalesce(r.pinned, false), r.reason=$reason, "
                    "r.linked_at=datetime(), e.revision=e.revision+1, e.card_valid=false "
                    "REMOVE n.entity_lock RETURN n.note_id AS id",
                    note=key,
                    instance=instance,
                    entity=CardGraph.key(instance, entity),
                    kept=kept,
                    reason=reason,
                )
                if len(kept) < len(stored)
                else []
            )
            if not rows:
                raise MemoryDenied(self._why_not_settled(instance, note, name, entity))

        self.store.write(work)

    def refuse(self, instance: str, note: str, entity: str, reason: str) -> None:
        """The note is not about ``entity``, decided by hand: every link of the pair goes, settled
        ones included, and the name is kept refused with why, so no relink writes it again."""

        def work(tx: ManagedTransaction) -> None:
            rows = query(
                tx,
                f"MATCH (n:{self.note} {{id:$note, instance:$instance}}) "
                f"MATCH (e:{self.entity} {{id:$entity, instance:$instance}}) "
                "OPTIONAL MATCH (n)-[r:ABOUT_ENTITY]->(e) "
                "DELETE r "
                "WITH DISTINCT n, e "
                "SET e.revision=e.revision+1, e.card_valid=false, "
                "n.entity_refused = [x IN coalesce(n.entity_refused, []) WHERE x <> e.name] "
                "+ e.name, "
                "n.entity_refused_why = [x IN coalesce(n.entity_refused_why, []) "
                "WHERE NOT x STARTS WITH $prefix] + ($prefix + $reason) "
                "RETURN n.note_id AS id",
                note=digest([instance, note]),
                instance=instance,
                entity=CardGraph.key(instance, entity),
                prefix=f"{entity}: ",
                reason=reason,
            )
            if not rows:
                raise MemoryDenied(self._why_not_linked(instance, note, entity))

        self.store.write(work)

    def _why_not_linked(self, instance: str, note: str, entity: str) -> str:
        """What a refused unlink lacked: the note, or an entity of that exact name."""
        if self.open_ambiguities(instance, note) is None:
            return f"nothing changed: no note with the id {note!r}; give the full id"
        if self.status(instance, entity) is None:
            return f"nothing changed: no entity named exactly {entity!r}"
        return f"nothing changed: the entity {entity!r} is {self.status(instance, entity)}"

    def _why_not_settled(self, instance: str, note: str, name: str, entity: str) -> str:
        """What a refused settle lacked: the note, its open line for the name, or the entity."""
        lines = self.open_ambiguities(instance, note)
        if lines is None:
            return f"nothing settled: no note with the id {note!r}; give the full id"
        if not any(line.startswith(f"{name} -> ") for line in lines):
            listed = "; ".join(lines) or "none"
            return (
                f"nothing settled: note {note} has no open ambiguity for the name {name!r} "
                f"(its open ones: {listed})"
            )
        state = self.status(instance, entity)
        if state is None:
            return f"nothing settled: no entity named exactly {entity!r}"
        return f"nothing settled: the entity {entity!r} is {state}"


def check_reason(reason: str | None) -> str:
    """A hand decision on an entity link always carries why."""
    if not reason or not reason.strip():
        raise SetupError("a link is settled or refused by hand only with --reason")
    return reason.strip()
