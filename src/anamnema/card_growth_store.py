"""The store side of a card growing in the dialogue: spoken names, a rename, one new line.

Ported from the source project (7b8d1c9, alignment feature 6, 2026-11-28): ``graph_entities.py``
``set_aliases`` and ``rename``, and ``graph_entity_links.py`` ``card_lines``,
``insert_card_line`` and ``touch_card``. An entity's spoken names were read by the linker but
never written, so they stayed empty. A new line joins a card by its rating without a word of the
other lines changing; the card is then owed a rewrite (``card_owed``), which the finishing chain and
``build-cards`` give it.

Anamnema keys an entity by its name (``CardGraph.key``), so a rename moves the key: the entity,
and the card moves that point at it by key, take the new one, and the old name stays a spoken
name. A card that was current before the line stays current at its new revision; a card whose
rebuild was already pending stays pending, and the line comes with the rebuild.
"""

from typing import Any, cast

from neo4j import ManagedTransaction
from pydantic import JsonValue

from anamnema.archive_models import digest
from anamnema.card_graph import CardGraph
from anamnema.graph_store import GraphStore, MemoryConflict, MemoryDenied, query


class GrowthStore:
    """One assistant's entities and cards as a growing card needs them."""

    def __init__(self, store: GraphStore) -> None:
        self.store = store
        self.entity, self.statement = store.settings.entity_label, store.settings.statement_label

    def set_aliases(self, instance: str, name: str, add: list[str], remove: list[str]) -> None:
        """Add and remove spoken names of one live entity.

        Neither its own name nor another live entity's name is ever one of them: a family card
        had gathered the names of tools and repositories, each then a "which one is meant"
        doubt.
        """

        def work(tx: ManagedTransaction) -> None:
            rows = query(
                tx,
                f"MATCH (e:{self.entity} {{id:$key, instance:$instance}}) "
                "WHERE e.status <> 'dropped' "
                f"OPTIONAL MATCH (o:{self.entity} {{instance:$instance}}) "
                "WHERE o.status <> 'dropped' AND o <> e "
                "AND toLower(o.name) IN [a IN $add | toLower(a)] "
                "WITH e, collect(toLower(o.name)) AS taken "
                "WITH e, taken, "
                "[a IN coalesce(e.aliases, []) WHERE NOT toLower(a) IN $gone] AS kept "
                "SET e.aliases = kept + [a IN $add WHERE NOT toLower(a) IN "
                "[k IN kept | toLower(k)] AND toLower(a) <> toLower(e.name) "
                "AND NOT toLower(a) IN taken], "
                "e.updated_at = datetime() RETURN e.name AS name",
                key=CardGraph.key(instance, name),
                instance=instance,
                gone=[a.lower() for a in remove],
                add=list(dict.fromkeys(add)),
            )
            if not rows:
                raise MemoryDenied(f"no live entity named exactly {name!r}")

        self.store.write(work)

    def rename(self, instance: str, old: str, new: str) -> None:
        """The entity takes the new name; the old one stays a spoken name (the source project)."""
        old_key, new_key = CardGraph.key(instance, old), CardGraph.key(instance, new)

        def work(tx: ManagedTransaction) -> None:
            if query(tx, f"MATCH (e:{self.entity} {{id:$key}}) RETURN e.id AS id", key=new_key):
                raise MemoryConflict(f"an entity named {new!r} exists already")
            rows = query(
                tx,
                f"MATCH (e:{self.entity} {{id:$old, instance:$instance}}) "
                "WHERE e.status <> 'dropped' "
                "SET e.id=$new, e.name=$name, e.aliases=[a IN coalesce(e.aliases, []) "
                "WHERE toLower(a) <> toLower($name)] + $was, e.updated_at=datetime() "
                "RETURN e.id AS id",
                old=old_key,
                new=new_key,
                instance=instance,
                name=new,
                was=old,
            )
            if not rows:
                raise MemoryDenied(f"no live entity named exactly {old!r}")
            query(
                tx,
                f"MATCH (m:{self.store.settings.move_label} {{instance:$instance, entity:$old}}) "
                "SET m.entity=$new",
                instance=instance,
                old=old_key,
                new=new_key,
            )

        self.store.write(work)

    def current(self, instance: str, name: str) -> bool:
        """Whether the entity's card is built at its present revision."""
        rows = self.store.read(
            f"MATCH (e:{self.entity} {{id:$key, instance:$instance}}) "
            "RETURN coalesce(e.card_valid, false) AND e.card_built_revision = e.revision AS ok",
            key=CardGraph.key(instance, name),
            instance=instance,
        )
        return bool(rows and rows[0]["ok"])

    def lines(self, instance: str, name: str) -> list[dict[str, Any]]:
        """Every line of the card in rank order, with its page and the state of its notes."""
        s = self.store.settings
        rows = self.store.read(
            f"MATCH (s:{self.statement} {{instance:$instance}})-[:OF]->"
            f"(e:{self.entity} {{id:$key}}) "
            f"OPTIONAL MATCH (n:{s.note_label} {{instance:$instance}}) WHERE n.note_id IN s.notes "
            "WITH s, collect({id: n.note_id, status: n.status, wrong_open: n.wrong_open}) "
            "AS notes "
            "RETURN s {.id, .text, .rank, .front, .score, .who, .moved, .notes} AS line, notes "
            "ORDER BY s.rank",
            instance=instance,
            key=CardGraph.key(instance, name),
        )
        found: list[dict[str, Any]] = []
        for row in rows:
            line = dict(row["line"])
            by_id = {str(n["id"]): n for n in row["notes"] if n.get("id")}
            found.append(
                {
                    **line,
                    "page": 1 if line.get("front") else 2,
                    # In the line's own order: a repeat sits under its first sound note.
                    "notes": [
                        by_id[str(i)]
                        for i in cast(list[object], line.get("notes") or [])
                        if str(i) in by_id
                    ],
                }
            )
        return found

    def insert_line(
        self, instance: str, name: str, line: dict[str, Any], keep_current: bool
    ) -> None:
        """One new line at its rank; the lines below move down one rank, and ``demote`` (the
        weakest movable line when page one is full) goes to the facts. No other word changes.
        With ``keep_current`` the card stays current at its new revision; it is owed a rewrite.
        """
        key = CardGraph.key(instance, name)

        def work(tx: ManagedTransaction) -> None:
            entity = query(
                tx,
                f"MATCH (e:{self.entity} {{id:$key, instance:$instance}}) "
                "WHERE e.status <> 'dropped' RETURN e.revision AS revision",
                key=key,
                instance=instance,
            )
            if not entity:
                raise MemoryDenied(f"no live entity named exactly {name!r}")
            query(
                tx,
                f"MATCH (s:{self.statement})-[:OF]->(e:{self.entity} {{id:$key}}) "
                "WHERE s.rank >= $rank SET s.rank = s.rank + 1",
                key=key,
                rank=line["rank"],
            )
            if line.get("demote"):
                query(
                    tx,
                    f"MATCH (s:{self.statement} {{id:$id}})-[:OF]->(e:{self.entity} {{id:$key}}) "
                    "SET s.front = false",
                    id=line["demote"],
                    key=key,
                )
            props = {
                "text": line["text"],
                "notes": [line["note"]],
                "front": bool(line["front"]),
                "score": float(line["score"]),
                "who": False,
                "moved": False,
                "id": digest([key, "grown", line["note"]]),
                "instance": instance,
                "rank": int(line["rank"]),
                "historical": False,
                "grown": True,
            }
            query(
                tx,
                f"MATCH (e:{self.entity} {{id:$key}}) CREATE (s:{self.statement}) "
                "SET s=$props, s.built_at=datetime() CREATE (s)-[:OF]->(e) "
                "SET e.card_owed=true, e.updated_at=datetime()"
                + (", e.card_valid=true, e.card_built_revision=e.revision" if keep_current else ""),
                key=key,
                props=props,
            )

        self.store.write(work)

    def add_repeat(self, instance: str, note: str, under: str, model: str) -> bool:
        """The captured ``note`` says again what ``under`` holds: one occurrence under it, as
        every repeat in Anamnema (the source project ``add_occurrences``). The note itself is stored
        already, so the occurrence is marked ``grown`` and keeps no proposal to restore; its card
        is owed a rebuild, as after any repeat. False when this telling was counted before.
        """
        told = self.store.note(instance, note)
        raw: object = told.get("source_ids") or []
        listed = cast(list[object], raw) if isinstance(raw, list) else []
        sources: list[JsonValue] = [str(s) for s in sorted(str(s) for s in listed)]
        props: dict[str, Any] = {
            "id": digest([instance, told.get("window"), sources, told.get("text")]),
            "instance": instance,
            "alias": note,
            "under": under,
            "verdict": "same_claim",
            "score": 1.0,
            "judged_by": model,
            "run": told.get("run"),
            "window": told.get("window"),
            "session": told.get("session"),
            "substrate": told.get("substrate"),
            "said_at": told.get("said_at"),
            "text": told.get("text"),
            "source_ids": sources,
            "proposal": "",
            "grown": True,
        }
        # Neo4j keeps no null property: the fingerprint is of what unmerge reads back.
        props = {key: value for key, value in props.items() if value is not None}
        fingerprint = digest({"said_at": None, **props})
        s = self.store.settings

        def work(tx: ManagedTransaction) -> bool:
            root = query(
                tx,
                f"MATCH (n:{s.note_label} {{id:$key, instance:$instance}}) "
                "RETURN n.status AS status, n.wrong_open AS wrong",
                key=digest([instance, under]),
                instance=instance,
            )
            if not root or root[0]["status"] != "active" or root[0]["wrong"]:
                raise MemoryDenied("repeat target is absent, inactive or wrong-open")
            if query(tx, f"MATCH (o:{s.occurrence_label} {{id:$id}}) RETURN o.id", id=props["id"]):
                return False
            query(
                tx,
                f"MATCH (n:{s.note_label} {{id:$root}}) "
                f"CREATE (o:{s.occurrence_label}) SET o=$props, o.fingerprint=$fingerprint, "
                "o.at=datetime() MERGE (n)-[:ALSO_SAID]->(o) "
                f"WITH n MATCH (n)-[:ABOUT_ENTITY]->(e:{s.entity_label}) "
                "SET e.revision=e.revision+1, e.card_valid=false",
                root=digest([instance, under]),
                props=props,
                fingerprint=fingerprint,
            )
            return True

        return self.store.write(work)
