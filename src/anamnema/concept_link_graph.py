"""The notes' concept links in the graph: which notes are owed a judgement, the links, the states.

A note is owed a judgement when it was never judged, its last call failed, or it was judged by the
model under another vocabulary version or another text. The model's links are
``(note)-[:APPLIES_WHEN {origin:'model'}]->(concept)``, keyed like the lessons' links; a lesson's
own are ``origin:'lesson'`` and those a proposal brought are ``origin:'proposal'``.

Differences: a judgement is written only while the note still holds the judged text, as the entity
links are; a link judged incorrect (``fit``) is kept through a new judgement, so the verdict
survives; a note the model left out is tried again after the untried ones."""

from typing import Any

from neo4j import ManagedTransaction

from anamnema.archive_models import digest
from anamnema.concept_linker import FAILED, NO_FIT, Links
from anamnema.graph_store import GraphStore, query

MODEL_ORIGIN = "model"


class ConceptLinkGraph:
    """One assistant's note-to-concept links."""

    def __init__(self, store: GraphStore) -> None:
        self.store = store
        s = store.settings
        self.note, self.concept, self.lesson = s.note_label, s.concept_label, s.lesson_label

    def _active(self) -> str:
        return (
            "n.insertion_complete=true AND n.status='active' "
            "AND NOT coalesce(n.wrong_open,false) AND n.kind IN $kinds "
        )

    def pending(
        self,
        instance: str,
        kinds: tuple[str, ...],
        version: str,
        limit: int,
        ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Notes owed a judgement, least tried and oldest first; with ``ids``, only those."""
        return self.store.read(
            f"MATCH (n:{self.note} {{instance:$instance}}) WHERE {self._active()}"
            "AND ($ids IS NULL OR n.note_id IN $ids) AND ("
            " n.link_state IN ['pending','failed']"
            " OR (n.link_state IS NULL"
            f"     AND NOT EXISTS {{ MATCH (n)-[:APPLIES_WHEN]->(:{self.concept}) }})"
            " OR (n.link_state IN ['no_fit','linked'] AND n.link_origin=$origin"
            "     AND (coalesce(n.link_version,'')<>$version"
            "          OR coalesce(n.link_text,'')<>n.text))) "
            "RETURN n.note_id AS id, n.text AS text, n.kind AS kind "
            "ORDER BY coalesce(n.link_attempts,0), n.said_at, n.note_id LIMIT $limit",
            instance=instance,
            kinds=list(kinds),
            version=version,
            origin=MODEL_ORIGIN,
            limit=limit,
            ids=ids,
        )

    def no_fit(self, instance: str, kinds: tuple[str, ...], limit: int) -> list[dict[str, Any]]:
        """The notes judged to fit no concept, for another pass now that one may be proposed."""
        return self.store.read(
            f"MATCH (n:{self.note} {{instance:$instance}}) WHERE {self._active()}"
            "AND n.link_state=$state "
            "RETURN n.note_id AS id, n.text AS text, n.kind AS kind "
            "ORDER BY n.said_at, n.note_id LIMIT $limit",
            instance=instance,
            kinds=list(kinds),
            state=NO_FIT,
            limit=limit,
        )

    def notes(self, instance: str, kinds: tuple[str, ...], ids: list[str]) -> list[dict[str, Any]]:
        """These notes, whatever their state (``link-concepts --notes``)."""
        return self.store.read(
            f"MATCH (n:{self.note} {{instance:$instance}}) WHERE {self._active()}"
            "AND n.note_id IN $ids RETURN n.note_id AS id, n.text AS text, n.kind AS kind "
            "ORDER BY n.note_id",
            instance=instance,
            kinds=list(kinds),
            ids=ids,
        )

    def counts(self, instance: str, kinds: tuple[str, ...]) -> dict[str, dict[str, int]]:
        """Notes per kind and link state; an advice kind never judged is ``pending``."""
        rows = self.store.read(
            f"MATCH (n:{self.note} {{instance:$instance}}) "
            "WHERE n.insertion_complete=true AND n.status='active' "
            "WITH n, CASE WHEN n.link_state IS NOT NULL THEN n.link_state "
            f"WHEN EXISTS {{ MATCH (n)-[:APPLIES_WHEN]->(:{self.concept}) }} THEN 'linked' "
            "WHEN n.kind IN $kinds THEN 'pending' ELSE 'not_linkable' END AS state "
            "RETURN n.kind AS kind, state, count(*) AS notes ORDER BY kind, state",
            instance=instance,
            kinds=list(kinds),
        )
        counted: dict[str, dict[str, int]] = {}
        for row in rows:
            counted.setdefault(str(row["kind"]), {})[str(row["state"])] = int(row["notes"])
        return counted

    def write(self, instance: str, links: Links, texts: dict[str, str], version: str) -> int:
        """Each judged note's state, and its model links replaced unless the call failed for it;
        only a note still holding the judged text is written. The notes written."""
        rows = [
            {
                "key": digest([instance, state["note"]]),
                "text": texts[state["note"]],
                "state": state["state"],
                "reason": state["reason"],
                "bound": state["state"] != FAILED,
                "concepts": [
                    {"key": digest([instance, name]), "name": name}
                    for name in links.bindings.get(state["note"], [])
                ],
            }
            for state in links.states
            if state["note"] in texts
        ]
        if not rows:
            return 0

        def work(tx: ManagedTransaction) -> int:
            result = query(
                tx,
                _WRITE.format(note=self.note, concept=self.concept),
                rows=rows,
                instance=instance,
                origin=MODEL_ORIGIN,
                model=links.model,
                version=version,
            )
            return int(result[0]["written"]) if result else 0

        return self.store.write(work)

    def holding(self, instance: str, texts: dict[str, str]) -> set[str]:
        """The notes that still hold the text they were judged on, each taken under its write
        lock first, so nothing changes them between this read and the writes that follow in the
        same transaction."""
        if not texts:
            return set()

        def work(tx: ManagedTransaction) -> set[str]:
            rows = query(
                tx,
                f"MATCH (n:{self.note} {{instance:$instance}}) WHERE n.note_id IN $ids "
                "SET n.text = n.text "
                "RETURN n.note_id AS id, n.text AS text",
                instance=instance,
                ids=sorted(texts),
            )
            return {str(row["id"]) for row in rows if texts.get(str(row["id"])) == row["text"]}

        return self.store.write(work)

    def relabel(self, instance: str, kinds: list[dict[str, str]], model: str) -> int:
        """Give each active note the kind its rows show, if it still has the kind judged; the
        old kind stays in ``kind_was`` with the reason."""
        if not kinds:
            return 0

        def work(tx: ManagedTransaction) -> int:
            result = query(
                tx,
                "UNWIND $rows AS row "
                f"MATCH (n:{self.note} {{instance:$instance, note_id:row.id}}) "
                "WHERE n.status='active' AND n.kind=row.was "
                "SET n.kind_was=n.kind, n.kind=row.kind, "
                "n.kind_reason='link kind check (' + $model + '): ' + row.reason "
                "RETURN count(n) AS relabelled",
                rows=kinds,
                instance=instance,
                model=model,
            )
            return int(result[0]["relabelled"]) if result else 0

        return self.store.write(work)

    def bind_lessons(self, instance: str, name: str, notes: list[str]) -> int:
        """Link a proposed concept to the lessons holding these notes, when the note itself is
        linked to it: lessons formed before the proposal existed come with it. The lesson's concept
        list follows its links."""
        if not notes:
            return 0

        def work(tx: ManagedTransaction) -> int:
            result = query(
                tx,
                f"MATCH (c:{self.concept} {{id:$concept}}) "
                f"MATCH (n:{self.note} {{instance:$instance}})-[:APPLIES_WHEN]->(c) "
                "WHERE n.note_id IN $notes "
                f"MATCH (n)-[:EPISODE_OF]->(l:{self.lesson} {{instance:$instance}}) "
                "WHERE coalesce(l.valid, true) "
                "MERGE (l)-[r:APPLIES_WHEN]->(c) "
                "ON CREATE SET r.origin='proposal', r.at=datetime() "
                "WITH DISTINCT l "
                "SET l.concepts = coalesce(l.concepts, []) + "
                "CASE WHEN $name IN coalesce(l.concepts, []) THEN [] ELSE [$name] END, "
                "l.revision = coalesce(l.revision, 0) + 1 "
                "RETURN count(l) AS bound",
                concept=digest([instance, name]),
                instance=instance,
                notes=notes,
                name=name,
            )
            return int(result[0]["bound"]) if result else 0

        return self.store.write(work)


_WRITE = """
UNWIND $rows AS r
MATCH (n:{note} {{id:r.key, instance:$instance}})
WHERE n.text = r.text AND n.status = 'active'
SET n.link_state = r.state, n.link_reason = r.reason, n.link_origin = $origin,
    n.link_model = $model, n.link_version = $version, n.link_at = datetime(),
    n.link_text = n.text,
    n.link_attempts = CASE WHEN r.state = 'failed' THEN coalesce(n.link_attempts, 0) + 1 ELSE 0 END
WITH n, r
OPTIONAL MATCH (n)-[old:APPLIES_WHEN]->(:{concept})
WHERE r.bound AND old.origin = $origin AND coalesce(old.fit, '') <> 'incorrect'
WITH n, r, collect(old) AS olds
FOREACH (o IN olds | DELETE o)
WITH n, r
UNWIND (CASE WHEN r.bound AND size(r.concepts) > 0 THEN r.concepts ELSE [null] END) AS c
WITH n, c
FOREACH (_ IN CASE WHEN c IS NULL THEN [] ELSE [1] END |
    MERGE (t:{concept} {{id: c.key}})
    ON CREATE SET t.instance = $instance, t.name = c.name, t.created_at = datetime()
    MERGE (n)-[e:APPLIES_WHEN]->(t)
    ON CREATE SET e.origin = $origin
    SET e.model = $model, e.version = $version, e.at = datetime())
RETURN count(DISTINCT n) AS written
"""
