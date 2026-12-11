"""The concepts the memory proposes: stored unconfirmed, fired by live actions, reviewed.

Open activity list: the packaged list is not closed. A proposal passes code's guard first
(``concepts.guard``), is stored as ``unconfirmed`` and brings nothing before an action until a
review confirms it; the first live action that reaches it is recorded, and only a concept that fired
can be confirmed.

Anamnema links lessons, not notes, to concepts (the lesson writer chooses them), so merging or
dropping a proposal moves or removes it on its lessons: the ``APPLIES_WHEN`` link and the
lesson's ``concepts`` list both, with a new lesson revision so a judgement running meanwhile
conflicts instead of writing over the change.
"""

import json
from typing import Any

from neo4j import ManagedTransaction

from anamnema.archive_models import digest
from anamnema.concepts import (
    CONFIRMED,
    MEMORY_ORIGIN,
    UNCONFIRMED,
    Concept,
    Vocabulary,
    concept_of,
)
from anamnema.graph_store import GraphStore, query
from anamnema.receipts import Receipt, apply_once
from anamnema.setup_config import SetupError

DECISIONS = ("confirm", "fix", "merge", "drop")
# What a fix can change: the definition and how the action is recognised, without the
# examples, which only the guard reads.
FIXABLE = ("definition", "aliases", "write_suffixes", "operators")
MAX_ACTION_CHARACTERS = 300


def _checked_review(
    name: str, decision: str, changes: dict[str, Any], reason: str, known: set[str]
) -> tuple[str, dict[str, Any]]:
    """The merge target and the fixable changes of a review, or why the review is refused."""
    if decision not in DECISIONS:
        raise SetupError(f"unknown review decision {decision!r}")
    if not reason.strip():
        raise SetupError("a concept review needs a reason")
    into = str(changes.get("into") or "") if decision == "merge" else ""
    if decision == "merge" and (not into or into == name or into not in known):
        raise SetupError("merge needs --into, a different concept that exists")
    fix = {key: value for key, value in changes.items() if key in FIXABLE}
    if decision == "fix" and (not fix or set(changes) - set(FIXABLE)):
        raise SetupError(f"fix changes only {', '.join(FIXABLE)}")
    return into, fix


class ConceptStore:
    """One assistant's proposed concepts in the graph, keyed like the lessons' concept links."""

    def __init__(self, store: GraphStore) -> None:
        self.store = store

    def _key(self, instance: str, name: str) -> str:
        return digest([instance, name])

    def proposed(self, instance: str) -> list[dict[str, Any]]:
        """The proposals not dropped or merged, by name."""
        rows = self.store.read(
            f"MATCH (c:{self.store.settings.concept_label} "
            "{instance:$instance, origin:$origin}) "
            "WHERE c.status IN [$unconfirmed, $confirmed] "
            "RETURN c {.name, .definition, .aliases, .write_suffixes, .operators, .status, "
            ".fires_on, .not_on, .reason, .fired, .fired_action, "
            "proposed_at: toString(c.proposed_at), fired_at: toString(c.fired_at)} AS concept "
            "ORDER BY c.name",
            instance=instance,
            origin=MEMORY_ORIGIN,
            unconfirmed=UNCONFIRMED,
            confirmed=CONFIRMED,
        )
        return [dict(row["concept"]) for row in rows]

    def closed(self, instance: str) -> dict[str, str]:
        """The proposals a review dropped or merged: name to the concept it was merged into,
        or "" for a drop. Such a name stays decided: it is never proposed again.
        """
        rows = self.store.read(
            f"MATCH (c:{self.store.settings.concept_label} "
            "{instance:$instance, origin:$origin}) "
            "WHERE c.status IN ['dropped', 'merged'] "
            "RETURN c.name AS name, coalesce(c.merged_into, '') AS into",
            instance=instance,
            origin=MEMORY_ORIGIN,
        )
        return {str(row["name"]): str(row["into"]) for row in rows}

    def vocabulary(self, instance: str, base: Vocabulary) -> Vocabulary:
        """The packaged list with this assistant's live proposals; a listed id always wins."""
        return base.with_proposed([concept_of(row) for row in self.proposed(instance)])

    def write_proposed(
        self,
        instance: str,
        concept: Concept,
        examples: tuple[dict[str, str], dict[str, str]],
        reason: str,
        model: str,
    ) -> None:
        """Store a proposal that passed its guard as unconfirmed, with the examples it passed on.

        A name already reviewed keeps its decision: a proposal never reopens a dropped or merged
        concept, nor sets a confirmed one back to unconfirmed.
        """

        def work(tx: ManagedTransaction) -> None:
            query(
                tx,
                f"MERGE (c:{self.store.settings.concept_label} {{id:$id}}) "
                "ON CREATE SET c.instance=$instance, c.name=$name, c.created_at=datetime() "
                "WITH c WHERE c.status IS NULL "
                "SET c.origin=$origin, c.status=$status, c.definition=$definition, "
                "c.aliases=$aliases, c.write_suffixes=$suffixes, c.operators=$operators, "
                "c.fires_on=$fires_on, c.not_on=$not_on, c.reason=$reason, c.model=$model, "
                "c.proposed_at=datetime(), c.reviews=[], c.fired=0",
                id=self._key(instance, concept.id),
                instance=instance,
                name=concept.id,
                origin=MEMORY_ORIGIN,
                status=UNCONFIRMED,
                definition=concept.definition,
                aliases=list(concept.aliases),
                suffixes=list(concept.write_suffixes),
                operators=list(concept.operators),
                fires_on=json.dumps(examples[0], ensure_ascii=False, sort_keys=True),
                not_on=json.dumps(examples[1], ensure_ascii=False, sort_keys=True),
                reason=reason,
                model=model,
            )

        self.store.write(work)

    def fired(self, instance: str, names: list[str], action: str) -> None:
        """Record the live action that reached these unconfirmed proposals."""
        if not names:
            return

        def work(tx: ManagedTransaction) -> None:
            query(
                tx,
                f"MATCH (c:{self.store.settings.concept_label} "
                "{instance:$instance, origin:$origin, status:$status}) "
                "WHERE c.name IN $names "
                "SET c.fired_at=datetime(), c.fired_action=$action, "
                "c.fired=coalesce(c.fired, 0) + 1",
                instance=instance,
                origin=MEMORY_ORIGIN,
                status=UNCONFIRMED,
                names=sorted(names),
                action=action[:MAX_ACTION_CHARACTERS],
            )

        self.store.write(work)

    def review(
        self,
        instance: str,
        name: str,
        decision: str,
        changes: dict[str, Any],
        reason: str,
        known: set[str],
        receipt: Receipt | None = None,
    ) -> dict[str, Any]:
        """Apply one review decision to a proposal and log it on the proposal.

        confirm: it recognises the actions it fired on (only after one fired it); fix: its
        definition or recognition corrected, still unconfirmed; merge: its lessons move to
        ``changes["into"]``, which must be a concept in ``known``; drop: its lessons lose it.
        With a ``receipt`` the decision and its receipt commit together, and a request id
        already applied answers with its stored result.
        """
        into, fix = _checked_review(name, decision, changes, reason, known)
        log = json.dumps(
            {"decision": decision, "reason": reason, "into": into, "changes": fix},
            ensure_ascii=False,
            sort_keys=True,
        )
        s = self.store.settings
        key = self._key(instance, name)

        result = {"concept": name, "decision": decision, **({"into": into} if into else {})}

        def work(tx: ManagedTransaction) -> dict[str, Any]:
            current = query(
                tx,
                f"MATCH (c:{s.concept_label} {{id:$id, origin:$origin}}) "
                "RETURN c.status AS status, c.fired_at AS fired",
                id=key,
                origin=MEMORY_ORIGIN,
            )
            if not current or current[0]["status"] not in (UNCONFIRMED, CONFIRMED):
                raise SetupError(f"no proposed concept {name} to review")
            if decision == "confirm" and current[0]["fired"] is None:
                raise SetupError(
                    f"{name} never fired on a live action: fix, merge or drop it, "
                    "confirm only after"
                )
            self._record_review(tx, (instance, name, key), decision, (into, fix, log))
            return result

        if receipt is not None:
            return apply_once(self.store, receipt, work)
        return self.store.write(work)

    def _record_review(
        self,
        tx: ManagedTransaction,
        concept: tuple[str, str, str],
        decision: str,
        change: tuple[str, dict[str, Any], str],
    ) -> None:
        """Write one review decision on the concept: confirm, fix, or merge or drop it."""
        instance, name, key = concept
        into, fix, log = change
        s = self.store.settings
        if decision == "confirm":
            query(
                tx,
                f"MATCH (c:{s.concept_label} {{id:$id}}) SET c.status=$status, "
                "c.confirmed_at=datetime(), c.reviews=c.reviews + [$log]",
                id=key,
                status=CONFIRMED,
                log=log,
            )
        elif decision == "fix":
            query(
                tx,
                f"MATCH (c:{s.concept_label} {{id:$id}}) SET c += $fix, "
                "c.reviews=c.reviews + [$log]",
                id=key,
                fix=fix,
                log=log,
            )
        else:
            self._move(tx, instance, name, into)
            query(
                tx,
                f"MATCH (c:{s.concept_label} {{id:$id}}) SET c.status=$status, "
                "c.merged_into=$into, c.reviews=c.reviews + [$log]",
                id=key,
                status="merged" if decision == "merge" else "dropped",
                into=into or None,
                log=log,
            )

    def _move(self, tx: ManagedTransaction, instance: str, name: str, into: str) -> None:
        """Take the concept off its lessons, and put ``into`` on them when it is a merge."""
        s = self.store.settings
        query(
            tx,
            f"MATCH (l:{s.lesson_label} {{instance:$instance}})-[r:APPLIES_WHEN]->"
            f"(c:{s.concept_label} {{id:$id}}) "
            "DELETE r "
            "SET l.concepts=[x IN coalesce(l.concepts, []) WHERE x <> $name] "
            "+ CASE WHEN $into = '' OR $into IN coalesce(l.concepts, []) THEN [] "
            "ELSE [$into] END, "
            "l.revision=coalesce(l.revision, 0) + 1 "
            "WITH l WHERE $into <> '' "
            f"MERGE (t:{s.concept_label} {{id:$target}}) "
            "ON CREATE SET t.instance=$instance, t.name=$into "
            "MERGE (l)-[:APPLIES_WHEN]->(t)",
            instance=instance,
            id=self._key(instance, name),
            name=name,
            into=into,
            target=self._key(instance, into) if into else "",
        )
        # The notes linked to it: a merge moves each link to the
        # target with its origin kept and where it came from; a drop removes it and records on
        # the note that its concept was dropped.
        query(
            tx,
            f"MATCH (n:{s.note_label} {{instance:$instance}})-[r:APPLIES_WHEN]->"
            f"(c:{s.concept_label} {{id:$id}}) "
            "WITH n, r, properties(r) AS kept "
            "DELETE r "
            "WITH n, kept "
            "FOREACH (_ IN CASE WHEN $into <> '' THEN [1] ELSE [] END | "
            f"  MERGE (t:{s.concept_label} {{id:$target}}) "
            "  ON CREATE SET t.instance = $instance, t.name = $into "
            "  MERGE (n)-[m:APPLIES_WHEN]->(t) SET m += kept, m.moved_from = $name) "
            "FOREACH (_ IN CASE WHEN $into = '' THEN [1] ELSE [] END | "
            "  SET n.link_state = 'no_fit', n.link_reason = 'its proposed concept was dropped')",
            instance=instance,
            id=self._key(instance, name),
            name=name,
            into=into,
            target=self._key(instance, into) if into else "",
        )

    def notes(self, instance: str, name: str) -> list[dict[str, Any]]:
        """The notes linked to one concept, with each link's origin, for its review."""
        s = self.store.settings
        rows = self.store.read(
            f"MATCH (n:{s.note_label} {{instance:$instance}})-[r:APPLIES_WHEN]->"
            f"(c:{s.concept_label} {{id:$id}}) "
            "RETURN n.note_id AS id, n.text AS text, r.origin AS origin ORDER BY id",
            instance=instance,
            id=self._key(instance, name),
        )
        return [dict(row) for row in rows]

    def lessons(self, instance: str, name: str) -> list[dict[str, Any]]:
        """The lessons linked to one concept, for its review."""
        s = self.store.settings
        rows = self.store.read(
            f"MATCH (l:{s.lesson_label} {{instance:$instance}})-[:APPLIES_WHEN]->"
            f"(c:{s.concept_label} {{id:$id}}) "
            "RETURN l.lesson_id AS id, l.statement AS statement ORDER BY id",
            instance=instance,
            id=self._key(instance, name),
        )
        return [dict(row) for row in rows]

    def reviews(self, instance: str) -> list[dict[str, Any]]:
        """Every proposal with its status, firings and review log: the health signal."""
        rows = self.store.read(
            f"MATCH (c:{self.store.settings.concept_label} "
            "{instance:$instance, origin:$origin}) "
            "RETURN c.name AS name, c.status AS status, coalesce(c.fired, 0) AS fired, "
            "coalesce(c.reviews, []) AS reviews ORDER BY c.name",
            instance=instance,
            origin=MEMORY_ORIGIN,
        )
        return [dict(row) for row in rows]
