"""The two roads to a lesson before an action that are not meaning: concepts and match rules.

Match rules are kept on the lesson apart from its judged fields: writing one is no new lesson
version."""

import json
from typing import Any

from neo4j import ManagedTransaction

from anamnema.graph_store import GraphStore, query
from anamnema.lesson_rules import parse_rules
from anamnema.setup_config import SetupError

MAX_RULES = 32


class LessonRoads:
    """Owned, valid, unmerged lessons by concept, and the lessons that carry match rules."""

    def __init__(self, store: GraphStore) -> None:
        self.store = store

    def by_concepts(
        self,
        instance: str,
        names: set[str],
        vector: tuple[float, ...],
        limit: int,
        in_turns: bool = False,
    ) -> list[tuple[str, float]]:
        """The owned valid lessons linked to any of these concepts, nearest the action first,
        at most ``limit``, each with its similarity.

        ``in_turns``: the concepts take turns before the limit, so one concept's many close
        lessons cannot starve another's; each lesson counts for the first of its concepts
        reached, in name order (``home``)."""
        if not names:
            return []
        label = self.store.settings.lesson_label
        rows = self.store.read(
            f"MATCH (l:{label} {{instance:$instance}}) "
            "WHERE l.valid=true AND NOT coalesce(l.status,'') IN ['merged','retired'] "
            "AND any(c IN coalesce(l.concepts, []) WHERE c IN $names) "
            "AND l.passage_vector IS NOT NULL "
            "WITH l, vector.similarity.cosine(l.passage_vector, $vector) AS score "
            "RETURN l.lesson_id AS id, score, "
            "[c IN coalesce(l.concepts, []) WHERE c IN $names] AS reached "
            "ORDER BY score DESC, id" + ("" if in_turns else " LIMIT $limit"),
            instance=instance,
            names=sorted(names),
            vector=list(vector),
            limit=limit,
        )
        found = [(str(row["id"]), float(row["score"])) for row in rows]
        if not in_turns:
            return found
        home = {str(row["id"]): min(row["reached"]) for row in rows}
        turns = in_turns_of([identity for identity, _ in found], home)[:limit]
        score = dict(found)
        return [(identity, score[identity]) for identity in turns]

    def on_activity(
        self, instance: str, notes: list[str], all_up_to: int, limit: int
    ) -> tuple[list[str], int]:
        """Owned live lessons sharing an activity with these notes, and how many were left out.

        An activity with at most ``all_up_to`` live lessons gives all of them; a larger one only
        its ``limit`` closest in meaning, so a ruling meets every lesson of a narrow activity
        without flooding the writer with a broad one. At most
        ``all_up_to + limit`` come back in all, the narrowest activities first.
        """
        if not notes or limit <= 0:
            return [], 0
        s = self.store.settings
        rows = self.store.read(
            f"MATCH (n:{s.note_label} {{instance:$instance}})-[:APPLIES_WHEN]->(c)"
            f"<-[:APPLIES_WHEN]-(l:{s.lesson_label} {{instance:$instance}}) "
            "WHERE n.note_id IN $notes AND l.valid=true "
            "AND NOT coalesce(l.status,'') IN ['merged','retired'] "
            "AND l.passage_vector IS NOT NULL AND n.passage_vector IS NOT NULL "
            "WITH c, l, max(vector.similarity.cosine(n.passage_vector, l.passage_vector)) AS score "
            "ORDER BY score DESC, l.lesson_id "
            "WITH c, collect({id: l.lesson_id, score: score}) AS found "
            "RETURN size(found) AS found, "
            "CASE WHEN size(found) <= $all_up_to THEN found ELSE found[0..$limit] END AS taken",
            instance=instance,
            notes=notes,
            all_up_to=all_up_to,
            limit=limit,
        )
        # One call meets at most one narrow activity whole plus one broad one's closest,
        # narrow activities first (40 rules over many activities gave the
        # judge 420 lessons when the cap held per activity).
        total = all_up_to + limit
        best: dict[str, float] = {}
        left = 0
        for row in sorted(rows, key=lambda r: int(r["found"])):
            for hit in row["taken"]:
                identity = str(hit["id"])
                if identity in best or len(best) < total:
                    best[identity] = max(best.get(identity, -1.0), float(hit["score"]))
                else:
                    left += 1
            left += int(row["found"]) - len(row["taken"])
        return sorted(best, key=lambda identity: (-best[identity], identity)), left

    def conflicts(self, instance: str, limit: int) -> list[dict[str, Any]]:
        """The owned lessons in conflict, held back until the review stop settles them."""
        rows = self.store.read(
            f"MATCH (l:{self.store.settings.lesson_label} {{instance:$instance}}) "
            "WHERE l.valid=true AND l.status='conflict' "
            "RETURN l.lesson_id AS id, l.statement AS statement, "
            "coalesce(l.conflict,'') AS conflict ORDER BY l.lesson_id LIMIT $limit",
            instance=instance,
            limit=limit,
        )
        return [dict(row) for row in rows]

    def rule_lessons(self, instance: str) -> list[dict[str, Any]]:
        """Every owned valid lesson that carries match rules: id and rules only."""
        label = self.store.settings.lesson_label
        rows = self.store.read(
            f"MATCH (l:{label} {{instance:$instance}}) "
            "WHERE l.match_rules IS NOT NULL AND l.valid=true "
            "AND NOT coalesce(l.status,'') IN ['merged','retired'] "
            "RETURN l.lesson_id AS id, l.match_rules AS match_rules",
            instance=instance,
        )
        return [dict(row) for row in rows]

    def set_rules(self, instance: str, lesson: str, rules: list[dict[str, Any]]) -> int:
        """Store a lesson's match rules beside its judged fields; how many rules are kept.

        Every rule must read back as a rule and name one of the lesson's routes. An empty list
        removes them. Only the assistant's own valid lesson is written.
        """
        if len(rules) > MAX_RULES:
            raise SetupError(f"at most {MAX_RULES} match rules per lesson")
        text = json.dumps(rules, ensure_ascii=False, sort_keys=True)
        if len(parse_rules(text)) != len(rules):
            raise SetupError("every match rule needs an integer route and list fields")
        label = self.store.settings.lesson_label

        def write(tx: ManagedTransaction) -> int:
            found = query(
                tx,
                f"MATCH (l:{label} {{instance:$instance, lesson_id:$lesson}}) "
                "WHERE l.valid=true AND coalesce(l.status,'') <> 'merged' "
                "RETURN l.routes AS routes",
                instance=instance,
                lesson=lesson,
            )
            if not found:
                raise SetupError("no owned valid lesson with that id")
            stored: object = found[0]["routes"]
            routes = len(json.loads(str(stored or "[]")))
            if any(not 0 <= rule.route < routes for rule in parse_rules(text)):
                raise SetupError("a match rule names a route the lesson does not have")
            query(
                tx,
                f"MATCH (l:{label} {{instance:$instance, lesson_id:$lesson}}) "
                "SET l.match_rules = CASE WHEN $empty THEN null ELSE $rules END, "
                "l.match_rules_at = toString(datetime())",
                instance=instance,
                lesson=lesson,
                rules=text,
                empty=not rules,
            )
            return len(rules)

        return self.store.write(write)


def in_turns_of(ordered: list[str], home: dict[str, str]) -> list[str]:
    """The ids reordered so their concepts take turns: each concept keeps its own order, and the
    concepts take their first turn in the order of their best id."""
    queues: dict[str, list[str]] = {}
    for item in ordered:
        queues.setdefault(home.get(item, ""), []).append(item)
    turns: list[str] = []
    while any(queues.values()):
        for queue in queues.values():
            if queue:
                turns.append(queue.pop(0))
    return turns
