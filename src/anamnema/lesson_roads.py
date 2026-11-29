"""The two roads to a lesson before an action that are not meaning: concepts and match rules.

Ported from the source project (7b8d1c9, alignment feature 4, 2026-11-28): ``graph_lessons.py``
``rule_lessons`` and ``set_match_rules``, and the concept road of ``hooks.py`` ``_advice``
(an action's activity concepts bring the lessons linked to them). Match rules are kept on the
lesson apart from its judged fields: writing one is no new lesson version.
"""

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
        self, instance: str, names: set[str], vector: tuple[float, ...], limit: int
    ) -> list[tuple[str, float]]:
        """The owned valid lessons linked to any of these concepts, nearest the action first,
        at most ``limit``, each with its similarity (the source project takes the nearest candidates of
        the concepts an action reaches, never an order by id)."""
        if not names:
            return []
        label = self.store.settings.lesson_label
        rows = self.store.read(
            f"MATCH (l:{label} {{instance:$instance}}) "
            "WHERE l.valid=true AND coalesce(l.status,'') <> 'merged' "
            "AND any(c IN coalesce(l.concepts, []) WHERE c IN $names) "
            "AND l.passage_vector IS NOT NULL "
            "WITH l, vector.similarity.cosine(l.passage_vector, $vector) AS score "
            "RETURN l.lesson_id AS id, score ORDER BY score DESC, id LIMIT $limit",
            instance=instance,
            names=sorted(names),
            vector=list(vector),
            limit=limit,
        )
        return [(str(row["id"]), float(row["score"])) for row in rows]

    def rule_lessons(self, instance: str) -> list[dict[str, Any]]:
        """Every owned valid lesson that carries match rules: id and rules only."""
        label = self.store.settings.lesson_label
        rows = self.store.read(
            f"MATCH (l:{label} {{instance:$instance}}) "
            "WHERE l.match_rules IS NOT NULL AND l.valid=true "
            "AND coalesce(l.status,'') <> 'merged' "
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
