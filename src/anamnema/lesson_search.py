"""Owner-widened lesson candidates and exact owner-budget pairing from the reviewed fixes."""

from typing import Any

from anamnema.graph_nearest import owned_nearest, owned_rows
from anamnema.graph_store import GraphStore, vector_check
from anamnema.setup_config import SetupError


def nearest_lessons(ranked: list[list[str]], limit: int) -> list[str]:
    """Each note's nearest lessons taken in turn, rank by rank, at most ``limit`` in all.

    the source project a task: the batch's lessons were filled note by note up to ``limit``, so the
    first note's nearest took every place and the other notes never met the lesson they
    repeated. Now every note's closest lesson is shown before any note's second.
    """
    chosen: list[str] = []
    for rank in range(max((len(ids) for ids in ranked), default=0)):
        for ids in ranked:
            if rank < len(ids) and ids[rank] not in chosen:
                chosen.append(ids[rank])
                if len(chosen) == limit:
                    return chosen
    return chosen


class LessonSearch:
    """Invalidated lessons cannot be current candidates; foreign rows never leave the store."""

    def __init__(self, store: GraphStore) -> None:
        self.store = store

    def candidates(self, instance: str, vector: tuple[float, ...], count: int) -> list[str]:
        """Widen past every foreign or invalid candidate, rather than fixed oversampling."""
        self._limit(instance, count)
        vector_check(vector, self.store.settings)
        label = self.store.settings.lesson_label
        rows = owned_nearest(
            lambda budget: self.store.read(
                owned_rows(
                    f"CYPHER 25 MATCH (l:{label}) "
                    f"SEARCH l IN (VECTOR INDEX {label.lower()}_passage FOR $vector LIMIT $budget) "
                    "SCORE AS score RETURN l.lesson_id AS id, score, "
                    "l.instance=$instance AND l.valid=true "
                    "AND NOT coalesce(l.status,'') IN ['retired','merged'] AS mine"
                ),
                vector=list(vector),
                budget=budget,
                keep=count,
                instance=instance,
            ),
            count,
        )
        return [str(row["id"]) for row in rows]

    def scored(
        self, instance: str, vector: tuple[float, ...], count: int
    ) -> list[tuple[str, float]]:
        """Owned valid lessons nearest an action, with their similarity, nearest first."""
        self._limit(instance, count)
        vector_check(vector, self.store.settings)
        label = self.store.settings.lesson_label
        rows = owned_nearest(
            lambda budget: self.store.read(
                owned_rows(
                    f"CYPHER 25 MATCH (l:{label}) "
                    f"SEARCH l IN (VECTOR INDEX {label.lower()}_passage FOR $vector LIMIT $budget) "
                    "SCORE AS score RETURN l.lesson_id AS id, score, "
                    "l.instance=$instance AND l.valid=true "
                    "AND NOT coalesce(l.status,'') IN ['retired','merged'] AS mine"
                ),
                vector=list(vector),
                budget=budget,
                keep=count,
                instance=instance,
            ),
            count,
        )
        return [(str(row["id"]), float(row["score"])) for row in rows]

    def pairs(
        self, instance: str, count: int, floor: float, lessons: list[str] | None = None
    ) -> list[tuple[str, str, float]]:
        """Each valid owned lesson's k owned neighbours, with pair deduplication and a floor.

        With ``lessons``, only the pairs of those lessons (the lessons just born, a task).
        """
        self._limit(instance, count)
        if not 0 <= floor <= 1:
            raise SetupError("lesson pair floor must be between zero and one")
        label = self.store.settings.lesson_label
        rows = self.store.read(
            f"MATCH (l:{label} {{instance:$instance,valid:true}}) "
            "WHERE l.passage_vector IS NOT NULL "
            "AND NOT coalesce(l.status,'') IN ['retired','merged'] "
            "AND ($lessons IS NULL OR l.lesson_id IN $lessons) "
            "RETURN l.lesson_id AS id,"
            "l.passage_vector AS vector ORDER BY l.lesson_id LIMIT $limit",
            instance=instance,
            lessons=lessons,
            limit=self.store.settings.max_items + 1,
        )
        if len(rows) > self.store.settings.max_items:
            raise SetupError("lesson pairing exceeds configured graph batch bound")
        found: dict[tuple[str, str], float] = {}
        for row in rows:
            near = self._neighbours(instance, row, count)
            for hit in near:
                if hit["score"] >= floor:
                    a, b = sorted((str(row["id"]), str(hit["id"])))
                    found[(a, b)] = max(found.get((a, b), 0.0), float(hit["score"]))
        return [(a, b, score) for (a, b), score in sorted(found.items())]

    def _neighbours(self, instance: str, row: dict[str, Any], count: int) -> list[dict[str, Any]]:
        label = self.store.settings.lesson_label
        return owned_nearest(
            lambda budget: self.store.read(
                owned_rows(
                    f"CYPHER 25 MATCH (l:{label}) "
                    f"SEARCH l IN (VECTOR INDEX {label.lower()}_passage FOR $vector LIMIT $budget) "
                    "SCORE AS score RETURN l.lesson_id AS id, score, "
                    "l.instance=$instance AND l.valid=true AND l.lesson_id<>$id "
                    "AND NOT coalesce(l.status,'') IN ['retired','merged'] AS mine"
                ),
                vector=row["vector"],
                budget=budget,
                keep=count,
                instance=instance,
                id=row["id"],
            ),
            count,
        )

    def _limit(self, instance: str, count: int) -> None:
        if (
            not instance
            or type(count) is not int
            or not 1 <= count <= self.store.settings.max_items
        ):
            raise SetupError("lesson search requires bounded count and assistant instance")
