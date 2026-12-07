"""A deleted project's decisions retired, and brought back.

A project is a group of kind ``project`` its notes belong to. Retiring it marks its active
decisions (``origin.json`` ``decision_kinds``) retired, so no hook brings them; a search still
names them. A note a reviewed lesson holds beside notes of another project was born there but
became general, and stays. Restoring brings back exactly the notes that project's retire took.
Every action is a dry run unless applied; nothing happens because a folder disappeared.
"""

from __future__ import annotations

from typing import Any

from neo4j import ManagedTransaction

from anamnema.graph_store import GraphStore, query

RETIRED = "retired"


class ProjectRetire:
    """Retire and restore one assistant's project decisions in the graph."""

    def __init__(self, store: GraphStore, decision_kinds: tuple[str, ...]) -> None:
        self.store, self.kinds = store, list(decision_kinds)
        s = store.settings
        self.note, self.group, self.lesson = s.note_label, s.group_label, s.lesson_label

    def plan(self, instance: str, project: str) -> dict[str, Any]:
        """The project's active decisions, and those that became general, with why."""
        rows = self.store.read(
            f"MATCH (n:{self.note} {{instance:$instance}})-[:IN_GROUP]->"
            f"(:{self.group} {{kind:'project', value:$project}}) "
            "WHERE n.kind IN $kinds AND coalesce(n.status,'active')='active' "
            "RETURN n.note_id AS id ORDER BY id",
            instance=instance,
            project=project,
            kinds=self.kinds,
        )
        decisions = [str(row["id"]) for row in rows]
        general = (
            self.store.read(
                f"MATCH (n:{self.note} {{instance:$instance}})-[:EPISODE_OF]->"
                f"(l:{self.lesson} {{instance:$instance}}) "
                "WHERE n.note_id IN $ids AND l.status='reviewed' "
                f"MATCH (o:{self.note} {{instance:$instance}})-[:EPISODE_OF]->(l) "
                f"MATCH (o)-[:IN_GROUP]->(g:{self.group} {{kind:'project'}}) "
                "WHERE g.value<>$project "
                "RETURN n.note_id AS id, l.lesson_id AS lesson, "
                "collect(DISTINCT g.value) AS elsewhere",
                instance=instance,
                ids=decisions,
                project=project,
            )
            if decisions
            else []
        )
        kept = {str(row["id"]) for row in general}
        return {
            "project": project,
            "decisions": len(decisions),
            "retiring": [note for note in decisions if note not in kept],
            "kept_general": [
                {"note": row["id"], "lesson": row["lesson"], "also_in": row["elsewhere"]}
                for row in general
            ],
        }

    def retire(self, instance: str, project: str, notes: list[str], reason: str) -> int:
        """Mark these active notes retired with their project."""

        def work(tx: ManagedTransaction) -> int:
            rows = query(
                tx,
                f"MATCH (n:{self.note} {{instance:$instance}}) "
                "WHERE n.note_id IN $notes AND coalesce(n.status,'active')='active' "
                f"SET n.status='{RETIRED}', n.retired_project=$project, n.retired_reason=$reason, "
                "n.retired_at=datetime() RETURN count(n) AS n",
                instance=instance,
                notes=notes,
                project=project,
                reason=reason,
            )
            return int(rows[0]["n"])

        return self.store.write(work)

    def restore(self, instance: str, project: str) -> int:
        """Make active again exactly the notes retired with this project."""

        def work(tx: ManagedTransaction) -> int:
            rows = query(
                tx,
                f"MATCH (n:{self.note} {{instance:$instance, status:'{RETIRED}', "
                "retired_project:$project}) SET n.status='active' "
                "REMOVE n.retired_project, n.retired_reason, n.retired_at RETURN count(n) AS n",
                instance=instance,
                project=project,
            )
            return int(rows[0]["n"])

        return self.store.write(work)
