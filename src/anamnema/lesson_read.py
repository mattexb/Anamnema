"""Current evidence, real-event admission and counterexample votes for owned lessons."""

from typing import Any

from anamnema.archive_models import digest
from anamnema.lesson_evidence import Episode, event_count, vote
from anamnema.lesson_gate import admitted, system_here
from anamnema.lesson_graph import LessonGraph
from anamnema.lesson_models import NOTE_CONTENT_FIELDS
from anamnema.lesson_policy import LessonPolicy


class LessonReader:
    """Keep audit evidence visible but prevent stale/wrong/deleted episodes from voting."""

    def __init__(self, graph: LessonGraph, policy: LessonPolicy) -> None:
        self.graph, self.policy = graph, policy

    def read(
        self, instance: str, identity: str, *, historical: bool = False, cwd: str | None = None
    ) -> dict[str, Any]:
        """Explicit reads retain lesson history; admission describes whether it may be delivered."""
        result = self.graph.get(instance, identity, current=not historical)
        evidence = result["episodes"]
        counters = result.get("against", [])
        store = self.graph.store
        identities = {item["note"] for item in [*evidence, *counters]}
        rows = store.read(
            "UNWIND $keys AS key "
            f"MATCH (n:{store.settings.note_label} {{id:key, instance:$instance}}) "
            "RETURN n.note_id AS id, n.text AS text, n.source_ids AS source_ids, "
            "n.status AS status, n.wrong_open AS wrong_open, "
            f"[(n)-[:IN_GROUP]->(g:{store.settings.group_label} {{kind:'project'}}) "
            "| g.value] AS projects",
            instance=instance,
            keys=[digest([instance, identity]) for identity in identities],
        )
        notes = {row["id"]: row for row in rows}
        episodes = [self._evidence(notes.get(item["note"]), item) for item in evidence]
        against = [self._evidence(notes.get(item["note"]), item) for item in counters]
        standing = [
            Episode(
                note=item["note"],
                lesson=identity,
                evidence=item["evidence"],
                event=item["event"],
                records=tuple(item["records"]),
                event_reason=item["event_reason"],
            )
            for item in episodes
            if not item["held_back"]
        ]
        counts = event_count(standing, identity, self.policy.evidence_types)
        voted = vote(
            {"id": identity, "episodes": episodes, "against": against}, self.policy.unbacked_prefix
        )
        projects = [
            project
            for item in episodes
            if not item["held_back"]
            for project in notes[item["note"]]["projects"] or [None]
        ]
        allowed = bool(result["valid"]) and result["status"] == "reviewed" and not voted["stopped"]
        allowed = allowed and admitted(
            counts,
            projects,
            system_here(cwd, self.policy.system_projects),
            self.policy.minimum_events,
            self.policy.word_kinds,
            self.policy.system_projects,
        )
        self.graph.assert_revision(instance, identity, result["revision"], current=not historical)
        return {
            **result,
            "episodes": episodes,
            "against": against,
            "events": counts,
            "vote": voted,
            "admitted": allowed,
        }

    @staticmethod
    def _evidence(note: dict[str, Any] | None, evidence: dict[str, Any]) -> dict[str, Any]:
        if note is None:
            return {**evidence, "held_back": True, "held_reason": "source note absent"}
        current = digest({field: note[field] for field in NOTE_CONTENT_FIELDS})
        stale = evidence.get("content_token") != current
        held = stale or note["wrong_open"] or note["status"] != "active"
        return {
            **evidence,
            "held_back": bool(held),
            "held_reason": "source changed or is not current eligible evidence" if held else "",
        }
