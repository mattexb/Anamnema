"""The store's part of the cleanup pass over stored notes (``note_clean``).

Ported from the source project (7b8d1c9, alignment feature 11, 2026-11-28): ``graph_clean.py`` and
``note_clean_settings.py``. A repeat stays the note it was: marking it writes five properties on
it and nothing else, so every check, link and source of it is still there, and clearing them
undoes the mark. Verdicts go where the store-time merge keeps its own (``decision_label``), so a
pair judged at store time is never judged again, and an undo is kept beside the verdict it
reverses. Each pass is one record (``clean_pass_label``) holding each topic group's size, which
is what "grew most" is counted from; the source project keeps these in two files.
"""

import json
import uuid
from importlib.resources import files
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field, ValidationError

from anamnema.archive_models import digest
from anamnema.briefing_select import BriefSelector
from anamnema.graph_search import GraphSearch
from anamnema.graph_store import GraphStore, MemoryDenied, query
from anamnema.merge_graph import MergeGraph
from anamnema.setup_config import SetupError, StrictModel

UNDONE = "undone"
NOTE_FIELDS = (
    "{.*, id:n.note_id, query_vector:null, passage_vector:null, subject_vector:null, "
    "checked_at:toString(n.checked_at), created_at:toString(n.created_at)}"
)


class CleanPolicy(StrictModel):
    """How much one pass may take. With no subject, it takes the ``top_subjects`` topic groups
    that grew most since the last pass; it compares at most ``max_notes`` notes, newest first, so
    its cost has a ceiling; a handwritten note is marked only when it says the older note's words
    exactly and they are at least ``copy_characters`` long."""

    top_subjects: Annotated[int, Field(gt=0)]
    max_notes: Annotated[int, Field(gt=0)]
    copy_characters: Annotated[int, Field(ge=0)]


def clean_policy(path: Path | None = None) -> CleanPolicy:
    """The packaged cleanup policy, or an explicit replacement."""
    try:
        raw = (
            path.read_text(encoding="utf-8")
            if path
            else files("anamnema").joinpath("config/clean.json").read_text(encoding="utf-8")
        )
        return CleanPolicy.model_validate_json(raw)
    except (OSError, UnicodeError, ValidationError) as exc:
        raise SetupError(f"invalid cleanup policy ({type(exc).__name__})") from exc


class CleanGraph:
    """One assistant's reads and writes for the cleanup pass."""

    def __init__(self, store: GraphStore, instance: str) -> None:
        self.store, self.instance = store, instance
        self.s = store.settings

    def passage_vectors(self, ids: list[str]) -> dict[str, list[float]]:
        """Each note here with its own passage vector; one without is left out."""
        rows = self.store.read(
            f"MATCH (n:{self.s.note_label} {{instance:$instance}}) "
            "WHERE n.note_id IN $ids AND n.passage_vector IS NOT NULL "
            "RETURN n.note_id AS id, n.passage_vector AS vector",
            instance=self.instance,
            ids=ids,
        )
        return {str(row["id"]): [float(x) for x in row["vector"]] for row in rows}

    def nearest(self, vector: list[float], count: int) -> list[tuple[str, float]]:
        """Note ids nearest the vector, best first, with their cosine."""
        return GraphSearch(self.store).meaning(self.instance, tuple(vector), count)

    def notes(self, ids: list[str]) -> dict[str, dict[str, Any]]:
        """Stored notes by id, without their vectors; a gone one is left out."""
        found: dict[str, dict[str, Any]] = {}
        for identity in ids:
            try:
                found[identity] = self.store.note(self.instance, identity)
            except MemoryDenied:
                continue
        return found

    def subject_notes(
        self, selectors: tuple[BriefSelector, ...], limit: int
    ) -> list[dict[str, Any]]:
        """The live notes a pass compares: those of the named groups, concepts and notes, newest
        first, at most ``limit``."""
        rows = self.store.read(
            f"CALL () {{ MATCH (n:{self.s.note_label} {{instance:$instance}})-[r:IN_GROUP]->"
            f"(g:{self.s.group_label} {{instance:$instance}}) WHERE g.id IN $groups "
            "AND coalesce(r.fit, '') <> 'incorrect' RETURN n UNION "
            f"MATCH (n:{self.s.note_label} {{instance:$instance}})-[:EPISODE_OF]->"
            f"(l:{self.s.lesson_label} {{instance:$instance}})-[:APPLIES_WHEN]->"
            f"(c:{self.s.concept_label} {{instance:$instance}}) WHERE c.name IN $concepts "
            f"RETURN n UNION MATCH (n:{self.s.note_label} {{instance:$instance}}) "
            "WHERE n.note_id IN $ids RETURN n } "
            "WITH DISTINCT n WHERE n.repeat_of IS NULL "
            f"RETURN n {NOTE_FIELDS} AS note ORDER BY n.said_at DESC, n.note_id LIMIT $limit",
            instance=self.instance,
            groups=[s.value for s in selectors if s.kind == "group"],
            concepts=[s.value for s in selectors if s.kind == "concept"],
            ids=[s.value for s in selectors if s.kind == "note"],
            limit=limit,
        )
        return [dict(row["note"]) for row in rows]

    def judged(self, ids: list[str]) -> set[frozenset[str]]:
        """The pairs among these notes that already hold a verdict (an undo included), whichever
        was the newer; a deferral is no verdict."""
        rows = self.store.read(
            f"MATCH (d:{self.s.decision_label} {{instance:$instance}}) "
            "WHERE d.new IN $ids AND d.old IN $ids AND d.verdict <> 'deferred' "
            "RETURN DISTINCT d.new AS new, d.old AS old",
            instance=self.instance,
            ids=ids,
        )
        return {frozenset({str(row["new"]), str(row["old"])}) for row in rows}

    def audit(self, rows: list[dict[str, Any]]) -> None:
        """Keep the verdicts beside the store-time merge's own."""
        MergeGraph(self.store).audit(self.instance, rows)

    def mark_repeats(self, rows: list[dict[str, Any]]) -> int:
        """Mark each note (``id``) as a repeat of an older one (``of``), with the verdict, the
        score and the model that judged it; the notes marked, this assistant's own only."""

        def work(tx: Any) -> list[dict[str, Any]]:
            return query(
                tx,
                f"UNWIND $rows AS row MATCH (n:{self.s.note_label} "
                "{note_id: row.id, instance: $instance}) "
                f"MATCH (o:{self.s.note_label} {{note_id: row.of, instance: $instance}}) "
                "SET n.repeat_of = row.of, n.repeat_verdict = row.verdict, "
                "n.repeat_score = row.score, n.repeat_judged_by = row.model, "
                "n.repeat_at = datetime() RETURN count(n) AS marked",
                rows=rows,
                instance=self.instance,
            )

        found = self.store.write(work)
        return int(found[0]["marked"]) if found else 0

    def clear_repeat(self, note: str, reason: str) -> str | None:
        """Undo the mark on one note, keeping the undo beside the verdict; the note it was a
        repeat of, or None when it had none."""

        def work(tx: Any) -> list[dict[str, Any]]:
            return query(
                tx,
                f"MATCH (n:{self.s.note_label} {{note_id: $note, instance: $instance}}) "
                "WHERE n.repeat_of IS NOT NULL WITH n, n.repeat_of AS was "
                "REMOVE n.repeat_of, n.repeat_verdict, n.repeat_score, n.repeat_judged_by, "
                "n.repeat_at RETURN was",
                note=note,
                instance=self.instance,
            )

        found = self.store.write(work)
        if not found:
            return None
        was = str(found[0]["was"])
        self.audit([{"new": note, "old": was, "verdict": UNDONE, "reason": reason, "by": "clean"}])
        return was

    def repeats(self) -> list[dict[str, Any]]:
        """Every note marked as a repeat, newest mark first."""
        rows = self.store.read(
            f"MATCH (n:{self.s.note_label} {{instance:$instance}}) WHERE n.repeat_of IS NOT NULL "
            "RETURN n.note_id AS id, n.repeat_of AS of, n.repeat_verdict AS verdict, "
            "toString(n.repeat_at) AS at, n.text AS text ORDER BY n.repeat_at DESC",
            instance=self.instance,
        )
        return [dict(row) for row in rows]

    def topic_sizes(self) -> dict[str, int]:
        """How many notes each topic group holds."""
        rows = self.store.read(
            f"MATCH (n:{self.s.note_label} {{instance:$instance}})-[:IN_GROUP]->"
            f"(g:{self.s.group_label} {{instance:$instance, kind:'topic'}}) "
            "RETURN g.id AS id, count(n) AS size",
            instance=self.instance,
        )
        return {str(row["id"]): int(row["size"]) for row in rows}

    def last_sizes(self) -> dict[str, int]:
        """Each topic group's size at the last pass; empty before the first."""
        rows = self.store.read(
            f"MATCH (p:{self.s.clean_pass_label} {{instance:$instance}}) "
            "RETURN p.sizes AS sizes ORDER BY p.at DESC LIMIT 1",
            instance=self.instance,
        )
        if not rows:
            return {}
        sizes = json.loads(str(rows[0]["sizes"]))
        return {str(group): int(size) for group, size in dict(sizes).items()}

    def record_pass(self, entry: dict[str, Any], sizes: dict[str, int]) -> None:
        """One record per pass, with the group sizes the next pass counts growth from."""
        identity = uuid.uuid4().hex

        def work(tx: Any) -> None:
            query(
                tx,
                f"CREATE (p:{self.s.clean_pass_label}) SET p.id=$id, p.instance=$instance, "
                "p.at=datetime(), p.payload=$payload, p.sizes=$sizes",
                id=digest([self.instance, identity]),
                instance=self.instance,
                payload=json.dumps(entry, ensure_ascii=False, sort_keys=True),
                sizes=json.dumps(sizes, sort_keys=True),
            )

        self.store.write(work)
