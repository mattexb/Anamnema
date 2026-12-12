"""Source-backed lesson aggregation and correction rebuild through the shared public core."""

import json
import logging
from collections.abc import Callable
from typing import Any

from anamnema.concept_store import ConceptStore
from anamnema.concepts import concept_of
from anamnema.graph_store import MemoryConflict, MemoryDenied
from anamnema.lesson_graph import LessonGraph
from anamnema.lesson_models import LessonDocument, LessonJudgement, LessonWrite, lesson_text
from anamnema.lesson_roads import LessonRoads
from anamnema.lesson_search import LessonSearch, nearest_lessons
from anamnema.lesson_writer import JudgedLesson, Judgement, LessonWriter
from anamnema.memory_sources import SourceLookup
from anamnema.search_services import CPUEncoder
from anamnema.setup_config import SetupError

LOGGER = logging.getLogger(__name__)


class LessonBuilder:
    """Model failures leave pending derivation; a correction is never voted twice to retry it."""

    def __init__(
        self,
        graph: LessonGraph,
        writer: LessonWriter,
        encoder: CPUEncoder,
        sources: SourceLookup,
        birth: Callable[[str, dict[str, int]], dict[str, Any]] | None = None,
    ) -> None:
        self.graph, self.writer, self.encoder, self.sources = graph, writer, encoder, sources
        # Merges the lessons just born with their twins.
        self.birth = birth
        if (
            max(
                writer.policy.batch,
                writer.policy.candidates
                + writer.policy.concept_all_up_to
                + writer.policy.concept_candidates,
                writer.policy.max_lessons,
            )
            > graph.store.settings.max_items
        ):
            raise SetupError("lesson policy counts exceed configured graph batch bounds")
        self.search = LessonSearch(graph.store)
        self.roads = LessonRoads(graph.store)
        self.concepts = ConceptStore(graph.store)

    def build(
        self, instance: str, identities: tuple[str, ...], *, rejudge: bool = False
    ) -> dict[str, Any]:
        """Aggregate a bounded explicit batch next to owned current semantic candidates."""
        draft = self.draft_build(instance, identities, rejudge=rejudge)
        result = self.commit(instance, draft)
        new = set(draft["new"])
        born = {w["lesson"]: int(w["version"]) for w in result["lessons"] if w["lesson"] in new}
        # The birth merge of the lessons just made; one that cannot run never stops the build.
        if self.birth is None or not born:
            return result
        try:
            return {"born_with_twins": self.birth(instance, born), **result}
        except (SetupError, MemoryDenied) as error:
            return {"born_with_twins": {"error": str(error)}, **result}

    def draft_build(
        self,
        instance: str,
        identities: tuple[str, ...],
        *,
        rejudge: bool = False,
        tokens: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """The model's judgement of a batch, as JSON ready to commit; nothing is written. The
        judgement carries the revisions and source tokens it was made from, so the commit
        refuses it once a lesson or a source changed. With ``tokens``, the notes read for the
        judge must carry exactly those tokens, checked on that same read before the model runs.

        Raises:
            MemoryConflict: When a note read differs from its token in ``tokens``.
        """
        if type(rejudge) is not bool:
            raise SetupError("lesson rejudge must be a boolean")
        selected = identities if rejudge else self.graph.pending(instance, identities)
        already = [identity for identity in identities if identity not in selected]
        report: dict[str, Any] = {
            "kind": "build",
            "judgement": None,
            "new": [],
            "unresolved": [],
            "held_back": [],
            "already_judged": already,
            "model": self.writer.identity,
        }
        if not selected:
            return report
        notes, held = self._inputs(instance, selected)
        if not notes:
            raise SetupError("lesson batch has no eligible evidence; nothing generated")
        if tokens is not None and any(tokens.get(n["note"]) != n["token"] for n in notes):
            raise MemoryConflict("a note changed since the build was asked; nothing applied")
        count = self.writer.policy.candidates
        vectors = self.encoder.encode([note["text"] for note in notes], passage=False)
        ranked = [self.search.candidates(instance, vector, count) for vector in vectors]
        existing = {key: self.graph.get(instance, key) for key in nearest_lessons(ranked, count)}
        on_activity, left_out = self._on_activity(instance, notes)
        for key in on_activity:
            if key not in existing:
                existing[key] = self.graph.get(instance, key)
        if left_out:
            LOGGER.info("lessons on a ruling's broad activities left out: %d", left_out)
        judged = self._judged(instance, notes, list(existing.values()))
        # A note whose lesson was refused stays pending, to be judged again next time.
        waiting = set(judged.retry)
        settled = [note for note in notes if str(note["note"]) not in waiting]
        if settled:
            judgement = self._judgement(judged.lessons, settled, pending_only=not rejudge)
            report["judgement"] = judgement.model_dump(mode="json")
        return {
            **report,
            "new": [item.id for item in judged.lessons if item.revision == 0],
            "unresolved": judged.unresolved,
            "judge_again": judged.retry,
            "problems": judged.problems,
            **self._proposal_report(judged),
            "held_back": held,
        }

    def commit(
        self, instance: str, draft: dict[str, Any], graph: LessonGraph | None = None
    ) -> dict[str, Any]:
        """Write a drafted judgement in one transaction, refused when a lesson's revision or a
        source token moved since the draft; the report as the build or rebuild gives it.
        ``graph`` is this builder's graph bound to a transaction the caller holds."""
        written: list[dict[str, Any]] = []
        if draft["judgement"] is not None:
            judgement = LessonJudgement.model_validate_json(json.dumps(draft["judgement"]))
            versions = (graph or self.graph).write_judgement(instance, judgement)
            written = [
                {"lesson": item.lesson.id, "version": version}
                for item, version in zip(judgement.lessons, versions, strict=True)
            ]
        report = {k: v for k, v in draft.items() if k not in ("kind", "judgement")}
        if draft["kind"] == "rebuild":
            return {**report, "status": "success", "written": written}
        return {**report, "status": "success", "lessons": written}

    def rebuild(
        self,
        instance: str,
        identity: str,
        draft: dict[str, Any] | None = None,
        graph: LessonGraph | None = None,
    ) -> dict[str, Any]:
        """Regenerate the named lesson from current owned evidence, not old generated text;
        with ``draft``, commit that one, made earlier, through ``graph`` when given."""
        if draft is None:
            draft = self.draft_rebuild(instance, identity)
        return self.commit(instance, draft, graph)

    def draft_rebuild(
        self, instance: str, identity: str, revision: int | None = None
    ) -> dict[str, Any]:
        """The model's new version of one lesson, as JSON ready to commit; nothing is written.
        With ``revision``, the lesson read for the judge must be at it, checked on that same
        read before the model runs.

        Raises:
            MemoryConflict: When the lesson read is not at ``revision``.
        """
        old = self.graph.get(instance, identity, current=False)
        if revision is not None and int(old["revision"]) != revision:
            raise MemoryConflict("the lesson changed since the rebuild was asked; nothing applied")
        identities = tuple(item["note"] for item in old["episodes"])
        notes, held = self._inputs(instance, identities, retained=True)
        if not notes:
            raise SetupError("lesson rebuild has no eligible evidence; rebuild remains pending")
        judged = self._judged(instance, notes, [old])
        proposed, unresolved = judged.lessons, judged.unresolved
        target = [item for item in proposed if item.id == identity]
        if len(target) != 1:
            raise SetupError("lesson rebuild did not address its existing target; remains pending")
        # A split needs a separately reviewed migration, never an orphan side effect of a check.
        if len(proposed) != 1:
            raise SetupError(
                "lesson rebuild proposed additional lessons; explicit aggregation required"
            )
        return {
            "kind": "rebuild",
            "judgement": self._judgement(target, notes).model_dump(mode="json"),
            "new": [],
            "lesson": identity,
            "unresolved": unresolved,
            **self._proposal_report(judged),
            "held_back": held,
            "model": self.writer.identity,
        }

    def _judged(
        self, instance: str, notes: list[dict[str, Any]], existing: list[dict[str, Any]]
    ) -> Judgement:
        """The writer's answer with the live proposals offered; it proposes none itself (only the
        concept linker does)."""
        live = [concept_of(row) for row in self.concepts.proposed(instance)]
        return self.writer.judged(instance, notes, existing, live, self.concepts.closed(instance))

    @staticmethod
    def _proposal_report(judged: Judgement) -> dict[str, Any]:
        return {
            "rejected_concepts": judged.rejected,
        }

    def _note_source(self, instance: str, identity: str) -> dict[str, Any]:
        """The note's token with its bounded, verified source rows around the cited ones."""
        policy = self.writer.policy
        token = self.graph.sources(instance, (identity,))[0]
        stored = self.graph.store.note(instance, identity)
        opened = self.sources.open_note(self.graph.store, instance, identity)
        context = opened.get("context")
        if not isinstance(context, dict) or context.get("status") == "unavailable":
            raise SetupError("lesson generation requires verified attributed source context")
        raw_rows = opened.get("rows")
        if not isinstance(raw_rows, list) or not raw_rows:
            raise SetupError("lesson source context contains no attributed dialogue")
        if any(not isinstance(row, dict) for row in raw_rows):
            raise SetupError("lesson source context contains an invalid dialogue row")
        rows = [row for row in raw_rows if isinstance(row, dict)]
        positions = [i for i, row in enumerate(rows) if row.get("cited") is True]
        if not positions:
            raise SetupError("lesson context has no attributable cited dialogue")
        chosen = sorted(
            sorted(
                range(len(rows)),
                key=lambda i, positions=positions: (
                    i not in positions,
                    min(abs(i - anchor) for anchor in positions),
                    i,
                ),
            )[: policy.source_rows]
        )
        bounded = [
            {**rows[i], "text": str(rows[i]["text"])[: policy.row_characters]} for i in chosen
        ]
        return {
            **token,
            # The judge reads what a note is, who wrote it and when, beside where it was said.
            "kind": stored.get("kind"),
            "author": "handwritten" if stored.get("capture_origin") else "extracted",
            "said_at": stored.get("said_at"),
            "project": self._project(instance, identity),
            "source": {
                "rows": bounded,
                "context": context,
                "generation_clipped": len(rows) > policy.source_rows
                or any(
                    len(str(row.get("text", ""))) > policy.row_characters
                    for row in (rows[i] for i in chosen)
                ),
            },
        }

    def _project(self, instance: str, identity: str) -> str | None:
        """The project group the note belongs to, if any."""
        s = self.graph.store.settings
        rows = self.graph.store.read(
            f"MATCH (n:{s.note_label} {{instance:$instance, note_id:$note}}) "
            f"MATCH (n)-[:IN_GROUP]->(g:{s.group_label} {{kind:'project'}}) "
            "RETURN g.value AS project ORDER BY g.value LIMIT 1",
            instance=instance,
            note=identity,
        )
        return str(rows[0]["project"]) if rows else None

    def _on_activity(self, instance: str, notes: list[dict[str, Any]]) -> tuple[list[str], int]:
        """The lessons sharing an activity with the batch's rulings, beyond the nearest.

        A ruling meets every lesson on its activity, so a rule the owner changed puts each lesson
        it contradicts in conflict (a changed rule on chaining shell
        commands had met one of its three lessons).
        """
        policy = self.writer.policy
        if policy.concept_candidates == 0:
            return [], 0
        rulings = [
            str(note["note"])
            for note in notes
            if self.graph.store.note(instance, str(note["note"])).get("kind") in policy.ruling_kinds
        ]
        return self.roads.on_activity(
            instance, rulings, policy.concept_all_up_to, policy.concept_candidates
        )

    def _inputs(
        self, instance: str, identities: tuple[str, ...], *, retained: bool = False
    ) -> tuple[list[dict[str, Any]], list[str]]:
        policy = self.writer.policy
        if (
            not identities
            or len(set(identities)) != len(identities)
            or len(identities) > policy.batch
        ):
            raise SetupError("lesson input note count exceeds policy or repeats an identity")
        notes: list[dict[str, Any]] = []
        held: list[str] = []
        for identity in identities:
            try:
                note = self.graph.store.note(instance, identity)
            except MemoryDenied:
                if not retained:
                    raise
                LOGGER.warning("retained lesson evidence is absent; held back from rebuild")
                held.append(identity)
                continue
            if note["wrong_open"] or note["status"] != "active":
                held.append(identity)
                continue
            notes.append(self._note_source(instance, identity))
        return notes, held

    def _judgement(
        self,
        proposed: list[JudgedLesson],
        notes: list[dict[str, Any]],
        *,
        pending_only: bool = False,
    ) -> LessonJudgement:
        texts = [
            lesson_text(item.content.statement, item.content.mechanism, item.content.routes)
            for item in proposed
        ]
        vectors: tuple[tuple[float, ...], ...] = (
            self.encoder.encode(texts, passage=True) if texts else ()
        )
        tokens = {note["note"]: note["token"] for note in notes}
        documents = [
            LessonDocument(
                **item.content.model_dump(),
                id=item.id,
                model=self.writer.identity,
                embedding=vector,
                episodes=item.episodes,
            )
            for item, vector in zip(proposed, vectors, strict=True)
        ]
        placed = {episode.note for item in proposed for episode in item.episodes}
        return LessonJudgement(
            lessons=tuple(
                LessonWrite(lesson=document, revision=item.revision)
                for item, document in zip(proposed, documents, strict=True)
            ),
            unresolved=tuple(sorted(set(tokens) - placed)),
            source_tokens=tokens,
            model=self.writer.identity,
            pending_only=pending_only,
        )

    def refresh_for_check(self, instance: str, check: str) -> list[dict[str, Any]]:
        """Replayed corrections retry only pending derivation, with no extra correction vote."""
        results: list[dict[str, Any]] = []
        for identity in self.graph.affected(instance, check):
            state = self.graph.get(instance, identity, current=False)
            if state["valid"]:
                results.append({"lesson": identity, "status": "success", "rebuilt": False})
                continue
            try:
                results.append(self.rebuild(instance, identity))
            except SetupError as exc:
                LOGGER.warning("lesson rebuild pending after correction: %s", exc)
                results.append(
                    {
                        "lesson": identity,
                        "status": "failed",
                        "rebuild_pending": True,
                        "reason": str(exc),
                    }
                )
        return results
