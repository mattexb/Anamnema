"""Source-backed lesson aggregation and correction rebuild through the shared public core."""

import json
import logging
from collections.abc import Callable
from typing import Any, cast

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
        page: list[tuple[str, int]] | None = None,
    ) -> dict[str, Any]:
        """The model's judgement of a batch, as JSON ready to commit; nothing is written. The
        judgement carries the revisions and source tokens it was made from, so the commit
        refuses it once a lesson or a source changed. With ``tokens``, the notes read for the
        judge must carry exactly those tokens, checked on that same read before the model runs.
        With ``page`` (lesson ids and the revisions a plan pinned), the notes meet exactly those
        lessons instead of the nearest found now.

        Raises:
            MemoryConflict: When a note read differs from its token in ``tokens``, or a lesson of
                ``page`` moved since the plan.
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
        if page is None:
            existing = self._candidates(instance, notes)
        else:
            existing = [self.graph.get(instance, key) for key, _ in page]
            if [int(item["revision"]) for item in existing] != [rev for _, rev in page]:
                raise MemoryConflict(
                    "a lesson changed since the build was planned; nothing applied"
                )
        judged = self._judged(instance, notes, existing)
        # Count refused placements only at commit, once for the complete batch of pages.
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
            "refused_tokens": {
                note["note"]: note["token"]
                for note in notes
                if not rejudge and note["note"] in judged.refused_notes
            },
            "problems": judged.problems,
            **self._proposal_report(judged),
            "held_back": held,
        }

    def _candidates(self, instance: str, notes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The lessons the policy offers these notes: the nearest ``candidates``, then those on a
        ruling's activities; nearest first. Not the whole store."""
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
        return list(existing.values())

    def plan(
        self,
        instance: str,
        identities: tuple[str, ...],
        *,
        rejudge: bool = False,
        tokens: dict[str, str] | None = None,
    ) -> list[list[tuple[str, int]]]:
        """The pages a build of these notes is judged in: the policy's candidate lessons with
        their revisions, cut so each page's prompt fits the budget. One empty page when no note
        is owed a judgement or no lesson is a candidate. With ``tokens``, the notes read for the
        plan must carry exactly those tokens.

        Raises:
            MemoryConflict: When a note read differs from its token in ``tokens``.
        """
        selected = identities if rejudge else self.graph.pending(instance, identities)
        if not selected:
            return [[]]
        notes, _ = self._inputs(instance, selected)
        if not notes:
            return [[]]
        if tokens is not None and any(tokens.get(n["note"]) != n["token"] for n in notes):
            raise MemoryConflict("a note changed while the build was planned; nothing applied")
        existing = self._candidates(instance, notes)
        live = [concept_of(row) for row in self.concepts.proposed(instance)]
        groups = self.writer.page_groups(notes, existing, live)
        return [
            [(str(existing[i]["lesson_id"]), int(existing[i]["revision"])) for i in group]
            for group in groups
        ]

    @staticmethod
    def owed_again(output: dict[str, Any], moved: int) -> dict[str, Any]:
        """A draft that decides nothing: every note it judged waits to be judged again, because
        ``moved`` planned lessons changed since the plan."""
        judgement: dict[str, Any] = output.get("judgement") or {}
        judged = {str(n) for n in cast(dict[str, str], judgement.get("source_tokens", {}))}
        owed = judged | {str(n) for n in output.get("judge_again", [])}
        return {
            **output,
            "judgement": None,
            "new": [],
            "unresolved": [],
            "judge_again": sorted(owed),
            "refused_tokens": {},
            "stale_lessons": moved,
        }

    @staticmethod
    def merge_pages(drafts: list[dict[str, Any]]) -> dict[str, Any]:
        """One draft from the drafts of every page of a planned build.

        Every candidate lesson has been shown by the time this runs, so the merged decision rests
        on all of them. A note goes into every existing lesson any page placed it in. A note no
        page placed in an existing lesson takes the first page's decision (its candidates are
        the nearest): the new lesson made there, kept only when none of its notes went into an
        existing lesson elsewhere, or unresolved. New lessons of later pages are dropped, so no
        two pages can each make one. A note of a dropped new lesson, or one any page left to
        judge again, waits to be judged again.
        """
        first = drafts[0]
        judged = [d["judgement"] for d in drafts if d.get("judgement")]

        def notes_of(write: dict[str, Any]) -> set[str]:
            return {str(e["note"]) for e in write["lesson"]["episodes"]}

        writes: list[dict[str, Any]] = [w for j in judged for w in j["lessons"]]
        existing = [w for w in writes if int(w["revision"]) > 0]
        attached = {note for w in existing for note in notes_of(w)}
        nearest: dict[str, Any] = first.get("judgement") or {}
        fresh: list[dict[str, Any]] = []
        dropped: set[str] = set()
        for write in cast(list[dict[str, Any]], nearest.get("lessons", [])):
            if int(write["revision"]) > 0:
                continue
            if notes_of(write) & attached:
                dropped |= notes_of(write) - attached
            else:
                fresh.append(write)
        placed = attached | {note for w in fresh for note in notes_of(w)}
        again = {str(n) for d in drafts for n in d.get("judge_again", [])} | dropped
        again -= placed
        unresolved = sorted(
            str(n)
            for n in cast(list[object], nearest.get("unresolved", []))
            if str(n) not in placed and str(n) not in again
        )
        tokens: dict[str, str] = {}
        for judgement in judged:
            tokens |= cast(dict[str, str], judgement["source_tokens"])
        decided = placed | set(unresolved)
        merged: dict[str, Any] = {
            "lessons": [*existing, *fresh],
            "unresolved": unresolved,
            "source_tokens": {n: t for n, t in tokens.items() if n in decided},
            "model": first["model"],
            "pending_only": bool(judged and judged[0].get("pending_only", False)),
        }
        return {
            **first,
            "judgement": merged if decided else None,
            "new": [w["lesson"]["id"] for w in fresh],
            "unresolved": unresolved,
            "judge_again": sorted(again),
            "refused_tokens": {
                note: token
                for draft in drafts
                for note, token in draft.get("refused_tokens", {}).items()
                if note in again and note not in dropped
            },
            "problems": [p for d in drafts for p in d.get("problems", [])],
            "pages": len(drafts),
        }

    def commit(
        self, instance: str, draft: dict[str, Any], graph: LessonGraph | None = None
    ) -> dict[str, Any]:
        """Write a drafted judgement in one transaction, refused when a lesson's revision or a
        source token moved since the draft; the report as the build or rebuild gives it.
        ``graph`` is this builder's graph bound to a transaction the caller holds."""
        target = graph or self.graph
        judgement = (
            LessonJudgement.model_validate_json(json.dumps(draft["judgement"]))
            if draft["judgement"] is not None
            else None
        )
        report = {
            k: v for k, v in draft.items() if k not in ("kind", "judgement", "refused_tokens")
        }
        written: list[dict[str, Any]] = []
        versions: list[int] = []
        if refused := draft.get("refused_tokens"):
            versions, stopped = target.write_with_refusals(
                instance, judgement, refused, draft["model"], self.writer.policy.refusal_limit
            )
            report["refused"] = stopped
            report["judge_again"] = [n for n in draft["judge_again"] if n not in stopped]
        elif judgement is not None:
            versions = target.write_judgement(instance, judgement)
        if judgement is not None:
            written = [
                {"lesson": item.lesson.id, "version": version}
                for item, version in zip(judgement.lessons, versions, strict=True)
            ]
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
                kept=item.kept,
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
