"""Shared user-facing memory operations; substrate-specific code is not part of this core."""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import datetime
from typing import Any

from anamnema.briefing_builder import BriefBuilder
from anamnema.card_builder import CardBuilder
from anamnema.card_graph import CardGraph
from anamnema.card_growth import CardGrowth
from anamnema.card_policy import CardPolicy, card_policy
from anamnema.clean_cli import CleanServices
from anamnema.concept_linker import ConceptLinker
from anamnema.entity_link_writer import EntityLinkWriter
from anamnema.extraction_config import extraction_config
from anamnema.graph_corrections import correct, history
from anamnema.graph_reword import WEB_KIND, reword, reword_once
from anamnema.graph_store import GraphStore
from anamnema.images import ImagePolicy, ImageRecords
from anamnema.lesson_builder import LessonBuilder
from anamnema.lesson_graph import LessonGraph
from anamnema.lesson_merge import Merger
from anamnema.lesson_policy import LessonPolicy, lesson_policy
from anamnema.marked_capture import capture_policy
from anamnema.memory_models import (
    Correction,
    Facet,
    MemoryInputError,
    Outcome,
    RewordRequest,
)
from anamnema.memory_sources import SourceLookup
from anamnema.naming_builder import NamingBuilder
from anamnema.note_pictures import attach_pictures
from anamnema.notes_policy import notes_policy
from anamnema.receipts import Receipt
from anamnema.repeat_merge import RepeatMerger
from anamnema.retrieval import Retriever
from anamnema.search_services import CPUEncoder
from anamnema.setup_config import SetupError
from anamnema.source_policy import source_policy
from anamnema.speech_policy import speech_policy
from anamnema.transcript_jobs import TranscriptPolicies
from anamnema.web_store import web_store_policy


def mixed(asked: tuple[float, ...], around: tuple[float, ...], weight: float) -> tuple[float, ...]:
    """The question's vector weighed with its context's, normalized; ``weight`` is the context's."""
    joined = [(1 - weight) * a + weight * b for a, b in zip(asked, around, strict=True)]
    norm = math.sqrt(sum(x * x for x in joined)) or 1.0
    return tuple(x / norm for x in joined)


class MemoryEngine:
    """The same core serves CLI and authenticated HTTP, without changing ownership semantics."""

    def __init__(
        self,
        store: GraphStore,
        sources: SourceLookup,
        encoder: CPUEncoder,
        retriever: Retriever,
        cards: CardBuilder | None = None,
        card_settings: CardPolicy | None = None,
        lessons: LessonBuilder | None = None,
        lesson_settings: LessonPolicy | None = None,
        images: ImagePolicy | None = None,
        clean: CleanServices | None = None,
        naming: NamingBuilder | None = None,
        linker: ConceptLinker | None = None,
        entity_writer: EntityLinkWriter | None = None,
        merger: Merger | None = None,
        briefer: BriefBuilder | None = None,
        grower: Callable[[GraphStore, str], CardGrowth] | None = None,
        transcripts: TranscriptPolicies | None = None,
        repeats: RepeatMerger | None = None,
    ) -> None:
        if store.settings.dimensions != encoder.policy.dimensions:
            raise SetupError("graph and encoder dimensions differ")
        self.store, self.sources, self.encoder, self.retriever = store, sources, encoder, retriever
        self.cards = cards
        self.lessons = lessons
        # The merge judge a cleanup pass applies with, when this service has one.
        self.clean = clean
        # The naming builder ``name-notes --apply`` runs on, when this service has its model.
        self.naming = naming
        # The concept linker ``link-concepts`` judges with, when this service has its model.
        self.linker = linker
        # The entity linker ``link-entities`` judges with, when this service has its model.
        self.entity_writer = entity_writer
        # The lesson merge judge ``merge-lessons`` asks, when this service has its model.
        self.merger = merger
        # The briefing composer ``brief --apply`` asks, when this service has its judge.
        self.briefer = briefer
        # Card growth on the judge this service was given, for a capture that asks for it.
        self.grower = grower
        # The policies transcripts are read, marked, chunked and kept by on this service.
        self.transcripts = transcripts or TranscriptPolicies(
            capture_policy(),
            speech_policy(),
            notes_policy(),
            extraction_config(),
            source_policy(),
            web_store_policy(),
        )
        # The repeat merge a stored window's notes go through, when it is on.
        self.repeats = repeats
        self.lesson_settings = (
            lessons.writer.policy if lessons else lesson_settings or lesson_policy()
        )
        self.card_graph = cards.graph if cards else CardGraph(store, card_settings or card_policy())
        # Pictures come with notes only when the operator named their folder; without one a search
        # is exactly what it was.
        self.pictures = (
            ImageRecords(store, images, encoder) if images and images.root is not None else None
        )

    def search(
        self,
        instance: str,
        question: str,
        facets: tuple[Facet, ...] = (),
        at: datetime | None = None,
        page: int = 1,
        *,
        with_vector: bool = False,
        floor: float | None = None,
        context: str | None = None,
        context_weight: float = 0.0,
    ) -> dict[str, Any]:
        """Use the actual question, never a model-rewritten search query.

        ``with_vector`` adds the question's own vector, so the prompt hook can tell a new subject
        from the last one without an encoder of its own. A ``context`` (what a prompt quotes and
        the dialogue before it) joins the question's meaning with ``context_weight``; the words
        searched stay the question's own.
        """
        if not question.strip() or len(question) > self.retriever.settings.max_question_characters:
            raise MemoryInputError("question violates configured retrieval limit")
        if context and context.strip() and context_weight > 0:
            asked, around = self.encoder.encode([question, context], passage=False)
            vector = mixed(asked, around, context_weight)
        else:
            vector = self.encoder.encode([question], passage=False)[0]
        found = self.retriever.recall(instance, question, vector, facets, at, page, floor)
        if self.pictures is not None:
            found = attach_pictures(found, self.pictures, instance, question, page)
        return {**found, "query_vector": list(vector)} if with_vector else found

    def reword(
        self, instance: str, request: RewordRequest, receipt: Receipt | None = None
    ) -> dict[str, Any]:
        """New words for the assistant's own note, the old kept in ``text_history``; no check.

        With a receipt the note is judged inside the write transaction, so the same request id
        applies once and a duplicate answers with what the first one did.

        Raises:
            SetupError: When the note is a web note, already reads that way, or changed meanwhile.
        """
        note = self.store.note(instance, request.note)  # ownership, before the model call
        if receipt is not None:
            text = " ".join(request.text.split())
            asked = request.model_copy(update={"text": text})
            return reword_once(self.store, instance, asked, self.encoder.embed_note(text), receipt)
        if note.get("kind") == WEB_KIND:
            raise SetupError("a web note keeps a page's words; it is not reworded")
        before = str(note.get("text") or "")
        text = " ".join(request.text.split())
        if text == " ".join(before.split()):
            raise SetupError("the note already reads that way")
        asked = request.model_copy(update={"text": text})
        if not reword(self.store, instance, asked, before, self.encoder.embed_note(text)):
            raise SetupError("the note changed while it was reworded; read it again")
        return {"note": request.note, "reworded": True, "text": text, "was": before}

    def check(self, instance: str, check: Correction) -> dict[str, Any]:
        """Verify cited/replacement sources before mutation; never erase the archive."""
        for identities in (check.against, check.records):
            if identities:
                self.sources.records(instance, tuple(dict.fromkeys(identities)))
        previous = any(
            event["id"] == check.id for event in history(self.store, instance, check.note)
        )
        rewritten = None
        if not previous and check.outcome == Outcome.PARTLY:
            # Check ownership before the model call as well as inside the write transaction.
            self.store.note(instance, check.note)
            rewritten = self.encoder.embed_note(check.rewrite or "")
        applied = correct(self.store, instance, check, rewritten)
        result: dict[str, Any] = {"check": check.id, "note": check.note, "applied": applied}
        affected_lessons = LessonGraph(self.store).affected(instance, check.id)
        if self.lessons:
            result["lessons"] = self.lessons.refresh_for_check(instance, check.id)
        elif affected_lessons:
            result["lessons"] = [
                {
                    "lesson": identity,
                    "status": "pending",
                    "rebuild_pending": True,
                    "reason": "lesson model rebuilding is not configured",
                }
                for identity in affected_lessons
            ]
        if self.cards:
            result["cards"] = self.cards.refresh_for_check(instance, check.id)
        else:
            affected = self.card_graph.affected(instance, check.id)
            if affected:
                result["cards"] = [
                    {
                        "entity": name,
                        "status": "pending",
                        "rebuild_pending": True,
                        "reason": "no card model selected",
                    }
                    for name in affected
                ]
        return result
