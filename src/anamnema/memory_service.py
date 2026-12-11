"""Authenticated HTTP facade over the same core used by the command line."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any

from fastapi import FastAPI
from pydantic import Field, JsonValue

from anamnema.action_lessons import ActionLessons
from anamnema.card_operations import CardRequest, EntityRequest, card_operation, entity_operation
from anamnema.concept_store import ConceptStore
from anamnema.concepts import UNCONFIRMED
from anamnema.condition_judge import ConditionCheck
from anamnema.entity_link_graph import EntityLinkGraph
from anamnema.entity_link_policy import entity_link_policy
from anamnema.entity_questions import EntityQuestions
from anamnema.graph_corrections import history
from anamnema.graph_store import GraphStore, MemoryDenied
from anamnema.lesson_graph import LessonGraph
from anamnema.lesson_operations import LessonRequest, lesson_operation
from anamnema.lesson_roads import LessonRoads
from anamnema.manual_once import Manual, RememberCommand, remember_command
from anamnema.memory_engine import MemoryEngine
from anamnema.memory_models import Correction, Facet
from anamnema.mention_cards import CardWindow, mention_cards
from anamnema.merge_graph import MergeGraph
from anamnema.service_config import ServiceSettings
from anamnema.service_http import JsonService
from anamnema.service_protocol import (
    CHECK_SERVER_MODEL,
    CONCEPT_REVIEW,
    REMEMBER_ONCE,
    REWORD_ONCE,
    UNMERGE_ONCE,
)
from anamnema.setup_config import Nonempty, StrictModel
from anamnema.speech_policy import SpeechPolicy, speech_policy
from anamnema.start_items import StartRequest, start_items
from anamnema.typed_commands import (
    ConceptRequest,
    RewordCommand,
    UnmergeCommand,
    check_command,
    concept_command,
    reword_command,
    unmerge_command,
)
from anamnema.usefulness import record_use, usefulness_policy


class SearchRequest(StrictModel):
    """One bounded on-demand search; assistant identity comes from the bearer."""

    question: Nonempty
    facets: tuple[Facet, ...] = ()
    at: datetime | None = None
    page: Annotated[int, Field(gt=0)] = 1
    with_vector: bool = False
    # A hook's own floor: raises the configured similarity floor, never lowers it.
    min_similarity: Annotated[float, Field(gt=0, le=1)] | None = None
    # What a prompt quotes and the dialogue before it, weighed into the question's meaning.
    context: Annotated[str, Field(max_length=24000)] | None = None
    context_weight: Annotated[float, Field(ge=0, lt=1)] = 0.0


class EmbedRequest(StrictModel):
    """Questions to compare by meaning: a held briefing's subject against the session's (the
    carry-over after a compaction); never notes, never stored."""

    texts: tuple[Nonempty, ...] = Field(min_length=1, max_length=64)


class UsefulnessRequest(StrictModel):
    """One message's prompt notes and its final answer, judged at the turn end."""

    answer: Annotated[str, Field(max_length=200_000)]
    notes: tuple[Nonempty, ...] = Field(max_length=64)
    first: bool = True


class NotesBatchRequest(StrictModel):
    """Several owned notes in one call: the turn review reads its notes at once (one
    call per note met the shared rate limit and the Stop timeout)."""

    notes: tuple[Nonempty, ...] = Field(min_length=1, max_length=64)


def notes_batch(store: GraphStore, instance: str, request: NotesBatchRequest) -> dict[str, Any]:
    """The owned notes found, vectors excluded, and the ids absent or another assistant's."""
    found: list[dict[str, Any]] = []
    absent: list[str] = []
    for identity in dict.fromkeys(request.notes):
        try:
            found.append(store.note(instance, identity))
        except MemoryDenied:
            absent.append(identity)
    return {"notes": found, "absent": absent}


class NoteRequest(StrictModel):
    """An id is always resolved inside the authenticated assistant's namespace."""

    note: Nonempty


class SourceRequest(StrictModel):
    """Compact context is the default; raw originals require an explicit request."""

    note: Nonempty
    raw: bool = False


class AdviceRequest(StrictModel):
    """One action about to run; its lessons are chosen by fit, never by a fixed count."""

    action: Nonempty
    cwd: str | None = None
    # The tool and its input as the hook received them: the concept road and the match rules
    # read what really runs, not the action's flattened text.
    tool: Nonempty | None = None
    tool_input: dict[str, JsonValue] | None = None
    # The session's say on the concept road: a target already met in this context window brings no
    # concept lessons, and a concept whose budget is spent is passed over.
    new_target: bool = True
    spent: tuple[Nonempty, ...] = Field(default=(), max_length=256)
    # The action is a tool's failure: its lessons come by the activities its words name, past
    # the ones in ``spent``, which the session has already met.
    failure: bool = False


def _advice(lessons: ActionLessons, instance: str, body: AdviceRequest) -> dict[str, Any]:
    """Lessons for an action about to run, or for a tool's failure by what it names."""
    if body.failure:
        return lessons.named(instance, body.action, body.cwd, frozenset(body.spent))
    return lessons.fitting(
        instance,
        body.action,
        body.cwd,
        body.tool,
        body.tool_input,
        (body.new_target, frozenset(body.spent)),
    )


class MentionsRequest(StrictModel):
    """One message or action's words and what its context window already brought and asked."""

    text: Annotated[str, Field(max_length=20000)]
    brought: tuple[Nonempty, ...] = Field(default=(), max_length=512)
    asked: tuple[Nonempty, ...] = Field(default=(), max_length=512)
    # None: no limit (a name the owner writes); a number: the assistant's own action's room.
    room: Annotated[int, Field(ge=0)] | None = None


def mentions(engine: MemoryEngine, instance: str, request: MentionsRequest) -> dict[str, Any]:
    """The cards the text's first mentions bring, and the window's lists after them."""
    policy = entity_link_policy()
    links = EntityLinkGraph(engine.store, policy)
    window = CardWindow(list(request.brought), list(request.asked), request.room)
    context = mention_cards(
        request.text,
        lambda: [entity.model_dump() for entity in links.roster(instance)],
        lambda name: engine.card_graph.mention_card(instance, name),
        window,
        frozenset(policy.uncarded_types),
    )
    return {"context": context, "brought": window.brought, "asked": window.asked}


class QuestionsRequest(StrictModel):
    """At most this many of each kind of open entity question."""

    limit: Annotated[int, Field(gt=0, le=200)] = 20


class ConceptsRequest(StrictModel):
    """The memory's live proposed concepts, for the turn-end review page."""

    unconfirmed_only: bool = True


class UnmergeRequest(StrictModel):
    """A source-backed occurrence repair needs an accountable explicit reason."""

    note: Nonempty
    reason: Nonempty


def create_memory_app(
    engine: MemoryEngine,
    settings: ServiceSettings,
    tokens: dict[str, str],
    check: ConditionCheck | None = None,
    speech: SpeechPolicy | None = None,
) -> FastAPI:
    """No anonymous route and no trust in proxy-provided identity headers.

    ``check`` is the condition check for the advice route; one for the life of the service,
    so its worker stays warm between actions. ``speech`` holds the rules a handwritten entry
    is screened with for secrets; the packaged rules when none is given.
    """
    service = JsonService(settings, tokens, "Anamnema memory")

    def search(instance: str, request: SearchRequest) -> dict[str, Any]:
        return engine.search(
            instance,
            request.question,
            request.facets,
            request.at,
            request.page,
            with_vector=request.with_vector,
            floor=request.min_similarity,
            context=request.context,
            context_weight=request.context_weight,
        )

    service.post(settings.search_path, SearchRequest, search, "Search this assistant's notes.")
    service.post(
        settings.note_path,
        NoteRequest,
        lambda instance, body: engine.store.note(instance, body.note),
        "Read a note, excluding vectors.",
    )
    service.post(
        settings.notes_batch_path,
        NotesBatchRequest,
        lambda instance, body: notes_batch(engine.store, instance, body),
        "Read several owned notes at once, excluding vectors; absent ids are listed.",
    )
    service.post(
        settings.source_path,
        SourceRequest,
        lambda instance, body: engine.sources.open_note(
            engine.store, instance, body.note, body.raw
        ),
        "Open the exact original conversation records cited by a note.",
    )
    service.post(
        settings.correction_path,
        Correction,
        engine.check,
        "Record a source-backed check exactly once; explicit deletion retains its history.",
    )
    service.post(
        settings.history_path,
        NoteRequest,
        lambda instance, body: {"checks": history(engine.store, instance, body.note)},
        "Read this assistant's correction history, including deleted notes.",
    )
    service.post(
        settings.entity_path,
        EntityRequest,
        lambda instance, body: entity_operation(engine.card_graph, instance, body),
        "Inspect or explicitly decide owned entity state, retaining reasons.",
    )
    service.post(
        settings.card_path,
        CardRequest,
        lambda instance, body: card_operation(engine.card_graph, engine.cards, instance, body),
        "Read current source-backed statements or explicitly request their rebuild.",
    )
    service.post(
        settings.unmerge_path,
        UnmergeRequest,
        lambda instance, body: MergeGraph(engine.store).unmerge(instance, body.note, body.reason),
        "Restore an owned occurrence as a note, preserving the decision trace.",
    )
    service.post(
        settings.lesson_path,
        LessonRequest,
        lambda instance, body: lesson_operation(
            LessonGraph(engine.store),
            engine.lessons,
            instance,
            body,
            engine.lesson_settings,
            engine.sources,
        ),
        "Read an owned lesson or explicitly generate/rebuild with verified source evidence.",
    )
    service.post(
        settings.advice_path,
        AdviceRequest,
        lambda instance, body: _advice(
            ActionLessons(engine.store, engine.encoder, engine.lesson_settings, check=check),
            instance,
            body,
        ),
        "Every admitted owned lesson whose route condition holds for an action, nearest first.",
    )
    service.post(
        settings.concepts_path,
        ConceptsRequest,
        lambda instance, body: {
            "concepts": [
                c
                for c in ConceptStore(engine.store).proposed(instance)
                if not body.unconfirmed_only or c.get("status") == UNCONFIRMED
            ]
        },
        "The memory's live proposed concepts with their recognition and last firing.",
    )
    service.post(
        settings.mentions_path,
        MentionsRequest,
        lambda instance, body: mentions(engine, instance, body),
        "The cards of entities first named in a message or action of this context window.",
    )
    service.post(
        settings.usefulness_path,
        UsefulnessRequest,
        lambda instance, body: record_use(
            engine.store,
            engine.encoder,
            instance,
            (body.answer, list(body.notes), body.first),
            usefulness_policy(),
        ),
        "Count whether one message's prompt notes were used by its answer, once per message.",
    )
    service.post(
        settings.embed_path,
        EmbedRequest,
        lambda _instance, body: {
            "vectors": [list(v) for v in engine.encoder.encode(list(body.texts), passage=False)]
        },
        "Question vectors, so a hook compares subjects by meaning without an encoder of its own.",
    )
    service.post(
        settings.entity_questions_path,
        QuestionsRequest,
        lambda instance, body: EntityQuestions(engine.store).questions(instance, body.limit),
        "Open entity ambiguities, proposed entities and unsettled card moves.",
    )
    service.post(
        settings.lesson_conflicts_path,
        QuestionsRequest,
        lambda instance, body: {
            "conflicts": LessonRoads(engine.store).conflicts(instance, body.limit)
        },
        "Lessons in conflict, held back until the review stop settles them.",
    )
    service.post(
        settings.start_path,
        StartRequest,
        lambda instance, body: start_items(engine.store, instance, body),
        "A session start's open items in its project, and the advice notes no lesson holds.",
    )
    service.post(
        settings.concept_command_path,
        ConceptRequest,
        lambda instance, body, delivery: concept_command(engine.store, instance, body, delivery),
        "The concept command: read proposals, or apply one review decision at most once.",
        CONCEPT_REVIEW,
    )
    service.post(
        settings.unmerge_command_path,
        UnmergeCommand,
        lambda instance, body, delivery: unmerge_command(engine.store, instance, body, delivery),
        "Restore a merged occurrence as its own note, at most once per request id.",
        UNMERGE_ONCE,
    )
    service.post(
        settings.check_command_path,
        Correction,
        lambda instance, body, delivery: check_command(engine, instance, body, delivery),
        "Apply one check with this service's own models; a check id applies once.",
        CHECK_SERVER_MODEL,
    )
    service.post(
        settings.reword_command_path,
        RewordCommand,
        lambda instance, body, delivery: reword_command(engine, instance, body, delivery),
        "New words for one of the assistant's notes, at most once per request id.",
        REWORD_ONCE,
    )
    rules = speech or speech_policy()
    service.post(
        settings.remember_command_path,
        RememberCommand,
        lambda instance, body, delivery: remember_command(
            Manual(engine.store, engine.sources, engine.encoder, rules), instance, body, delivery
        ),
        "Archive and store one handwritten entry at most once; a finish completes an accepted one.",
        REMEMBER_ONCE,
    )
    return service.app
