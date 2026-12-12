"""Authenticated HTTP facade over the same core used by the command line."""

from __future__ import annotations

import argparse
from datetime import datetime
from typing import Annotated, Any, Self

from fastapi import FastAPI
from pydantic import Field, JsonValue, model_validator

from anamnema.action_lessons import ActionLessons
from anamnema.briefing_select import brief_selector, select_briefing
from anamnema.capture_archive import (
    CaptureFailureCommand,
    MongoCaptureFailures,
    capture_archive_policy,
    capture_failure_command,
)
from anamnema.card_operations import CardRequest, EntityRequest, card_operation, entity_operation
from anamnema.concept_store import ConceptStore
from anamnema.concepts import UNCONFIRMED
from anamnema.condition_judge import ConditionCheck
from anamnema.entity_link_graph import EntityLinkGraph
from anamnema.entity_link_policy import entity_link_policy
from anamnema.entity_questions import EntityQuestions
from anamnema.fit_cli import run_fit, run_rating
from anamnema.graph_commands import (
    AuditCommand,
    CleanCommand,
    FitCommand,
    IdentityCommand,
    ImageCommand,
    LessonWriteCommand,
    LoopCommand,
    ProjectCommand,
    RatingCommand,
    StoppedCommand,
    audit_command,
    card_command,
    clean_command,
    entity_command,
    identity_command,
    image_command,
    lesson_write_command,
    loop_command,
    once,
    project_command,
)
from anamnema.graph_corrections import history
from anamnema.graph_store import GraphStore, MemoryDenied
from anamnema.images import ImageRecords
from anamnema.lesson_cli import lessons_stopped
from anamnema.lesson_graph import LessonGraph
from anamnema.lesson_operations import LessonRequest, lesson_operation
from anamnema.lesson_roads import LessonRoads
from anamnema.manual_once import Manual, RememberCommand, remember_command
from anamnema.memory_engine import MemoryEngine
from anamnema.memory_models import Correction, Facet, MemoryInputError
from anamnema.mention_cards import CardWindow, mention_cards
from anamnema.merge_graph import MergeGraph
from anamnema.model_jobs import (
    BriefCommand,
    BriefStoredCommand,
    CardBuildCommand,
    CleanApplyCommand,
    LessonBuildCommand,
    LinkConceptsCommand,
    LinkEntitiesCommand,
    MergeLessonsCommand,
    NamingCommand,
    brief_job,
    brief_stored,
    card_job,
    clean_job,
    lesson_job,
    link_concepts_command,
    link_entities_command,
    merge_lessons_command,
    model_command,
    naming_job,
    need_model,
)
from anamnema.picture_transfer import (
    DownloadCommand,
    UploadCommand,
    Uploads,
    chunk_bytes,
    download,
)
from anamnema.service_config import ServiceSettings
from anamnema.service_http import JsonService
from anamnema.service_protocol import (
    CHECK_SERVER_MODEL,
    CONCEPT_REVIEW,
    GRAPH_COMMANDS,
    MODEL_JOBS,
    PICTURE_BYTES,
    REMEMBER_ONCE,
    REWORD_ONCE,
    UNMERGE_ONCE,
)
from anamnema.setup_config import Nonempty, SetupError, StrictModel
from anamnema.snapshot_archive import (
    MongoSnapshots,
    SnapshotCommand,
    SnapshotPairCommand,
    snapshot_archive_policy,
    snapshot_command,
)
from anamnema.snapshot_pairing import SnapshotPairing
from anamnema.speech_policy import SpeechPolicy, speech_policy
from anamnema.start_items import StartRequest, start_items
from anamnema.subject_log import subject_policy
from anamnema.subjects import resolve
from anamnema.transcript_jobs import (
    ArchiveCompleteCommand,
    ArchiveRecordsCommand,
    CaptureCommand,
    CaptureGrowthCommand,
    ChunkCommand,
    ChunkReadCommand,
    ManifestPartCommand,
    StoreWindowCommand,
    WindowReach,
    archive_complete_command,
    archive_records_command,
    capture_command,
    capture_growth_command,
    chunk_read,
    extraction_chunk_command,
    manifest_part_command,
    store_window_command,
)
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
from anamnema.web_jobs import WebReach, WebStoreCommand, web_store_command
from anamnema.web_store import WebRepeatMerger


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


class BriefResolveRequest(StrictModel):
    """A briefing subject in words, or the selector keys of a held briefing; one, not both."""

    subject: Nonempty | None = None
    selectors: tuple[Nonempty, ...] = Field(default=(), max_length=256)

    @model_validator(mode="after")
    def one_of(self) -> Self:
        if (self.subject is None) == (not self.selectors):
            raise ValueError("give a subject or selectors, not both and not neither")
        return self


def brief_resolve(
    engine: MemoryEngine, instance: str, request: BriefResolveRequest
) -> dict[str, Any]:
    """For the bearer: a subject's selectors, close notes and holders, found by meaning with
    this service's subject policy; or the notes the given selectors hold now."""
    store = engine.store
    if request.subject is not None:
        vector = engine.encoder.encode([request.subject], passage=False)[0]
        found = resolve(store, vector, instance, subject_policy())
        return {
            "selectors": [selector.key for selector in found.selectors],
            "notes": found.notes,
            "holders": found.holders,
        }
    limit = store.settings.max_items
    selectors = tuple(brief_selector(key) for key in request.selectors[:limit])
    return {"notes": select_briefing(store, instance, selectors, limit).notes}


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
        settings.snapshot_archive_path,
        SnapshotCommand,
        lambda instance, body: snapshot_command(
            MongoSnapshots(engine.sources.archive, snapshot_archive_policy()), instance, body
        ),
        "One compaction snapshot kept for the bearer, set on insert and read back.",
    )
    service.post(
        settings.snapshot_pair_path,
        SnapshotPairCommand,
        lambda instance, body: SnapshotPairing(
            MongoSnapshots(engine.sources.archive, snapshot_archive_policy()), instance
        ).run(body.session),
        "The bearer's pending snapshots of one session settled against its summaries.",
    )
    service.post(
        settings.capture_failure_path,
        CaptureFailureCommand,
        lambda instance, body: capture_failure_command(
            MongoCaptureFailures(engine.sources.archive, capture_archive_policy()), instance, body
        ),
        "A failed capture kept for the bearer, set on insert and read back, or its copy read.",
    )
    service.post(
        settings.brief_resolve_path,
        BriefResolveRequest,
        lambda instance, body: brief_resolve(engine, instance, body),
        "A briefing subject's selectors and close notes, or the notes selectors hold now.",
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
        lambda instance, body: card_operation(engine.card_graph, instance, _read_only_card(body)),
        "Read current source-backed statements; a rebuild goes by the build-cards command.",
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
            instance,
            _no_lesson_build(body),
            engine.lesson_settings,
            engine.sources,
        ),
        "Read an owned lesson or nominate a counterexample; builds go by build-lessons.",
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
    graph_command_routes(service, settings, engine)
    return service.app


def graph_command_routes(
    service: JsonService, settings: ServiceSettings, engine: MemoryEngine
) -> None:
    """The graph commands: a read answers at once, and a write runs once per request id."""
    store = engine.store
    service.post(
        settings.fit_command_path,
        FitCommand,
        lambda instance, body, delivery: once(
            store,
            instance,
            body,
            delivery,
            lambda bound: run_fit(
                argparse.Namespace(instance=instance, **body.model_dump()), bound
            ),
        ),
        "Mark one subject link of a note incorrect, or restore it, once per request id.",
        GRAPH_COMMANDS,
    )
    service.post(
        settings.project_command_path,
        ProjectCommand,
        lambda instance, body, delivery: project_command(store, instance, body, delivery),
        "Plan a project's retirement, or retire or restore its decisions once.",
        GRAPH_COMMANDS,
    )
    service.post(
        settings.rating_command_path,
        RatingCommand,
        lambda instance, body, _: run_rating(
            argparse.Namespace(instance=instance, **body.model_dump()), store
        ),
        "A note's trust, usefulness and priority, with this service's rating settings.",
        GRAPH_COMMANDS,
    )
    service.post(
        settings.stopped_command_path,
        StoppedCommand,
        lambda instance, _, __: lessons_stopped(store, instance, engine.lesson_settings),
        "Every owned lesson with a counterexample and its vote.",
        GRAPH_COMMANDS,
    )
    service.post(
        settings.lesson_write_command_path,
        LessonWriteCommand,
        lambda instance, body, delivery: lesson_write_command(engine, instance, body, delivery),
        "One hand write on an owned lesson, once: routes, retirement, settling or match rules.",
        GRAPH_COMMANDS,
    )
    service.post(
        settings.identity_command_path,
        IdentityCommand,
        lambda instance, body, delivery: identity_command(store, instance, body, delivery),
        "Add or drop one identity entry once and answer the boot file's read.",
        GRAPH_COMMANDS,
    )
    service.post(
        settings.clean_command_path,
        CleanCommand,
        lambda instance, body, delivery: clean_command(
            store, instance, body, delivery, engine.retriever.settings.characters_per_token
        ),
        "A cleanup plan, the repeat marks, or one mark cleared once.",
        GRAPH_COMMANDS,
    )
    service.post(
        settings.audit_command_path,
        AuditCommand,
        lambda instance, body, delivery: audit_command(store, instance, body, delivery),
        "Apply one part of an audit batch once, or undo the whole batch once.",
        GRAPH_COMMANDS,
    )
    service.post(
        settings.entity_command_path,
        EntityRequest,
        lambda instance, body, delivery: entity_command(store, instance, body, delivery),
        "An entity's status, or one entity operation once.",
        GRAPH_COMMANDS,
    )
    service.post(
        settings.card_command_path,
        CardRequest,
        lambda instance, body, delivery: card_command(engine, instance, body, delivery),
        "One move of a card line, once.",
        GRAPH_COMMANDS,
    )
    service.post(
        settings.card_build_path,
        CardBuildCommand,
        lambda instance, body, delivery: model_command(
            store,
            instance,
            body,
            delivery,
            lambda: card_job(need_model(engine.cards), instance, body.name),
        ),
        "Rebuild one card on this service's model, once per request id.",
        MODEL_JOBS,
    )
    service.post(
        settings.lesson_build_path,
        LessonBuildCommand,
        lambda instance, body, delivery: model_command(
            store,
            instance,
            body,
            delivery,
            lambda: lesson_job(need_model(engine.lessons), instance, body),
        ),
        "Rebuild one lesson or judge notes into lessons on this service's model, once.",
        MODEL_JOBS,
    )
    service.post(
        settings.clean_apply_path,
        CleanApplyCommand,
        lambda instance, body, delivery: model_command(
            store,
            instance,
            body,
            delivery,
            lambda: clean_job(
                store,
                need_model(engine.clean),
                instance,
                body,
                engine.retriever.settings.characters_per_token,
            ),
        ),
        "Judge a cleanup pass on this service's merge model and mark its repeats, once.",
        MODEL_JOBS,
    )
    service.post(
        settings.naming_path,
        NamingCommand,
        lambda instance, body, delivery: model_command(
            store,
            instance,
            body,
            delivery,
            lambda: naming_job(need_model(engine.naming), instance, body),
        ),
        "Name notes on this service's naming model, once per request id.",
        MODEL_JOBS,
    )
    service.post(
        settings.link_concepts_path,
        LinkConceptsCommand,
        lambda instance, body, delivery: link_concepts_command(
            store, (engine.linker, engine.sources), instance, body, delivery
        ),
        "Concept link counts, a judge-only run writing nothing, or an apply once per request id.",
        MODEL_JOBS,
    )
    service.post(
        settings.link_entities_path,
        LinkEntitiesCommand,
        lambda instance, body, delivery: link_entities_command(
            store, engine.entity_writer, instance, body, delivery
        ),
        "The count of notes due an entity link, or an apply once per request id.",
        MODEL_JOBS,
    )
    service.post(
        settings.merge_lessons_path,
        MergeLessonsCommand,
        lambda instance, body, delivery: merge_lessons_command(
            (store, engine.encoder, engine.sources), engine.merger, instance, body, delivery
        ),
        "A judge-only merge pass writing nothing, or the merges applied once per request id.",
        MODEL_JOBS,
    )
    service.post(
        settings.brief_path,
        BriefCommand,
        # Composed once per request id: a repeat or a finish never asks the judge again.
        lambda instance, body, delivery: model_command(
            store,
            instance,
            body,
            delivery,
            lambda: brief_job(need_model(engine.briefer), instance, body),
        ),
        "A briefing composed once per request id on the service's judge; the client saves it.",
        MODEL_JOBS,
    )
    service.post(
        settings.brief_stored_path,
        BriefStoredCommand,
        lambda instance, _body, delivery: brief_stored(store, instance, delivery),
        "The briefing a brief request id holds, read only, to be saved by its client.",
        MODEL_JOBS,
    )
    service.post(
        settings.archive_records_path,
        ArchiveRecordsCommand,
        lambda instance, body, delivery: archive_records_command(
            store, engine.sources.archive, instance, body, delivery
        ),
        "One bounded batch of transcript records archived once per request id.",
        MODEL_JOBS,
    )
    service.post(
        settings.capture_path,
        CaptureCommand,
        lambda instance, body, delivery: capture_command(
            (store, engine.sources, engine.encoder, engine.transcripts), instance, body, delivery
        ),
        "Marked notes of archived records, re-derived and stored once per request id.",
        MODEL_JOBS,
    )
    service.post(
        settings.capture_growth_path,
        CaptureGrowthCommand,
        lambda instance, body, delivery: capture_growth_command(
            (store, engine.sources.archive, engine.grower, engine.transcripts),
            instance,
            body,
            delivery,
        ),
        "The fact lines of captured turns grown onto their cards once per request id.",
        MODEL_JOBS,
    )
    service.post(
        settings.chunk_read_path,
        ChunkReadCommand,
        lambda instance, body: chunk_read(
            (engine.sources.archive, engine.transcripts), instance, body
        ),
        "A saved chunk result of this instance, read by its selector.",
    )
    service.post(
        settings.chunk_path,
        ChunkCommand,
        lambda instance, body, delivery: extraction_chunk_command(
            store, (engine.sources.archive, engine.transcripts), instance, body, delivery
        ),
        "One chunk result, rebuilt from the archive and kept once per request id.",
        MODEL_JOBS,
    )
    service.post(
        settings.store_window_path,
        StoreWindowCommand,
        lambda instance, body, delivery: store_window_command(
            WindowReach(
                store,
                (engine.sources.archive, engine.transcripts),
                engine.sources,
                engine.encoder,
                engine.repeats,
            ),
            instance,
            body,
            delivery,
        ),
        "One closed window stored from its saved chunk results, once per request id.",
        MODEL_JOBS,
    )
    service.post(
        settings.web_store_path,
        WebStoreCommand,
        lambda instance, body, delivery: web_store_command(
            WebReach(
                store,
                engine.sources.archive,
                engine.encoder,
                WebRepeatMerger(store, engine.repeats.policy, engine.repeats.judge)
                if engine.repeats
                else None,
                engine.transcripts.web,
            ),
            instance,
            body,
            delivery,
        ),
        "One web facts file stored as web notes, once per request id.",
        MODEL_JOBS,
    )
    service.post(
        settings.archive_complete_path,
        ArchiveCompleteCommand,
        lambda instance, body, delivery: archive_complete_command(
            store, (engine.sources.archive, engine.transcripts), instance, body, delivery
        ),
        "A snapshot's completion receipt, once its staged parts rebuild its records.",
        MODEL_JOBS,
    )
    service.post(
        settings.archive_manifest_path,
        ManifestPartCommand,
        lambda instance, body, delivery: manifest_part_command(
            store, engine.sources.archive, instance, body, delivery
        ),
        "One bounded part of a snapshot's ordered records, once per request id.",
        MODEL_JOBS,
    )
    service.post(
        settings.image_upload_path,
        UploadCommand,
        lambda instance, body, _: Uploads(_records(engine).policy, settings.max_request_bytes).step(
            instance, body
        ),
        "Begin a picture upload, or append one chunk of it.",
        PICTURE_BYTES,
    )
    service.post(
        settings.image_download_path,
        DownloadCommand,
        lambda instance, body, _: download(
            _records(engine), instance, body, chunk_bytes(settings.max_request_bytes)
        ),
        "One chunk of a picture, while it still has the pinned sha256.",
        PICTURE_BYTES,
    )
    service.post(
        settings.loop_command_path,
        LoopCommand,
        lambda instance, body, _: loop_command(store, instance, body),
        "One read of the loop check: a span's checks or added notes, or some notes.",
        GRAPH_COMMANDS,
    )
    service.post(
        settings.image_command_path,
        ImageCommand,
        lambda instance, body, delivery: image_command(
            engine, instance, body, delivery, settings.max_request_bytes
        ),
        "A picture record read, or one link, unlink or description once.",
        GRAPH_COMMANDS,
    )


MIGRATED = (
    "this route no longer rebuilds: send {command} through the memory service's {path} "
    "command, which runs once per request id (anamnema {command} --request-id looks one up)"
)


def _read_only_card(request: CardRequest) -> CardRequest:
    """A card read or move as asked; a rebuild is refused before any work.

    Raises:
        MemoryInputError: When the request asks for a rebuild.
    """
    if request.rebuild:
        raise MemoryInputError(
            MIGRATED.format(command="build-cards", path="/v1/commands/build-cards")
        )
    return request


def _no_lesson_build(request: LessonRequest) -> LessonRequest:
    """A lesson read or nomination as asked; a build or rebuild is refused before any work.

    Raises:
        MemoryInputError: When the request asks for a build or rebuild.
    """
    if request.operation in ("build", "rebuild"):
        raise MemoryInputError(
            MIGRATED.format(command="build-lessons", path="/v1/commands/build-lessons")
        )
    return request


def _records(engine: MemoryEngine) -> ImageRecords:
    """This service's picture records.

    Raises:
        SetupError: When it keeps no pictures.
    """
    if engine.pictures is None:
        raise SetupError("this memory service keeps no pictures: its picture folder is not set")
    return engine.pictures
