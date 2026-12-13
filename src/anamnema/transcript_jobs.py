"""The service side of transcript submission: what a client read and extracted on its own
machine is written to the memory here, under the bearer's instance, once per request id.

Every write is a model-jobs receipt: reserved before anything is written, its output saved,
settled with its result, so a lost reply is looked up, an interrupted one finished, and a repeat
replays. A record that names another instance is refused before anything is reserved.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, JsonValue

from anamnema.archive_models import Record, Snapshot, digest
from anamnema.archive_mongo import MongoArchive
from anamnema.binding import bindings
from anamnema.capture_writer import CaptureWriter
from anamnema.card_growth import CardGrowth, GrowthAnswer, Turn, prompt
from anamnema.chunks import Chunk, chunks
from anamnema.extraction_config import ExtractionConfig
from anamnema.extraction_store import ExtractionStore, selector_of
from anamnema.finishing import lesson_notes
from anamnema.graph_store import GraphStore, MemoryDenied
from anamnema.graph_topics import GraphTopics
from anamnema.ingest_config import ArchiveSettings
from anamnema.marked_capture import CaptureMark, CapturePolicy, owner_turns
from anamnema.memory_loader import MemoryLoader, finish
from anamnema.memory_models import MemoryInputError
from anamnema.memory_sources import SourceLookup
from anamnema.model_jobs import ModelJob, model_command, need_model
from anamnema.note_echo import NoteEcho, moment
from anamnema.notes_policy import NotesPolicy
from anamnema.notes_response import validate_response
from anamnema.processing import Window, prepare
from anamnema.repeat_merge import MergeResult, RepeatMerger, restored_plan, saved_plan
from anamnema.search_services import CPUEncoder
from anamnema.service_http import Delivery
from anamnema.setup_config import Nonempty, SetupError, StrictModel
from anamnema.source_policy import SourcePolicy
from anamnema.speech_policy import SpeechPolicy
from anamnema.substrates.claude_speech import ClaudeSpeechReader
from anamnema.web_store import WebStorePolicy


@dataclass(frozen=True)
class TranscriptPolicies:
    """The policies this service reads, marks, chunks and keeps transcripts by: the ones it was
    started with, so a client on other policies is refused rather than misread."""

    capture: CapturePolicy
    speech: SpeechPolicy
    notes: NotesPolicy
    extraction: ExtractionConfig
    source: SourcePolicy
    # How a facts file becomes web notes: its recheck days and note ids. The facts folders it
    # names (waiting, stored, stuck) are the client's own.
    web: WebStorePolicy


def checked_policies(policies: TranscriptPolicies, archive: ArchiveSettings) -> TranscriptPolicies:
    """The policies, refused when the extraction collections would be archive collections.

    Raises:
        SetupError: When a chunk or attempt collection is also an archive collection.
    """
    extraction = policies.extraction
    taken = {extraction.chunks_collection, extraction.attempts_collection}
    if taken & set(archive.collections.values()):
        raise SetupError("extraction collections must not overlap archive collections")
    return policies


class RecordBody(StrictModel):
    """One archived transcript record as a client read it: its owner, place and source."""

    instance: Nonempty
    substrate: Nonempty
    session: Nonempty
    kind: Literal["conversation", "summary", "closing"]
    timestamp: Nonempty
    source_line: Annotated[int, Field(ge=1)]
    source: dict[str, JsonValue]


class ArchiveRecordsCommand(StrictModel):
    """One bounded batch of transcript records to archive."""

    records: tuple[RecordBody, ...] = Field(min_length=1)


def owned_records(instance: str, bodies: tuple[RecordBody, ...]) -> list[Record]:
    """The records, each refused unless it names the bearer's instance.

    Raises:
        MemoryDenied: When a record names another instance.
    """
    if any(body.instance != instance for body in bodies):
        raise MemoryDenied("a record names another assistant; nothing was archived")
    return [Record(**body.model_dump()) for body in bodies]


def archive_records_command(
    store: GraphStore,
    archive: MongoArchive,
    instance: str,
    request: ArchiveRecordsCommand,
    delivery: Delivery,
) -> dict[str, Any]:
    """Archive one batch once per request id: set on insert, then read back and verified.

    Raises:
        MemoryDenied: When a record names another instance.
        MemoryInputError: When the batch holds more records than the archive's batch size, or
            repeats one.
    """

    def job() -> ModelJob:
        # Checked before anything is reserved; a lookup reads the receipt alone.
        records = owned_records(instance, request.records)
        if len(records) > archive.settings.batch_size:
            raise MemoryInputError(
                f"a batch holds at most {archive.settings.batch_size} records; send it in parts"
            )
        if len({record.identity for record in records}) != len(records):
            raise MemoryInputError("a batch repeats a record; nothing was archived")
        return archive_job(archive, records)

    return model_command(store, instance, request, delivery, job)


def archive_job(archive: MongoArchive, records: list[Record]) -> ModelJob:
    """One part: write and verify. Writing is set on insert, so finishing a batch that crashed
    half written writes only what is missing and verifies the whole batch the same way."""

    def draft(pinned: dict[str, Any], part: int) -> dict[str, Any]:
        archive.verify(records, archive.write(records))
        return {"records": len(records), "verified": True}

    def commit(
        bound: GraphStore, pinned: dict[str, Any], parts: list[dict[str, Any]]
    ) -> dict[str, Any]:
        return {**parts[0], "identities": pinned["identities"]}

    settings = archive.settings
    identity = digest({"schema": settings.schema_version, "batch": settings.batch_size})
    identities = sorted(record.identity for record in records)
    return ModelJob(identity, lambda: {"identities": identities}, draft, commit)


Hexdigest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class ManifestPartCommand(StrictModel):
    """One bounded part of a snapshot's ordered membership: which records, in order, the
    snapshot holds, ``part`` counting from 0. A pinned capture holds only its selection."""

    substrate: Nonempty
    session: Nonempty
    manifest: Hexdigest
    part: Annotated[int, Field(ge=0)]
    identities: tuple[Nonempty, ...] = Field(min_length=1)


class ArchiveCompleteCommand(StrictModel):
    """A snapshot, named by its manifest (the digest of its records in order), their count and
    the parts that staged them: once every part is kept and they rebuild the manifest exactly,
    its completion receipt is kept."""

    substrate: Nonempty
    session: Nonempty
    source_sha256: Hexdigest
    closed: bool
    last_line: Annotated[int, Field(ge=1)]
    manifest: Hexdigest
    records: Annotated[int, Field(ge=1)]
    parts: Annotated[int, Field(ge=1)]


def manifest_part_command(
    store: GraphStore,
    archive: MongoArchive,
    instance: str,
    request: ManifestPartCommand,
    delivery: Delivery,
) -> dict[str, Any]:
    """Stage one part once per request id, only when this service's archive holds every record
    it names for the bearer, in that session; at most the archive's batch size at a time.

    Raises:
        MemoryInputError: When the part is over the batch size, repeats a record, or names one
            the archive does not hold.
    """

    def job() -> ModelJob:
        # Checked before anything is reserved; a lookup reads the receipt alone.
        named = request.identities
        if len(named) > archive.settings.batch_size or len(set(named)) != len(named):
            raise MemoryInputError(
                f"a part names at most {archive.settings.batch_size} distinct records"
            )
        lines = archive.named_lines(instance, (request.substrate, request.session), named)
        if len(lines) != len(named):
            raise MemoryInputError("the archive does not hold every record named; archive first")
        key: dict[str, JsonValue] = {
            "instance": instance,
            "substrate": request.substrate,
            "session": request.session,
            "manifest": request.manifest,
            "part": request.part,
        }

        def draft(pinned: dict[str, Any], part: int) -> dict[str, Any]:
            archive.stage_part(key, list(named), max(lines.values()))
            return {"part": request.part, "records": len(named)}

        def commit(
            bound: GraphStore, pinned: dict[str, Any], parts: list[dict[str, Any]]
        ) -> dict[str, Any]:
            return parts[0]

        model = digest({"schema": archive.settings.schema_version})
        return ModelJob(model, lambda: {"part": key}, draft, commit)

    return model_command(store, instance, request, delivery, job)


def archive_complete_command(
    store: GraphStore,
    archive: tuple[MongoArchive, TranscriptPolicies],
    instance: str,
    request: ArchiveCompleteCommand,
    delivery: Delivery,
) -> dict[str, Any]:
    """The snapshot's completion receipt, once per request id, written only when every staged
    part is kept for the bearer and they rebuild the manifest: the same records in the same
    order and count, none past the last line. A part's receipt is never taken for it."""
    kept, _ = archive

    def job() -> ModelJob:
        # Checked before anything is reserved; a lookup reads the receipt alone.
        manifest: dict[str, JsonValue] = {
            "instance": instance,
            "substrate": request.substrate,
            "session": request.session,
            "manifest": request.manifest,
        }
        parts = kept.staged_parts(manifest, request.parts)
        named = [str(identity) for part in parts for identity in part["identities"]]
        if (
            len(parts) != request.parts
            or len(named) != request.records
            or len(set(named)) != len(named)
            or digest(list[JsonValue](named)) != request.manifest
            or max(int(part["last_line"]) for part in parts) > request.last_line
        ):
            raise MemoryInputError(
                "the staged parts do not rebuild this snapshot's records; stage them first"
            )
        owner = (instance, request.substrate, request.session)
        source = (request.source_sha256, request.closed)

        def draft(pinned: dict[str, Any], part: int) -> dict[str, Any]:
            return {"records": len(named), "receipt": kept.completed(owner, source, named)}

        def commit(
            bound: GraphStore, pinned: dict[str, Any], parts: list[dict[str, Any]]
        ) -> dict[str, Any]:
            return parts[0]

        model = digest({"schema": kept.settings.schema_version})
        return ModelJob(model, lambda: {"manifest": request.manifest}, draft, commit)

    return model_command(store, instance, request, delivery, job)


class MarkBody(StrictModel):
    """One marked line a client found in its transcript."""

    instance: Nonempty
    session: Nonempty
    substrate: Nonempty
    source_id: Nonempty
    timestamp: Nonempty
    index: Annotated[int, Field(ge=0)]
    marker: Nonempty
    text: Nonempty
    entity: str = ""


class CaptureCommand(StrictModel):
    """The marks of one or more archived source records, every mark of each record."""

    marks: tuple[MarkBody, ...] = Field(min_length=1)


def capture_command(
    reach: tuple[GraphStore, SourceLookup, CPUEncoder, TranscriptPolicies],
    instance: str,
    request: CaptureCommand,
    delivery: Delivery,
) -> dict[str, Any]:
    """Store marked notes once per request id, each re-derived from its archived record on this
    service's own capture policy, embedded with its encoder and placed in its topics.

    Raises:
        MemoryDenied: When a mark names another instance.
    """
    store, sources, encoder, policies = reach

    def job() -> ModelJob:
        # Checked before anything is reserved; a lookup reads the receipt alone.
        if any(body.instance != instance for body in request.marks):
            raise MemoryDenied("a mark names another assistant; nothing was captured")
        marks = tuple(CaptureMark(**body.model_dump()) for body in request.marks)
        writer = CaptureWriter(store, sources, encoder, policies.capture, policies.speech)
        return capture_job(writer, instance, marks)

    return model_command(store, instance, request, delivery, job)


def capture_job(writer: CaptureWriter, instance: str, marks: tuple[CaptureMark, ...]) -> ModelJob:
    """One part: the marks verified and written. Each note is keyed by its mark and a note
    already put is placed again when its placement is pending, so finishing a capture that
    stopped between its effects leaves the graph as one uninterrupted capture would."""

    def draft(pinned: dict[str, Any], part: int) -> dict[str, Any]:
        return {**writer.apply(instance, marks), "sources_verified": True}

    def commit(
        bound: GraphStore, pinned: dict[str, Any], parts: list[dict[str, Any]]
    ) -> dict[str, Any]:
        # The capture's own advice notes no lesson has judged, for the step that places them.
        policy = writer.policy
        stored = [str(note) for note in parts[0]["note_ids"]]
        kinds = (*policy.failure_kinds, *policy.principle_kinds)
        owed = lesson_notes(bound, instance, kinds, policy.chain_limit, stored) if stored else []
        return {**parts[0], "mode": "apply", "lesson_notes": owed}

    return ModelJob(writer.run, lambda: {"marks": sorted(mark.id for mark in marks)}, draft, commit)


Grower = Callable[[GraphStore, str], CardGrowth]


class GrowthTurn(StrictModel):
    """One turn: its owner prompt record first, then the turn's conversation records in their
    order up to the last marked one, and the marks of that turn."""

    span: tuple[Nonempty, ...] = Field(min_length=1)
    marks: tuple[MarkBody, ...] = Field(min_length=1)


class CaptureGrowthCommand(StrictModel):
    """The fact lines of captured turns, onto the cards they name."""

    turns: tuple[GrowthTurn, ...] = Field(min_length=1)


def verified_turn(
    reach: tuple[MongoArchive, TranscriptPolicies], instance: str, turn: GrowthTurn
) -> tuple[Turn, tuple[CaptureMark, ...]]:
    """The turn as this service reads it in its own archive: the owner prompt that opens it,
    no other owner prompt after it, lines in order, every mark inside it.

    Raises:
        MemoryInputError: When the archived records do not show that turn.
    """
    archive, policies = reach
    policy, speech = policies.capture, policies.speech
    records: list[Record] = []
    size = archive.settings.batch_size
    for start in range(0, len(turn.span), size):
        records += archive.restore(instance, "conversation", turn.span[start : start + size])
    lines = [record.source_line for record in records]
    opened = owner_turns(Snapshot(Path("archive"), "", tuple(records), 0, 0, False), policy, speech)
    marks = tuple(CaptureMark(**body.model_dump()) for body in turn.marks)
    if (
        lines != sorted(set(lines))
        or any(opened.get(mark.source_id, ("", ""))[0] != turn.span[0] for mark in marks)
        or any(opened.get(record.identity, ("", ""))[0] != turn.span[0] for record in records[1:])
    ):
        raise MemoryInputError("the archived records do not show this turn; nothing was grown")
    return Turn(turn.span[0], opened[marks[0].source_id][1]), marks


def capture_growth_command(
    reach: tuple[GraphStore, MongoArchive, Grower | None, TranscriptPolicies],
    instance: str,
    request: CaptureGrowthCommand,
    delivery: Delivery,
) -> dict[str, Any]:
    """Grow cards from captured turns once per request id, on this service's growth judge.

    Raises:
        MemoryDenied: When a mark names another instance.
    """
    store, archive, grower, policies = reach

    def job() -> ModelJob:
        # Checked before anything is reserved; a lookup reads the receipt alone.
        if any(body.instance != instance for t in request.turns for body in t.marks):
            raise MemoryDenied("a mark names another assistant; nothing was grown")
        grow = need_model(grower)
        turns = [verified_turn((archive, policies), instance, turn) for turn in request.turns]
        return growth_job(store, (grow, dict(policies.capture.kinds)), instance, turns)

    return model_command(store, instance, request, delivery, job)


def growth_job(
    store: GraphStore,
    growing: tuple[Grower, dict[str, str]],
    instance: str,
    turns: list[tuple[Turn, tuple[CaptureMark, ...]]],
) -> ModelJob:
    """One part per turn. The draft asks the judge and saves its answer with the claims it
    judged; the commit reads the claims again inside its transaction and applies the saved
    answer only to the very claims judged, so a resumed growth never asks again and never
    applies a verdict to cards that changed since."""
    grower, kinds = growing

    def claims_of(growth: CardGrowth, marks: tuple[CaptureMark, ...]) -> tuple[Any, Any, str]:
        stored = {mark.id for mark in marks if growth.store.known(instance, mark.id)}
        claims, settled = growth.claims(marks, stored, kinds)
        shown = [[c.note, c.entity, c.new, c.short, c.lines] for c in claims]
        return claims, settled, digest(json.loads(json.dumps(shown, default=str)))

    def draft(pinned: dict[str, Any], part: int) -> dict[str, Any]:
        turn, marks = turns[part]
        growth = grower(store, instance)
        claims, settled, judged = claims_of(growth, marks)
        if not claims:
            return {"claims": judged, "settled": settled, "answer": None, "model": ""}
        found = growth.judge.judge(prompt(growth.policy, turn, claims), GrowthAnswer)
        model = ",".join(found.models) or found.identity
        answer = found.answer.model_dump(mode="json")
        return {"claims": judged, "settled": settled, "answer": answer, "model": model}

    def commit(
        bound: GraphStore, pinned: dict[str, Any], parts: list[dict[str, Any]]
    ) -> dict[str, Any]:
        outcomes: list[dict[str, Any]] = []
        stale: list[str] = []
        for (turn, marks), saved in zip(turns, parts, strict=True):
            growth = grower(bound, instance)
            claims, _, now = claims_of(growth, marks)
            if now != saved["claims"]:
                stale.append(turn.record)
                continue
            outcomes += saved["settled"]
            if saved["answer"] is not None:
                answer = GrowthAnswer.model_validate_json(json.dumps(saved["answer"]))
                outcomes += growth.settle(turn, claims, answer, saved["model"])
        status = "partial" if stale else "complete"
        return {"status": status, "outcomes": outcomes, "stale_turns": stale}

    pin = {"turns": [[turn.record, [mark.id for mark in marks]] for turn, marks in turns]}
    probe = grower(store, instance)
    return ModelJob(probe.judge.identity, lambda: pin, draft, commit, lambda _: len(turns))


Selector = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class ChunkReadCommand(StrictModel):
    """A saved chunk result asked for by the chunk it answers."""

    substrate: Nonempty
    session: Nonempty
    window: Selector
    run: Nonempty
    chunk: Annotated[int, Field(ge=0)]
    selector: Selector


class ChunkCommand(ChunkReadCommand):
    """One chunk result a client made with its own model: the chunk it answers, with its
    selector as the client computed it, and the validated answer."""

    answer: Nonempty


def rebuilt_window(
    archive: tuple[MongoArchive, TranscriptPolicies],
    instance: str,
    session: tuple[str, str],
    key: str,
) -> tuple[Window, tuple[Chunk, ...]]:
    """One closed window of ``instance``'s session as this service rebuilds it from its own
    archive, the session read in source order, with its chunks on this service's policies.

    Raises:
        MemoryInputError: When the archive holds no closed window under ``key``.
    """
    kept, policies = archive
    records = kept.session_records(instance, session, policies.source.max_window_records)
    snapshot = Snapshot(Path("archive"), "", records, 0, 0, False)
    windows = {window.report()["key"]: window for window in prepare(snapshot).windows}
    window = windows.get(key)
    if window is None:
        raise MemoryInputError(
            "the archive holds no such closed window; archive the transcript records first"
        )
    notes = policies.notes
    rows = ClaudeSpeechReader(policies.speech).read(window).rows
    return window, chunks(rows, bindings(rows, notes), notes)


def rebuilt_chunk(
    archive: tuple[MongoArchive, TranscriptPolicies], instance: str, request: ChunkReadCommand
) -> tuple[dict[str, JsonValue], Chunk]:
    """The chunk as this service rebuilds it from its own archive: the session in source order,
    the closed window by its key, rows, bindings and chunks on this service's policies, and the
    selector they give. It must equal the client's.

    Raises:
        MemoryInputError: When the archive holds no such window or chunk, or the rebuilt
            selector differs (other input, sources or policy version).
    """
    _, policies = archive
    window, parts = rebuilt_window(
        archive, instance, (request.substrate, request.session), request.window
    )
    if request.chunk >= len(parts):
        raise MemoryInputError("the rebuilt window has no such chunk; nothing was saved")
    chunk = parts[request.chunk]
    selector = selector_of(policies.extraction, window, chunk, request.run)
    if selector["_id"] != request.selector:
        raise MemoryInputError(
            "the chunk rebuilt from the archive differs (input, sources or policy version); "
            "nothing was saved"
        )
    return selector, chunk


def chunk_read(
    archive: tuple[MongoArchive, TranscriptPolicies], instance: str, request: ChunkReadCommand
) -> dict[str, Any]:
    """The notes of a saved chunk result, revalidated against the chunk this service rebuilds
    from its archive before they are answered; read only, so a client skips a model call only
    for a result that still holds.

    Raises:
        SetupError: When the saved result no longer matches its chunk (no automatic repair).
    """
    kept, policies = archive
    selector, chunk = rebuilt_chunk(
        archive, instance, ChunkCommand(**request.model_dump(), answer="-")
    )
    results = ExtractionStore(kept.database, policies.extraction, policies.notes, policies.speech)
    document = results.load(selector, chunk)
    if document is None:
        return {"found": False}
    return {"found": True, "notes": document.get("notes") or []}


def extraction_chunk_command(
    store: GraphStore,
    archive: tuple[MongoArchive, TranscriptPolicies],
    instance: str,
    request: ChunkCommand,
    delivery: Delivery,
) -> dict[str, Any]:
    """Keep one chunk result once per request id, bound to the chunk this service rebuilds from
    the bearer's own archive and to an answer valid under its policies."""

    def job() -> ModelJob:
        # Checked before anything is reserved; a lookup reads the receipt alone.
        selector, chunk = rebuilt_chunk(archive, instance, request)
        kept, policies = archive
        notes, speech = policies.notes, policies.speech
        answer = validate_response(request.answer, notes, speech)
        results = ExtractionStore(kept.database, policies.extraction, notes, speech)

        def draft(pinned: dict[str, Any], part: int) -> dict[str, Any]:
            created = results.save(selector, chunk, answer, "service")
            kept = results.load(selector, chunk) or {}
            return {"created": created, "notes": len(kept.get("notes") or [])}

        def commit(
            bound: GraphStore, pinned: dict[str, Any], parts: list[dict[str, Any]]
        ) -> dict[str, Any]:
            return {**parts[0], "selector": request.selector}

        model = digest({"schema": policies.extraction.schema_version})
        return ModelJob(model, lambda: {"selector": request.selector}, draft, commit)

    return model_command(store, instance, request, delivery, job)


class DeliveryRow(StrictModel):
    """One hook delivery the client logged inside the window: when, and the notes it showed."""

    at: Nonempty
    notes: tuple[Nonempty, ...] = Field(min_length=1)


class StoreWindowCommand(StrictModel):
    """One closed window to store from its saved chunk results: named by its key and the run
    that extracted it, never by its records. ``deliveries`` are the hook deliveries the client
    logged inside the window, so a repeat that only says back a delivered note is a retelling;
    they are part of the request, so its receipt is bound to them."""

    substrate: Nonempty
    session: Nonempty
    window: Selector
    run: Nonempty
    deliveries: tuple[DeliveryRow, ...] = ()


@dataclass(frozen=True)
class WindowReach:
    """What storing a window needs on this service: the graph, the archive with its policies,
    the record lookup, the encoder and the repeat merge, when it is on."""

    store: GraphStore
    archive: tuple[MongoArchive, TranscriptPolicies]
    sources: SourceLookup
    encoder: CPUEncoder
    merger: RepeatMerger | None


def echoing(
    reach: WindowReach, instance: str, window: Window, rows: tuple[DeliveryRow, ...]
) -> RepeatMerger | None:
    """The service's repeat merge, told the deliveries the client logged in this window. Each
    delivery must fall inside the window and name only the bearer's notes, within the graph's
    item bound; the window start and whose words a note rests on come from this service's own
    archive.

    Raises:
        MemoryInputError: When a delivery is outside the window, has no time, or they are over
            the bound.
        MemoryDenied: When a delivery names a note that is not the bearer's.
    """
    if reach.merger is None or not rows:
        return reach.merger
    named = {note for row in rows for note in row.notes}
    if len(named) > reach.store.settings.max_items:
        raise MemoryInputError("the window's deliveries name more notes than the graph bound")
    stamps = [moment(record.timestamp) for record in window.records]
    first, last = min(filter(None, stamps), default=None), max(filter(None, stamps), default=None)
    for row in rows:
        at = moment(row.at)
        if at is None or first is None or last is None or not first <= at <= last:
            raise MemoryInputError("a delivery is not inside this window; nothing was stored")
    for note in sorted(named):
        reach.store.note(instance, note)  # MemoryDenied when not the bearer's
    kept, _ = reach.archive
    given = [row.model_dump(mode="json") for row in rows]
    echo = NoteEcho(kept, lambda _session: given)
    merger = reach.merger
    return RepeatMerger(merger.store, merger.policy, merger.judge, echo)


def store_window_command(
    reach: WindowReach, instance: str, request: StoreWindowCommand, delivery: Delivery
) -> dict[str, Any]:
    """Store one window once per request id. The draft runs the repeat judge and saves its plan;
    the commit stores the kept notes, records the occurrences and places every note of the
    window in one transaction, so a crash leaves all of it or none, and a finish never asks the
    judge again."""
    kept, policies = reach.archive

    def job() -> ModelJob:
        # Checked before anything is reserved; a lookup reads the receipt alone.
        window, parts = rebuilt_window(
            reach.archive, instance, (request.substrate, request.session), request.window
        )
        extraction = ExtractionStore(
            kept.database, policies.extraction, policies.notes, policies.speech
        )
        merger = echoing(reach, instance, window, request.deliveries)
        loader = MemoryLoader(reach.store, reach.sources, extraction, reach.encoder, merger)
        if merger is not None:
            merger.graph.refuse_other_run(instance, request.window, request.run)
        saved = loader.saved(window, parts, request.run)
        fresh, pending, total = loader.proposals(window, saved, request.run, ())
        proposals = {note.id: note for note in fresh}

        def draft(pinned: dict[str, Any], part: int) -> dict[str, Any]:
            reach.sources.windows.save(window)
            merge = merger.plan(fresh) if merger else MergeResult(fresh)
            return saved_plan(merge)

        def commit(
            bound: GraphStore, pinned: dict[str, Any], parts: list[dict[str, Any]]
        ) -> dict[str, Any]:
            merge = restored_plan(parts[0], proposals)
            return finish((bound, GraphTopics(bound)), instance, merge, list(pending), total)

        judge = merger.judge.identity if merger else "no-repeat-merge"
        pin = {"window": request.window, "run": request.run, "fresh": sorted(proposals)}
        return ModelJob(digest({"judge": judge}), lambda: pin, draft, commit)

    return model_command(reach.store, instance, request, delivery, job)
