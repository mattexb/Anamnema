"""Graph commands as service operations: fit, project, rating, the lesson hand writes, identity,
the stopped lessons, the cleanup marks, the audit, entities, card moves, the picture records and
the loop check's reads.

Each request carries exactly its command's own arguments; the instance comes from the bearer and
the policies are the service's own. A read needs nothing more. Every write carries a request id
and runs at most once: the command runs against the store bound to one transaction, and its
receipt, keyed by the instance and the id and holding the digest of the operation and payload,
commits in that same transaction. A lost answer is looked up by the same id; the same id sent
again answers what the first one did and changes nothing, whatever changed in between; a
different payload under the same id is refused.

A picture's kind change and its discard move or remove the picture file, which no transaction
can take back, so they do not run here yet.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from datetime import datetime
from typing import Any, Literal, Self, cast

from pydantic import JsonValue, model_validator

from anamnema.archive_models import digest
from anamnema.card_graph import CardGraph
from anamnema.card_operations import CardRequest, EntityRequest, card_operation, entity_operation
from anamnema.card_policy import card_policy
from anamnema.clean_cli import planned_pass
from anamnema.graph_store import GraphStore, MemoryConflict
from anamnema.identity_store import IdentityStore
from anamnema.image_cli import image_action
from anamnema.images import ImageRecords
from anamnema.lesson_cli import ROUTES
from anamnema.lesson_graph import LessonGraph
from anamnema.lesson_operations import LessonRequest, nominate
from anamnema.lesson_reword import retire_lesson, reword_routes, settle_lesson
from anamnema.lesson_roads import LessonRoads
from anamnema.loop_check import LoopGraph, Span
from anamnema.memory_audit import MemoryAudit, makes_a_correction, part_digest
from anamnema.memory_engine import MemoryEngine
from anamnema.model_jobs import ModelJob, model_command
from anamnema.note_clean_graph import CleanGraph
from anamnema.picture_transfer import Uploads
from anamnema.project_cli import run_project
from anamnema.receipts import ReceiptUnknown, apply_once, kept, receipt_for, resolve
from anamnema.service_http import Delivery
from anamnema.setup_config import Nonempty, SetupError, StrictModel


class FitCommand(StrictModel):
    """``anamnema fit``'s arguments."""

    note: Nonempty
    subject: Nonempty
    reason: Nonempty
    check_id: Nonempty
    by: Nonempty | None = None
    restore: bool = False


class ProjectCommand(StrictModel):
    """``anamnema project``'s arguments: retire or restore one project."""

    retire: Nonempty | None = None
    restore: Nonempty | None = None
    reason: Nonempty | None = None
    apply: bool = False

    @model_validator(mode="after")
    def one_action(self) -> Self:
        """Exactly one of retire and restore, as the command line's group requires."""
        if (self.retire is None) == (self.restore is None):
            raise ValueError("a project request names exactly one of retire and restore")
        return self


class RatingCommand(StrictModel):
    """``anamnema rating``'s arguments."""

    note: Nonempty
    history: bool = False


class StoppedCommand(StrictModel):
    """``anamnema lessons-stopped`` takes no argument."""


class LessonWriteCommand(StrictModel):
    """A hand write on one owned lesson: new routes, retirement, settling, match rules, or a
    counterexample nominated against it."""

    operation: Literal["reword", "retire", "settle", "rules", "against"]
    lesson: Nonempty
    reason: Nonempty | None = None
    statement: Nonempty | None = None
    # With ``against``: the counterexample note and the condition it breaks.
    note: Nonempty | None = None
    condition: Nonempty | None = None
    routes: list[dict[str, JsonValue]] | None = None
    rules: list[dict[str, JsonValue]] | None = None


class IdentityCommand(StrictModel):
    """``anamnema identity``'s arguments, without the boot file, which the client writes."""

    action: Literal["export", "add", "drop"]
    entity: Nonempty | None = None
    text: Nonempty | None = None
    entry: Nonempty | None = None
    reason: Nonempty | None = None


class AuditCommand(StrictModel):
    """One audit request: the batch's manifest kept before any part, one part checked against
    it, the batch's state read, or the whole batch undone."""

    batch: Nonempty
    undo: bool = False
    # The manifest: every part's digest, in order; kept under the batch's own request id.
    manifest: list[Nonempty] | None = None
    # One part: its number in the manifest (from 1) and its rows; its request id is the batch's
    # followed by ``p`` and the number.
    part: int | None = None
    rows: list[dict[str, JsonValue]] = []
    # Read the state of the batch kept under this request id.
    state_of: Nonempty | None = None


class LoopCommand(StrictModel):
    """One of the loop check's three reads: the checks or added notes of a span, or some notes."""

    read: Literal["checks", "added", "notes"]
    start: datetime | None = None
    end: datetime | None = None
    session: Nonempty | None = None
    ids: list[Nonempty] = []


class ImageCommand(StrictModel):
    """``anamnema image``'s arguments: a record read or change, or a picture published from a
    whole upload (``add``, ``replace``) named by its upload id and SHA-256."""

    action: Literal[
        "show", "list", "find", "link", "unlink", "describe", "add", "replace", "rekind", "discard"
    ]
    upload: Nonempty | None = None
    sha256: Nonempty | None = None
    origin: Nonempty = "added by hand"
    session: Nonempty | None = None
    shared_with: tuple[Nonempty, ...] = ()
    id: Nonempty | None = None
    kind: Nonempty | None = None
    query: Nonempty | None = None
    note: Nonempty | None = None
    entity: Nonempty | None = None
    role: Nonempty | None = None
    description: Nonempty | None = None
    reason: Nonempty | None = None


class CleanCommand(StrictModel):
    """``anamnema clean``'s arguments for a plan, the list of marks, or one mark undone."""

    subject: tuple[Nonempty, ...] = ()
    list: bool = False
    undo: Nonempty | None = None
    reason: Nonempty | None = None


def once(
    store: GraphStore,
    instance: str,
    request: StrictModel,
    delivery: Delivery,
    act: Callable[[GraphStore], dict[str, Any]],
) -> dict[str, Any]:
    """Run one write at most once per request id, its receipt in its own transaction; a lookup
    only reads the receipt.

    Raises:
        SetupError: When the write carries no request id.
    """
    operation = type(request).__name__
    if delivery.request_id is None:
        raise SetupError(f"a {operation} write needs a request id")
    receipt = receipt_for(instance, delivery.request_id, operation, request.model_dump(mode="json"))
    if delivery.resolve:
        return resolve(store, receipt)
    return apply_once(store, receipt, lambda tx: act(store.bound(tx)))


def project_command(
    store: GraphStore, instance: str, request: ProjectCommand, delivery: Delivery
) -> dict[str, Any]:
    """A project's plan is a read; retiring or restoring it is one write, once."""
    if not request.apply:
        return run_project(argparse.Namespace(instance=instance, **request.model_dump()), store)
    return once(
        store,
        instance,
        request,
        delivery,
        lambda s: run_project(argparse.Namespace(instance=instance, **request.model_dump()), s),
    )


def lesson_write_command(
    engine: MemoryEngine, instance: str, request: LessonWriteCommand, delivery: Delivery
) -> dict[str, Any]:
    """One hand write on the bearer's lesson, once.

    Raises:
        SetupError: When a reason, routes or rules the operation needs are missing.
    """
    if request.operation == "rules" and request.rules is None:
        raise SetupError("lesson rules need the rules list; an empty list removes them")

    def act(store: GraphStore) -> dict[str, Any]:
        graph, reason = LessonGraph(store), request.reason or ""
        if request.operation == "rules":
            kept = LessonRoads(store).set_rules(instance, request.lesson, request.rules or [])
            return {"lesson": request.lesson, "rules": kept}
        if request.operation == "against":
            asked = LessonRequest(
                operation="against",
                lesson=request.lesson,
                note=request.note,
                condition=request.condition,
                reason=request.reason,
            )
            return nominate(graph, engine.sources, engine.lesson_settings, instance, asked)
        if request.operation == "retire":
            return retire_lesson(graph, engine.encoder, instance, request.lesson, reason)
        if request.operation == "settle":
            statement = request.statement
            return settle_lesson(graph, engine.encoder, instance, request.lesson, reason, statement)
        # Validated as JSON, as the command line reads the routes file: a list is a tuple there.
        routes = ROUTES.validate_json(json.dumps(request.routes or []))
        return reword_routes(graph, engine.encoder, instance, request.lesson, routes, reason)

    return once(engine.store, instance, request, delivery, act)


def identity_command(
    store: GraphStore, instance: str, request: IdentityCommand, delivery: Delivery
) -> dict[str, Any]:
    """Add or drop one identity entry once, and answer the boot file's read from the same
    transaction; ``export`` only reads.

    Raises:
        SetupError: When ``add`` has no entity or text, or ``drop`` no entry or reason.
    """
    if request.action == "export":
        return {"change": None, "critical": IdentityStore(store).critical(instance)}
    if request.action == "add" and not (request.entity and request.text):
        raise SetupError("identity add needs --entity and --text")
    if request.action == "drop" and not (request.entry and request.reason):
        raise SetupError("identity drop needs --id and --reason")

    def act(bound: GraphStore) -> dict[str, Any]:
        identity = IdentityStore(bound)
        if request.action == "add":
            added = identity.add(instance, request.entity or "", request.text or "")
            change: dict[str, Any] = {"added": added, "entity": request.entity}
        else:
            identity.drop(instance, request.entry or "", request.reason or "")
            change = {"dropped": request.entry, "reason": request.reason}
        return {"change": change, "critical": identity.critical(instance)}

    return once(store, instance, request, delivery, act)


def clean_command(
    store: GraphStore,
    instance: str,
    request: CleanCommand,
    delivery: Delivery,
    characters_per_token: float,
) -> dict[str, Any]:
    """A cleanup plan or the marks are reads; clearing one mark is one write, once.

    Raises:
        SetupError: When an undo has no reason or the note carries no mark.
    """
    if request.list:
        marked = CleanGraph(store, instance).repeats()
        return {"marked": len(marked), "repeats": marked}
    if not request.undo:
        return planned_pass(
            CleanGraph(store, instance), list(request.subject), characters_per_token
        )[0]
    if not request.reason:
        raise SetupError("clean --undo needs --reason: what the source showed")

    def act(bound: GraphStore) -> dict[str, Any]:
        was = CleanGraph(bound, instance).clear_repeat(request.undo or "", request.reason or "")
        if was is None:
            raise SetupError(f"note {request.undo} is not marked as a repeat")
        return {"note": request.undo, "was_repeat_of": was, "undone": True}

    return once(store, instance, request, delivery, act)


AUDIT = "AuditCommand"
MANIFEST, PART = "audit-manifest", "audit-part"


def audit_command(
    store: GraphStore, instance: str, request: AuditCommand, delivery: Delivery
) -> dict[str, Any]:
    """One audit request. The manifest is kept once before any part; a part is applied once,
    only when it is the manifest's part of that number; the state is read from the receipts
    alone; an undo runs once. Each result names its role, and a part's its parent, number and
    digest, so a receipt is never taken for one it is not.

    Raises:
        SetupError: When a row names no correction, or a part names no kept manifest.
        MemoryConflict: When a part is not the manifest's part of its number.
    """
    if request.state_of is not None:
        return audit_state(store, instance, request.state_of)
    rows = [dict(row) for row in request.rows]
    if request.part is not None and not all(makes_a_correction(row) for row in rows):
        raise SetupError("an audit row names no correction this command can make")

    def act(bound: GraphStore) -> dict[str, Any]:
        if request.manifest is not None:
            return {"role": MANIFEST, "batch": request.batch, "manifest": request.manifest}
        audit = MemoryAudit(bound)
        if request.undo:
            return {"batch": request.batch, "undone": audit.undo(instance, request.batch)}
        parent = _manifest_of(bound, instance, request, delivery.request_id or "", rows)
        return {
            "role": PART,
            "parent": parent,
            "part": request.part,
            "digest": part_digest(rows),
            "batch": request.batch,
            "written": audit.apply(instance, rows, request.batch),
        }

    return once(store, instance, request, delivery, act)


def _manifest_of(
    store: GraphStore,
    instance: str,
    request: AuditCommand,
    request_id: str,
    rows: list[dict[str, Any]],
) -> str:
    """The parent request id of a part that is the kept manifest's part of its number, checked
    inside the part's own transaction before anything is written.

    Raises:
        SetupError: When the part's id names no kept manifest.
        MemoryConflict: When the parent is no audit manifest, or the part is not its part.
    """
    suffix = f"p{request.part or 0}"
    parent = request_id.removesuffix(suffix)
    manifest = kept(store, instance, parent, AUDIT) if request_id.endswith(suffix) else None
    if manifest is None:
        raise SetupError("an audit part needs its batch's kept manifest; nothing was applied")
    if manifest.get("role") != MANIFEST or manifest["batch"] != request.batch:
        raise MemoryConflict("this audit part's parent is not this batch's manifest")
    digests = cast(list[str], manifest["manifest"])
    number = request.part or 0
    if not 1 <= number <= len(digests) or digests[number - 1] != part_digest(rows):
        raise MemoryConflict("this audit part is not the kept manifest's part of that number")
    return parent


def audit_state(store: GraphStore, instance: str, request_id: str) -> dict[str, Any]:
    """A batch's kept manifest and each part's outcome, from the receipts alone, changing
    nothing. A part's receipt counts as applied only when it is this manifest's part: its role,
    parent, number and digest all match; any other receipt under the part's id is a conflict,
    neither applied nor free. A part with no receipt has no committed effect at the time of
    this read, which a part still in flight may yet change, so it is "no receipt yet".

    Raises:
        ReceiptUnknown: When the batch has no kept manifest: its state is unknown.
        MemoryConflict: When the id holds a receipt that is no audit manifest.
    """
    manifest = kept(store, instance, request_id, AUDIT)
    if manifest is None:
        raise ReceiptUnknown(
            "no kept manifest for this audit batch: its state is unknown, and nothing is applied "
            "by a lookup"
        )
    if manifest.get("role") != MANIFEST:
        raise MemoryConflict(f"request id {request_id} is not an audit batch's manifest")
    digests = cast(list[str], manifest["manifest"])
    parts: list[dict[str, Any]] = []
    for number, named in enumerate(digests, start=1):
        parts.append(_part_state(store, instance, (request_id, number, named)))
    return {"batch": manifest["batch"], "manifest": digests, "parts": parts}


def _part_state(store: GraphStore, instance: str, part: tuple[str, int, str]) -> dict[str, Any]:
    parent, number, digest = part
    try:
        result = kept(store, instance, f"{parent}p{number}", AUDIT)
    except MemoryConflict as exc:
        return {"part": number, "state": "conflict", "detail": str(exc)}
    if result is None:
        return {"part": number, "state": "no receipt yet"}
    mine = (result.get("role"), result.get("parent"), result.get("part"), result.get("digest"))
    if mine != (PART, parent, number, digest):
        detail = "the part's id holds a receipt that is not this manifest's part"
        return {"part": number, "state": "conflict", "detail": detail}
    return {"part": number, "state": "applied", "written": result["written"]}


def entity_command(
    store: GraphStore, instance: str, request: EntityRequest, delivery: Delivery
) -> dict[str, Any]:
    """An entity's status is a read; any other entity operation is one write, once."""
    if request.operation == "status":
        return entity_operation(CardGraph(store, card_policy()), instance, request)
    return once(
        store,
        instance,
        request,
        delivery,
        lambda s: entity_operation(CardGraph(s, card_policy()), instance, request),
    )


def card_command(
    engine: MemoryEngine, instance: str, request: CardRequest, delivery: Delivery
) -> dict[str, Any]:
    """One move of a card line, once; a read or a rebuild goes by the cards route."""
    policy = engine.card_graph.policy
    if request.operation == "read" or request.rebuild:
        raise SetupError("a card read or rebuild goes by the cards route")
    return once(
        engine.store,
        instance,
        request,
        delivery,
        lambda s: card_operation(CardGraph(s, policy), instance, request),
    )


def loop_command(store: GraphStore, instance: str, request: LoopCommand) -> dict[str, Any]:
    """One loop check read for the bearer; the report itself is written by the client.

    Raises:
        SetupError: When a span read has no start or end.
    """
    graph = LoopGraph(store, instance)
    if request.read == "notes":
        return {"notes": graph.notes(list(request.ids))}
    if request.start is None or request.end is None:
        raise SetupError("a loop check span needs its start and end")
    span = Span(label="", start=request.start, end=request.end, session=request.session)
    return {"rows": graph.span_rows(request.read, span)}


def image_command(
    engine: MemoryEngine,
    instance: str,
    request: ImageCommand,
    delivery: Delivery,
    max_request_bytes: int,
) -> dict[str, Any]:
    """A picture record read; one link, unlink or description, once; or a picture published
    once from a whole upload. A replaced picture's file no one holds any more is removed only
    after the records that let it go are committed: a crash between leaves a file no record
    names, never a record without its file.

    Raises:
        SetupError: When this service keeps no pictures, or the action misses an argument.
    """
    pictures = engine.pictures
    if pictures is None:
        raise SetupError("this memory service keeps no pictures: its picture folder is not set")
    if request.action in ("add", "replace", "rekind", "discard"):

        def change() -> dict[str, Any]:
            if request.action in ("add", "replace"):
                return _publish(
                    engine.store, pictures, (instance, request), delivery, max_request_bytes
                )
            return _change_file(engine.store, pictures, (instance, request), delivery)

        if delivery.resolve:
            return change()  # a lookup reads the stored receipt alone: no file, no lock
        with pictures.files.locked():
            return change()
    args = argparse.Namespace(**request.model_dump(), out=None, file=None)
    if request.action in ("show", "list", "find"):
        return image_action(args, pictures, instance)
    pictures.ensure_schema()

    def act(bound: GraphStore) -> dict[str, Any]:
        records = ImageRecords(bound, pictures.policy, pictures.encoder, pictures.speech)
        return image_action(args, records, instance)

    return once(engine.store, instance, request, delivery, act)


def _change_file(
    store: GraphStore,
    pictures: ImageRecords,
    asked: tuple[str, ImageCommand],
    delivery: Delivery,
) -> dict[str, Any]:
    """A kind change or a discard, which moves or lets go of a file: the plan is kept with the
    request's receipt before any file is touched; a kind change writes the new file, then commits
    the record in one transaction. Every answer, a finish or a replay included, names the file
    it released, which is removed only once no record anyone holds names it, so an interruption
    converges and a file another holder needs stays.

    Raises:
        SetupError: When the id, the reason or a rekind's kind is missing.
    """
    instance, request = asked
    if request.id is None or request.reason is None:
        raise SetupError(f"image {request.action} needs --id and --reason")
    if request.action == "rekind" and request.kind is None:
        raise SetupError("image rekind needs --kind")
    image_id, reason, kind = request.id, request.reason, request.kind or ""

    def job() -> ModelJob:
        # Read before anything is reserved: what the change will do.
        if request.action == "rekind":
            plan = pictures.rekind_plan(instance, image_id, kind)
        else:
            plan = {"image": image_id}

        def draft(pinned: dict[str, Any], part: int) -> dict[str, Any]:
            if request.action == "rekind":
                pictures.stage_rekind(pinned["plan"])
            return {}

        def commit(
            bound: GraphStore, pinned: dict[str, Any], parts: list[dict[str, Any]]
        ) -> dict[str, Any]:
            records = ImageRecords(bound, pictures.policy, pictures.encoder, pictures.speech)
            if request.action == "rekind":
                return records.commit_rekind(pinned["plan"], reason)
            records.removals = []
            let_go = records.discard(instance, image_id, reason)
            released = records.removals[0] if records.removals else None
            return {**let_go, "released": released}

        model = digest(pictures.policy.model_dump(mode="json"))
        return ModelJob(model, lambda: {"plan": plan}, draft, commit)

    result = model_command(store, instance, request, delivery, job)
    released = result.get("released")
    if isinstance(released, str) and not delivery.resolve:
        pictures.release(released)
    return result


def _publish(
    store: GraphStore,
    pictures: ImageRecords,
    asked: tuple[str, ImageCommand],
    delivery: Delivery,
    max_request_bytes: int,
) -> dict[str, Any]:
    instance, request = asked
    if delivery.resolve:
        # A publish is looked up by its request id alone: the client may no longer hold the
        # file, the upload id or the paste it came from. Nothing is staged or removed here.
        found = kept(store, instance, delivery.request_id or "", type(request).__name__)
        if found is None or "sha256" not in found:
            raise ReceiptUnknown("no picture was published under this request id")
        return found
    if request.upload is None or request.sha256 is None:
        raise SetupError(f"image {request.action} publishes an upload: it needs its id and sha256")
    if request.action == "add" and request.kind is None:
        raise SetupError("image add needs --kind")
    if request.action == "replace" and request.id is None:
        raise SetupError("image replace needs --id")
    uploads = Uploads(pictures.policy, max_request_bytes)
    pictures.ensure_schema()
    removals: list[str] = []

    def act(bound: GraphStore) -> dict[str, Any]:
        data = uploads.complete(instance, request.upload or "", request.sha256 or "")
        records = ImageRecords(bound, pictures.policy, pictures.encoder, pictures.speech)
        records.removals = removals
        description = request.description or ""
        if request.action == "replace":
            return records.replace(instance, request.id or "", data, description, request.origin)
        return records.add(
            instance,
            data,
            request.kind or "",
            description,
            request.origin,
            request.session,
            request.shared_with,
        )

    result = once(store, instance, request, delivery, act)
    for path in removals:
        pictures.release(path)
    uploads.discard(instance, request.upload)
    return result
