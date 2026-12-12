"""The client side of transcript submission: send what was read here, in bounded parts, each
under an id bound to the instance, the operation and the part's content.

A part is sent once. When its answer is lost or doubtful, its state is read with a lookup that
applies nothing, and the part is never sent again on its own: an accepted part waits for an
explicit ``--finish``, a part the service never received waits for the same command to be run
again, and an unknown one for ``--finish``, which looks every part up before it sends anything.
"""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from pydantic import JsonValue, ValidationError

from anamnema.archive_models import Record, Snapshot, canonical, digest
from anamnema.capture_cli import CaptureInput
from anamnema.chunks import Chunk
from anamnema.extraction_config import ExtractionConfig
from anamnema.local_journal import LocalJournal
from anamnema.marked_capture import CaptureMark, owner_turns
from anamnema.memory_client import MemoryClient, NoRecord, NotSent, Refused, Unresolved, Write
from anamnema.note_echo import moment
from anamnema.notes_policy import NotesPolicy
from anamnema.notes_response import Response
from anamnema.processing import Window, prepare
from anamnema.service_protocol import MODEL_JOBS
from anamnema.setup_config import SetupError
from anamnema.speech_policy import SpeechPolicy
from anamnema.transcript_results import (
    ArchiveResult,
    CaptureResult,
    ChunkResult,
    CompleteResult,
    GrowthResult,
    ManifestPartResult,
    RouteResult,
    WebResult,
    WindowResult,
)
from anamnema.web_jobs import WebFactsFile
from anamnema.web_store import WebStorePolicy, file_stored, set_aside

FINISH = "run the same command with --finish: it looks each part up before it sends anything"
AGAIN = (
    "run the same command again: the service has no record of it, and it is sent under the same id"
)


def part_id(instance: str, operation: str, body: dict[str, Any]) -> str:
    """A part's id: its instance, operation and normalized content, so the same part is always
    the same request and another part never is."""
    payload = canonical({"instance": instance, "operation": operation, "body": body})
    return hashlib.sha256(payload).hexdigest()[:32]


def fits(body: dict[str, Any], max_bytes: int) -> bool:
    """Whether ``body``, encoded as the client sends it, is within ``max_bytes``."""
    return len(json.dumps(body).encode("utf-8")) <= max_bytes


Route = tuple[str, type[RouteResult]]


def send_part(
    client: MemoryClient, route: Route, body: dict[str, Any], request_id: str, finish: bool
) -> dict[str, Any]:
    """One part, sent once: its result, checked against the route's result schema, or what
    holds it and the one way on. An answer that is not that result is held as unknown, never
    taken as stored.

    Raises:
        NotSent: When nothing was sent.
        SetupError: When the service refused the part before accepting it.
    """
    client.require(MODEL_JOBS)
    path, schema = route
    if finish:
        found = _state(client, route, body, request_id)
        if found is None:
            return _checked(client.write(path, body, Write(request_id)), schema, request_id)
        if found.get("state") == "accepted":
            done = client.write(path, body, Write(request_id, finish=True))
            return _checked(done, schema, request_id)
        return found
    try:
        return _checked(client.write(path, body, Write(request_id)), schema, request_id)
    except NotSent:
        raise
    except Unresolved as exc:
        found = _state(client, route, body, request_id)
        if found is None:
            return _held(request_id, "not_received", str(exc), AGAIN)
        return _settled(found, request_id, str(exc))
    except SetupError as exc:
        found = _state(client, route, body, request_id)
        if found is None:
            raise  # refused before it was accepted: a definitive answer
        return _settled(found, request_id, str(exc))


def _checked(answer: dict[str, Any], schema: type[RouteResult], request_id: str) -> dict[str, Any]:
    """The answer when it is the route's result; otherwise held as unknown, so nothing that
    waits on it is taken as stored."""
    try:
        schema.model_validate(answer)
    except ValidationError:
        why = f"the service's answer is not a {schema.__name__}; it is not taken as stored"
        return _held(request_id, "unknown", why, FINISH)
    return answer


def _state(
    client: MemoryClient, route: Route, body: dict[str, Any], request_id: str
) -> dict[str, Any] | None:
    """The part's state read by a lookup that applies nothing; None when the service had no
    record of it when it looked."""
    path, schema = route
    try:
        found = client.write(path, body, Write(request_id, resolve=True))
    except NoRecord:
        return None
    except SetupError as exc:
        return _held(request_id, "unknown", str(exc), FINISH)
    state, result = found.get("state"), found.get("result")
    if state == "stored" and isinstance(result, dict):
        return _checked({**result, "replayed": True}, schema, request_id)
    if state == "accepted":
        return {"state": "accepted"}
    return _held(request_id, "unknown", "the lookup gave no known state", FINISH)


def _settled(found: dict[str, Any], request_id: str, why: str) -> dict[str, Any]:
    if found.get("state") == "accepted":
        return _held(request_id, "accepted", why, FINISH)
    return found


def _held(request_id: str, state: str, why: str, way: str) -> dict[str, Any]:
    return {"held": state, "reason": why, "request_id": request_id, "next": way}


def record_body(record: Record) -> dict[str, Any]:
    return {
        "instance": record.instance,
        "substrate": record.substrate,
        "session": record.session,
        "kind": record.kind,
        "timestamp": record.timestamp,
        "source_line": record.source_line,
        "source": record.source,
    }


def record_plan(records: list[Record], batch_size: int, max_bytes: int) -> list[list[Record]]:
    """The records in batches of at most ``batch_size`` and ``max_bytes`` encoded, in their own
    order, each record once.

    Raises:
        NotSent: When a single record is over the byte bound on its own.
    """
    unique = list({record.identity: record for record in records}.values())
    batches: list[list[Record]] = []
    batch: list[Record] = []
    for record in unique:
        if not fits({"records": [record_body(record)]}, max_bytes):
            raise NotSent(
                f"record {record.identity} is over the service's request bound on its own "
                f"({max_bytes} bytes); nothing was sent"
            )
        grown = {"records": [record_body(r) for r in (*batch, record)]}
        if batch and (len(batch) >= batch_size or not fits(grown, max_bytes)):
            batches.append(batch)
            batch = []
        batch.append(record)
    if batch:
        batches.append(batch)
    return batches


def archive_records(
    client: MemoryClient,
    journal: LocalJournal,
    records: list[Record],
    settings: tuple[int, bool],
) -> dict[str, Any]:
    """Archive the records through the service in bounded batches. The plan (each batch's
    record identities and id) is kept in the journal the first time and reused on every retry
    of the same records, so a retry sends the very same batches under the very same ids."""
    batch_size, finish = settings
    if not records:
        return {"batches": 0, "records": 0, "held": []}
    instance = records[0].instance
    if any(record.instance != instance for record in records):
        raise NotSent("the records name more than one assistant; nothing was sent")
    service = client.service
    by_identity = {record.identity: record for record in records}
    known: list[JsonValue] = [*sorted(by_identity)]
    scope: list[JsonValue] = ["archive-records", digest(known)]

    def plan(entry: dict[str, Any]) -> dict[str, Any]:
        if "batches" in entry:
            return entry
        batches = record_plan(records, batch_size, service.max_request_bytes)
        return {
            "batches": [
                {
                    "id": part_id(
                        instance, "archive-records", {"records": [record_body(r) for r in batch]}
                    ),
                    "records": [record.identity for record in batch],
                }
                for batch in batches
            ],
            "done": [],
        }

    entry = journal.update(instance, scope, plan)
    held: list[dict[str, Any]] = []
    for batch in entry["batches"]:
        if batch["id"] in entry["done"]:
            continue
        body = {"records": [record_body(by_identity[i]) for i in batch["records"]]}
        answer = send_part(
            client, (service.archive_records_path, ArchiveResult), body, batch["id"], finish
        )
        if "held" in answer:
            held.append(answer)
            continue
        journal.update(
            instance, scope, lambda e, r=batch["id"]: {**e, "done": sorted({*e["done"], r})}
        )
    return {"batches": len(entry["batches"]), "records": len(by_identity), "held": held}


def archive_snapshot(
    client: MemoryClient,
    journal: LocalJournal,
    snapshot: Snapshot,
    settings: tuple[int, bool],
) -> dict[str, Any]:
    """The snapshot's records archived in bounded batches, then its completion receipt asked of
    the service, which keeps it only when its archive holds exactly these records. A held batch
    or a held completion is reported in ``held``."""
    records = list({row.identity: row for row in snapshot.records}.values())
    archived = archive_records(client, journal, records, settings)
    if archived["held"] or not records:
        return archived
    first = records[0]
    session = {"substrate": first.substrate, "session": first.session}
    named: list[JsonValue] = [record.identity for record in records]
    manifest = digest(named)
    batch_size, finish = settings
    parts = manifest_parts(client, {**session, "manifest": manifest}, named, batch_size)
    for index, identities in enumerate(parts):
        body = {**session, "manifest": manifest, "part": index, "identities": identities}
        request_id = part_id(first.instance, "archive-manifest", body)
        route = (client.service.archive_manifest_path, ManifestPartResult)
        staged = send_part(client, route, body, request_id, finish)
        if "held" in staged:
            return {**archived, "held": [staged]}
    body = {
        **session,
        "source_sha256": snapshot.sha256,
        "closed": snapshot.closed,
        "last_line": max(record.source_line for record in records),
        "manifest": manifest,
        "records": len(named),
        "parts": len(parts),
    }
    request_id = part_id(first.instance, "archive-complete", body)
    route = (client.service.archive_complete_path, CompleteResult)
    done = send_part(client, route, body, request_id, finish)
    if "held" in done:
        return {**archived, "held": [done]}
    return {**archived, "receipt": done["receipt"]}


def manifest_parts(
    client: MemoryClient, key: dict[str, JsonValue], named: list[JsonValue], count: int
) -> list[list[JsonValue]]:
    """The snapshot's record identities in order, cut into parts of at most ``count`` whose
    encoded request stays within the service's request bound.

    Raises:
        NotSent: When a single identity does not fit a request.
    """
    limit = client.service.max_request_bytes
    parts: list[list[JsonValue]] = [[]]
    for identity in named:
        grown = [*parts[-1], identity]
        body: dict[str, JsonValue] = {**key, "part": len(parts), "identities": grown}
        if len(grown) > count or not fits(body, limit):
            if not parts[-1]:
                raise NotSent("a record identity does not fit one request; nothing was sent")
            parts.append([identity])
        else:
            parts[-1] = grown
    return parts


def mark_body(mark: CaptureMark) -> dict[str, Any]:
    return {
        "instance": mark.instance,
        "session": mark.session,
        "substrate": mark.substrate,
        "source_id": mark.source_id,
        "timestamp": mark.timestamp,
        "index": mark.index,
        "marker": mark.marker,
        "text": mark.text,
        "entity": mark.entity,
    }


def capture_parts(marks: tuple[CaptureMark, ...], max_bytes: int) -> list[list[CaptureMark]]:
    """The marks in parts under ``max_bytes`` encoded, every mark of one source record in the
    same part, since the service re-derives a record's marks whole.

    Raises:
        NotSent: When one record's marks are over the bound on their own.
    """
    records: dict[str, list[CaptureMark]] = {}
    for mark in marks:
        records.setdefault(mark.source_id, []).append(mark)
    parts: list[list[CaptureMark]] = []
    part: list[CaptureMark] = []
    for source, found in records.items():
        if not fits({"marks": [mark_body(m) for m in found]}, max_bytes):
            raise NotSent(
                f"the marks of record {source} are over the service's request bound on their "
                f"own ({max_bytes} bytes); nothing was sent"
            )
        grown = {"marks": [mark_body(m) for m in (*part, *found)]}
        if part and not fits(grown, max_bytes):
            parts.append(part)
            part = []
        part.extend(found)
    if part:
        parts.append(part)
    return parts


COUNTS = (
    "inserted",
    "already_present",
    "not_materialized",
    "placed_again",
    "topics_created",
    "topic_joins",
)


def capture(
    client: MemoryClient,
    journal: LocalJournal,
    prepared: CaptureInput,
    settings: tuple[int, bool, bool],
) -> dict[str, Any]:
    """``capture --apply`` through the service: the snapshot's records archived first, then the
    marks in parts, each part once per id. A held record batch stops before any mark is sent."""
    batch_size, finish, grow = settings
    archived = archive_snapshot(client, journal, prepared.snapshot, (batch_size, finish))
    report: dict[str, Any] = {
        "mode": "apply",
        "marks": len(prepared.marks),
        "notes_model_calls": 0,
        "source_marks_digest": digest([mark.id for mark in prepared.marks]),
        "source_sha256": prepared.snapshot.sha256,
        "whole": prepared.whole,
        "last_turn": prepared.last_turn,
        "selection_pinned": prepared.selection is not None,
        "archive": archived,
        **{key: 0 for key in COUNTS},
        "note_ids": [],
        "lesson_notes": [],
        "graph_written": False,
        "held": list(archived["held"]),
        # Without a growth judge nothing is grown; the key stays, as the local capture gives it.
        "card_growth": [],
    }
    if archived["held"]:
        return {**report, "status": "partial", "sources_verified": False}
    instance = prepared.marks[0].instance
    for part in capture_parts(prepared.marks, client.service.max_request_bytes):
        body = {"marks": [mark_body(mark) for mark in part]}
        request_id = part_id(instance, "capture", body)
        answer = send_part(
            client, (client.service.capture_path, CaptureResult), body, request_id, finish
        )
        if "held" in answer:
            report["held"].append(answer)
            continue
        if not answer.get("replayed"):
            written = answer.get("inserted") or answer.get("topic_joins")
            report["graph_written"] = bool(
                report["graph_written"] or written or answer.get("topics_created")
            )
        for key in COUNTS:
            report[key] += int(answer.get(key, 0))
        report["note_ids"] += list(answer.get("note_ids", []))
        report["lesson_notes"] += list(answer.get("lesson_notes", []))
    complete = not report["held"]
    if complete and grow:
        # Asked for explicitly: run on the service, and a step held back keeps the run partial.
        report["card_growth"] = grow_through_service(client, prepared, finish)
        complete = report["card_growth"]["status"] == "complete"
    return {
        **report,
        "status": "complete" if complete else "partial",
        "sources_verified": not report["held"],
    }


def growth_turns(prepared: CaptureInput) -> tuple[list[dict[str, Any]], int]:
    """The captured turns whose marks name a card: each turn's owner prompt record and the
    conversation records after it up to its last marked one, with its marks; and how many
    marks no owner prompt opened."""
    opened = owner_turns(prepared.snapshot, prepared.policy, prepared.speech)
    order = [r.identity for r in prepared.snapshot.records if r.kind == "conversation"]
    turns: dict[str, list[CaptureMark]] = {}
    alone = 0
    for mark in prepared.marks:
        if not mark.entity:
            continue
        owner = opened.get(mark.source_id)
        if owner is None:
            alone += 1
            continue
        turns.setdefault(owner[0], []).append(mark)
    found: list[dict[str, Any]] = []
    for owner, marks in turns.items():
        last = max(order.index(mark.source_id) for mark in marks)
        span = order[order.index(owner) : last + 1]
        found.append({"span": span, "marks": [mark_body(mark) for mark in marks]})
    return found, alone


def grow_through_service(
    client: MemoryClient, prepared: CaptureInput, finish: bool
) -> dict[str, Any]:
    """Card growth asked of the service for the captured turns, each turn its own part; what
    the service refuses or holds is reported, never dropped."""
    turns, alone = growth_turns(prepared)
    report: dict[str, Any] = {"turns": len(turns), "no_owner_prompt": alone, "outcomes": []}
    if not turns:
        return {**report, "status": "complete"}
    instance = prepared.marks[0].instance
    held: list[dict[str, Any]] = []
    for turn in turns:
        body = {"turns": [turn]}
        if not fits(body, client.service.max_request_bytes):
            held.append({"held": "not_sent", "reason": "the turn is over the request bound"})
            continue
        request_id = part_id(instance, "capture-growth", body)
        try:
            answer = send_part(
                client, (client.service.capture_growth_path, GrowthResult), body, request_id, finish
            )
        except SetupError as exc:
            held.append({"held": "refused", "reason": str(exc), "request_id": request_id})
            continue
        if "held" in answer:
            held.append(answer)
            continue
        report["outcomes"] += answer.get("outcomes", [])
        if answer.get("stale_turns"):
            held.append({"held": "stale", "turns": answer["stale_turns"]})
    return {**report, "held": held, "status": "partial" if held else "complete"}


class RemoteResults:
    """Chunk results kept by the memory service, for an extraction that runs its model here.
    A validated answer is written to the local outbox before it is sent, so a lost reply or a
    restart sends that answer again under its id and never asks the model again."""

    def __init__(
        self,
        client: MemoryClient,
        journal: LocalJournal,
        policies: tuple[ExtractionConfig, NotesPolicy, SpeechPolicy],
        finish: bool,
    ) -> None:
        self.client, self.journal, self.finish = client, journal, finish
        self.config, self.notes, self.speech = policies

    def load(self, selector: dict[str, JsonValue], chunk: Chunk) -> dict[str, Any] | None:
        """The saved result: from the service, or sent first from the outbox."""
        found = self._read(selector)
        if found is not None:
            return found
        waiting = self._outbox(selector, None).get("answer")
        if waiting is None:
            return None
        self._send(selector, str(waiting))
        return self._read(selector)

    def _read(self, selector: dict[str, JsonValue]) -> dict[str, Any] | None:
        """The saved result as the service revalidates it against the chunk it rebuilds."""
        body = {key: selector[key] for key in ("substrate", "session", "window", "run", "chunk")}
        path = self.client.service.chunk_read_path
        found = self.client.read(path, {**body, "selector": selector["_id"]})
        return {"notes": found.get("notes") or []} if found.get("found") else None

    def save(
        self, selector: dict[str, JsonValue], chunk: Chunk, answer: Response, attempt: str
    ) -> bool:
        normalized = canonical(answer.model_dump(mode="json")).decode("utf-8")
        self._outbox(selector, normalized)
        return self._send(selector, normalized)

    def attempt(self, document: dict[str, JsonValue]) -> None:
        """The local run's progress, kept here: it never proves the service stored anything."""
        scope: list[JsonValue] = [
            "extraction-attempt",
            document.get("session"),
            document.get("run"),
            document["_id"],
        ]
        self.journal.update(str(document.get("instance")), scope, lambda _: dict(document))

    def _outbox(self, selector: dict[str, JsonValue], answer: str | None) -> dict[str, Any]:
        """The outbox entry of one chunk, written when ``answer`` is given. It holds the ids and
        the validated answer, never the chunk's input text."""
        keep = {key: selector[key] for key in ("substrate", "session", "window", "run", "chunk")}

        def change(entry: dict[str, Any]) -> dict[str, Any]:
            if answer is None:
                return entry
            return {**entry, **keep, "selector": selector["_id"], "answer": answer}

        scope: list[JsonValue] = ["extraction-outbox", selector["_id"]]
        return self.journal.update(str(selector["instance"]), scope, change)

    def _send(self, selector: dict[str, JsonValue], answer: str) -> bool:
        body = {
            **{key: selector[key] for key in ("substrate", "session", "window", "run", "chunk")},
            "selector": selector["_id"],
            "answer": answer,
        }
        if not fits(body, self.client.service.max_request_bytes):
            raise NotSent("a chunk result is over the service's request bound; nothing was sent")
        path, request_id = self.client.service.chunk_path, str(selector["_id"])
        sent = send_part(self.client, (path, ChunkResult), body, request_id, self.finish)
        if "held" in sent:
            raise SetupError(
                f"chunk result {request_id} is {sent['held']}: {sent['next']}; the answer is "
                "kept in the local outbox"
            )
        return bool(sent.get("created"))


Deliveries = Callable[[str], list[dict[str, Any]]]


def store_windows(
    client: MemoryClient,
    journal: LocalJournal,
    snapshot: Snapshot,
    settings: tuple[str, int, bool],
    deliveries: Deliveries | None = None,
) -> dict[str, Any]:
    """``store --apply`` through the service: the snapshot's records archived first, then one
    request per closed window, named by its key and ``run``. The service rebuilds each window
    from its own archive, so a held record batch stops before any window is sent. With
    ``deliveries`` (this machine's hook log), each window carries the deliveries inside it.

    Raises:
        NotSent: When the snapshot holds no closed window.
    """
    run, batch_size, finish = settings
    windows = prepare(snapshot).windows
    if not windows:
        raise NotSent("no closed stretches to store; an open tail is not a completed input")
    archived = archive_snapshot(client, journal, snapshot, (batch_size, finish))
    report: dict[str, Any] = {"mode": "apply", "archive": archived, "windows": [], "held": []}
    if archived["held"]:
        return {**report, "status": "partial", "held": list(archived["held"])}
    for window in windows:
        boundary = window.boundary
        body: dict[str, Any] = {
            "substrate": boundary.substrate,
            "session": boundary.session,
            "window": window.report()["key"],
            "run": run,
        }
        inside = window_deliveries(window, deliveries)
        if inside:
            body["deliveries"] = inside
        request_id = part_id(boundary.instance, "store-window", body)
        answer = send_part(
            client, (client.service.store_window_path, WindowResult), body, request_id, finish
        )
        if "held" in answer:
            report["held"].append(answer)
            continue
        report["windows"].append(
            {key: value for key, value in answer.items() if key not in ("request_id", "state")}
        )
    return {**report, "status": "partial" if report["held"] else "complete"}


INVALID_INPUT = frozenset({400, 422})
WEB_COUNTS = ("notes", "already_stored", "repeats", "deferred", "outdated", "undecided")


def web_store_files(
    client: MemoryClient,
    files: list[Path],
    policy: WebStorePolicy,
    settings: tuple[str, bool],
) -> dict[str, Any]:
    """``web-store`` through the service: each facts file once per id. A file moves to the
    stored folder only on a confirmed stored answer, and to the stuck folder only when its input
    is wrong in itself: invalid here, over the request bound on its own, or refused by the
    service as invalid. An outage or an unknown outcome leaves it waiting and ends the run."""
    instance, finish = settings
    totals: dict[str, Any] = {"files": 0, "refused": 0, **{key: 0 for key in WEB_COUNTS}}
    held: list[dict[str, Any]] = []
    for path in files:
        try:
            text = path.read_text(encoding="utf-8")
            # JSON mode: a file's lists stand for the typed file's tuples, as on the service.
            WebFactsFile.model_validate_json(text)
            kept = json.loads(text)
        except (ValueError, UnicodeDecodeError) as exc:
            set_aside(path, policy, f"{type(exc).__name__}: {exc}")
            totals["refused"] += 1
            continue
        body = {"file": kept}
        if not fits(body, client.service.max_request_bytes):
            set_aside(path, policy, "over the service's request bound on its own")
            totals["refused"] += 1
            continue
        request_id = part_id(instance, "web-store", body)
        try:
            answer = send_part(
                client, (client.service.web_store_path, WebResult), body, request_id, finish
            )
        except Refused as exc:
            if exc.status in INVALID_INPUT:
                set_aside(path, policy, str(exc))
                totals["refused"] += 1
                continue
            held.append(_held(request_id, "refused", str(exc), AGAIN))
            continue
        except SetupError as exc:
            # The service out of reach or its answer unknown: the file waits for the next run.
            held.append(_held(request_id, "unknown", str(exc), AGAIN))
            break
        if "held" in answer:
            held.append(answer)
            continue
        file_stored(path, policy)
        totals["files"] += 1
        for key in WEB_COUNTS:
            totals[key] += int(answer.get(key) or 0)
    return {**totals, "held": held, "status": "partial" if held else "complete"}


def window_deliveries(window: Window, deliveries: Deliveries | None) -> list[dict[str, Any]]:
    """The hook deliveries inside ``window``'s time span, as the service takes them: the time
    and the notes shown, oldest first. Nothing else of the log leaves this machine."""
    if deliveries is None:
        return []
    stamps = [at for record in window.records if (at := moment(record.timestamp)) is not None]
    if not stamps:
        return []
    first, last = min(stamps), max(stamps)
    inside: list[dict[str, Any]] = []
    for row in deliveries(window.boundary.session):
        at, notes = moment(row.get("at")), row.get("notes")
        if at is None or not first <= at <= last or not isinstance(notes, list) or not notes:
            continue
        shown = [str(note) for note in cast(list[object], notes)]
        inside.append({"at": str(row["at"]), "notes": shown})
    return sorted(inside, key=lambda row: row["at"])
