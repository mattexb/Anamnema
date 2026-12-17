"""Typed memory commands that go through the memory service and open no store.

Each command sends its own arguments to the service the hooks use, with this instance's bearer,
and prints what the service answers: the same object the command printed when it ran on the
stores. Local files stay here: a check file is read and validated before it is sent, and the
review pace record is written only after the service applied the check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from pydantic import ValidationError

from anamnema import remember_background, review_pace
from anamnema.archive_access import keyring_secret
from anamnema.briefing_builder import kept, rebuild_request, saved
from anamnema.briefing_cli import brief_request
from anamnema.briefing_files import BriefFiles, brief_file_policy
from anamnema.briefing_render import RenderedBrief
from anamnema.briefing_select import brief_selector
from anamnema.capture_cli import prepare_capture
from anamnema.card_cli import card_request, entity_request
from anamnema.decide_cli import decision_args
from anamnema.graph_corrections import check_fingerprint
from anamnema.identity_boot import export_boot
from anamnema.ingest_config import archive_settings
from anamnema.lesson_cli import ROUTES
from anamnema.local_journal import LocalJournal, journal_root
from anamnema.loop_check import Span
from anamnema.loop_cli import run_loop_check
from anamnema.manual_memory import ADVICE_KINDS
from anamnema.memory_audit import corrections, counted, part_digest
from anamnema.memory_client import (
    MemoryClient,
    NoRecord,
    NotSent,
    Unresolved,
    Write,
    new_request_id,
)
from anamnema.memory_models import Correction
from anamnema.note_echo import hook_deliveries
from anamnema.picture_transfer import picture
from anamnema.service_config import ServiceSettings, load_service
from anamnema.service_protocol import (
    CHECK_SERVER_MODEL,
    CONCEPT_REVIEW,
    GRAPH_COMMANDS,
    MODEL_JOBS,
    REMEMBER_ONCE,
    REWORD_ONCE,
    UNMERGE_ONCE,
)
from anamnema.setup_config import SetupError, load_config
from anamnema.subjects import Resolved
from anamnema.substrates.claude import ClaudeAdapter
from anamnema.transcript_client import capture, store_windows, web_store_files
from anamnema.turn_cli import run_turn
from anamnema.web_store import waiting_files, web_store_policy

REMOTE_COMMANDS = frozenset(
    {
        "concept",
        "search",
        "source",
        "history",
        "unmerge",
        "check",
        "reword",
        "remember",
        "decide",
        "entities",
        "card",
        "lesson",
        "lesson-against",
        "fit",
        "project",
        "rating",
        "lessons-stopped",
        "reword-lesson",
        "retire-lesson",
        "settle-lesson",
        "lesson-rules",
        "identity",
        "clean",
        "audit",
        "turn",
        "loop-check",
        "image",
        "build-cards",
        "build-lessons",
    }
)
# A check runs with the models the service was started with, and a remember or decide leaves
# its model steps to the finishing chain; a local model file cannot travel.
LOCAL_MODELS = ("card_model_file", "lesson_model_file")
CONCEPT_FIELDS = (
    "status",
    "show",
    "confirm",
    "fix",
    "merge",
    "drop",
    "into",
    "reason",
    "definition",
    "aliases",
    "alias",
    "write_suffixes",
    "operators",
)


GRAPH_COMMAND_NAMES = (
    "entities",
    "card",
    "lesson-against",
    "fit",
    "project",
    "rating",
    "lessons-stopped",
    "reword-lesson",
    "retire-lesson",
    "settle-lesson",
    "lesson-rules",
    "identity",
    "clean",
    "audit",
    "turn",
    "loop-check",
    "image",
)


def add_link_entities(parser: argparse.ArgumentParser) -> None:
    """``anamnema link-entities``: link due notes to entities on the service; dry-run default."""
    parser.add_argument("--instance", required=True)
    for option in (
        "config",
        "archive-config",
        "memory-config",
        "extraction-config",
        "entity-config",
        "speech-config",
    ):
        parser.add_argument(f"--{option}", type=Path)
    parser.add_argument("--model-file", type=Path)
    parser.add_argument("--service-config", type=Path)
    parser.add_argument("--limit", type=int, default=100)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--request-id",
        help="look up the apply sent under this id; nothing is done again",
    )
    parser.add_argument(
        "--finish",
        action="store_true",
        help="with --request-id: finish an apply the service accepted and did not finish",
    )


def client_for(args: argparse.Namespace) -> MemoryClient:
    """This instance's client: the service file's address and its access entry's bearer."""
    service = load_service(args.service_config)
    access = [a for a in service.access if a.instance == args.instance]
    if len(access) != 1:
        raise NotSent("memory service has no access entry for this instance; nothing was sent")
    setup, archive = load_config(args.config), archive_settings(args.archive_config)
    bearer = keyring_secret(setup, archive, access[0].entry, access[0].field)
    return MemoryClient(service, bearer)


# A build given a model file runs on this machine's model, as the finishing chain runs it; a
# build without one is a rebuild on the service's own model.


# An option naming this machine's model, judge or concept list: the service runs each job on
# what it was started with, so the option cannot travel; it is refused, never dropped.
LOCAL_OPTIONS = {
    "name-notes": (("--model-file", "model_file"),),
    "link-concepts": (("--model-file", "model_file"), ("--vocabulary", "vocabulary")),
    "link-entities": (("--model-file", "model_file"),),
    "merge-lessons": (("--lesson-model-file", "lesson_model_file"),),
    "build-cards": (("--card-model-file", "card_model_file"),),
    "build-lessons": (("--lesson-model-file", "lesson_model_file"),),
    "clean": (("--merge-model-file", "merge_model_file"),),
}


def refuse_local_options(args: argparse.Namespace) -> None:
    """Refuse an option the service cannot honour, before anything is opened or sent.

    Raises:
        NotSent: When the command is given a local model, judge or concept list.
    """
    given = [
        flag for flag, name in LOCAL_OPTIONS.get(args.command, ()) if getattr(args, name, None)
    ]
    if given:
        raise NotSent(
            f"{args.command} runs on the memory service's own models; {', '.join(given)} "
            "cannot travel to it (start serve with the model instead); nothing was sent"
        )


def through_service(args: argparse.Namespace) -> bool:
    """Whether this command goes through the service; one given a local model, judge or concept
    list is refused first.

    Raises:
        NotSent: When a local option is given.
        SetupError: When a name-notes sample is not positive.
    """
    refuse_local_options(args)
    if args.command in ("web-store", "link-concepts", "link-entities", "merge-lessons"):
        return True
    if args.command == "name-notes" and args.sample is not None and args.sample < 1:
        raise SetupError("--sample must be positive")
    if args.command in ("capture", "store", "name-notes"):
        # Reading, marking and naming previews stay here; an apply goes to the service.
        return bool(getattr(args, "apply", False))
    if args.command == "brief":
        # An apply is composed on the service, and a stored briefing is saved from it; the dry
        # run is local.
        return bool(getattr(args, "materialize", None)) or bool(getattr(args, "apply", False))
    return args.command in REMOTE_COMMANDS


def run_remote(args: argparse.Namespace, client: MemoryClient | None = None) -> dict[str, Any]:
    """One typed command through the service; ``client`` is given only by tests.

    Raises:
        NotSent: When the command does not go through the service.
    """
    if not through_service(args):
        raise NotSent(f"{args.command} does not go through the memory service (nothing was sent)")
    client = client or client_for(args)
    service = client.service
    command = str(args.command)
    if command == "concept":
        return _concept(args, client, service)
    if command == "search":
        return client.read(service.search_path, _search_body(args))
    if command == "source":
        return client.read(service.source_path, {"note": args.note, "raw": bool(args.raw)})
    if command == "history":
        return client.read(service.history_path, {"note": args.note})
    if command == "unmerge":
        client.require(UNMERGE_ONCE)
        write = Write(
            args.request_id or new_request_id(),
            resolve=args.request_id is not None,
            expect=("note", "undone"),
        )
        return client.write(
            service.unmerge_command_path, {"note": args.note, "reason": args.reason}, write
        )
    if command == "reword":
        client.require(REWORD_ONCE)
        write = Write(
            args.request_id or new_request_id(),
            resolve=args.request_id is not None,
            expect=("note", "reworded"),
        )
        body = {"note": args.note, "text": args.text, "reason": args.reason, "by": args.by}
        return client.write(service.reword_command_path, body, write)
    if command == "lesson":
        body = {"operation": "read", "lesson": args.lesson, "historical": bool(args.historical)}
        return client.read(service.lesson_path, {**body, "cwd": args.cwd})
    if command in ("build-cards", "build-lessons"):
        return _build(args, client, service)
    if command == "brief":
        return _brief(args, client, service)
    if command == "capture":
        journal = LocalJournal(journal_root(args.journal_dir))
        batch = archive_settings(args.archive_config).batch_size
        grow = getattr(args, "growth_judge_config", None) is not None
        return capture(client, journal, prepare_capture(args), (batch, bool(args.finish), grow))
    if command == "store":
        return _store(args, client)
    if command == "web-store":
        _refuse_local_merge(args, ())
        files = waiting_files(args.facts_dir)[: args.limit]
        return web_store_files(
            client, files, web_store_policy(), (str(args.instance), bool(args.finish))
        )
    if command == "merge-lessons":
        body = {
            "limit": args.limit,
            "groups": [list(group) for group in args.group],
            "apply": not args.dry_run,
        }
        if args.dry_run:
            return client.read(service.merge_lessons_path, body)
        return _model_write(args, client, service.merge_lessons_path, body, ("calls",))
    if command == "link-entities":
        if args.limit < 1:
            raise SetupError("--limit must be positive")
        body = {"limit": args.limit, "apply": bool(args.apply)}
        if not args.apply:
            return client.read(service.link_entities_path, body)
        return _model_write(args, client, service.link_entities_path, body, ("written",))
    if command == "link-concepts":
        body = {
            "pending": bool(args.pending),
            "no_fit": bool(args.no_fit),
            "notes": list(args.notes or ()),
            "status": bool(args.status),
            "limit": args.limit,
            "apply": bool(args.apply),
        }
        if not args.apply:
            return client.read(service.link_concepts_path, body)
        return _model_write(args, client, service.link_concepts_path, body, ("calls",))
    if command == "name-notes":
        body = {
            "notes": list(args.note or ()),
            "pending": bool(args.pending),
            "sample": args.sample,
            "seed": args.seed,
        }
        return _model_write(args, client, service.naming_path, body, ("stored", "calls"))
    if command in GRAPH_COMMAND_NAMES:
        client.require(GRAPH_COMMANDS)
        return _graph_command(args, client, service)
    if command in ("remember", "decide"):
        return _remember(args, client, service)
    return _check(args, client, service)


def _concept(
    args: argparse.Namespace, client: MemoryClient, service: ServiceSettings
) -> dict[str, Any]:
    body = {field: getattr(args, field) for field in CONCEPT_FIELDS}
    decision = any(body[d] for d in ("confirm", "fix", "merge", "drop"))
    if not decision:
        return client.read(service.concept_command_path, body)
    if not args.reason:
        raise SetupError("a review decision needs --reason: what it was judged on")
    client.require(CONCEPT_REVIEW)
    looked_up = args.request_id is not None
    write = Write(
        args.request_id or new_request_id(), resolve=looked_up, expect=("concept", "decision")
    )
    return client.write(service.concept_command_path, body, write)


def _search_body(args: argparse.Namespace) -> dict[str, Any]:
    facets: list[dict[str, str]] = []
    for value in args.facet:
        kind, separator, text = value.partition("=")
        if not separator or not kind or not text:
            raise SetupError("facet must be an explicit kind=value pair")
        facets.append({"kind": kind, "value": text})
    body: dict[str, Any] = {"question": args.question, "facets": facets, "page": args.page}
    if args.at is not None:
        body["at"] = _past(args.at).isoformat()
    return body


def _past(value: str) -> datetime:
    """``search --at``: an ISO time with its offset, so it is never read in an unstated zone."""
    try:
        moment = datetime.fromisoformat(value)
    except ValueError as exc:
        raise SetupError("--at must be an ISO time") from exc
    if moment.tzinfo is None:
        raise SetupError("--at needs its offset, e.g. 2026-11-01T09:00+01:00")
    return moment


def _check(
    args: argparse.Namespace, client: MemoryClient, service: ServiceSettings
) -> dict[str, Any]:
    """The check file is read and validated here; only its content is sent, once."""
    given = [f"--{name.replace('_', '-')}" for name in LOCAL_MODELS if getattr(args, name)]
    if given:
        raise NotSent(
            f"{', '.join(given)}: a check runs with the memory service's own models; "
            "a local model file cannot be used through it (nothing was sent)"
        )
    try:
        with args.file.open("rb") as stream:
            raw = stream.read(service.max_request_bytes + 1)
        if len(raw) > service.max_request_bytes:
            raise SetupError("correction file exceeds configured request bound")
        correction = Correction.model_validate_json(raw)
    except (OSError, ValidationError) as exc:
        raise SetupError(
            f"correction file cannot be read/validated ({type(exc).__name__})"
        ) from exc
    client.require(CHECK_SERVER_MODEL)
    hint = (
        f"read it with `anamnema history --note {correction.note}` (check {correction.id}); "
        "the same check file sent again applies nothing twice"
    )
    try:
        result = client.write(
            service.check_command_path,
            correction.model_dump(mode="json", exclude_none=True),
            Write(None, state_hint=hint, expect=("check", "note", "applied")),
        )
        if (
            result["check"] != correction.id
            or result["note"] != correction.note
            or type(result["applied"]) is not bool
        ):
            raise Unresolved(f"outcome unknown (inconsistent check reply); {hint}")
    except Unresolved:
        if not _recorded_check(client, args.instance, correction):
            raise
        # History proves the vote is present, not whether this attempt added it or
        # whether derived work finished. Do not refresh review pace on a possible replay.
        return {
            "check": correction.id,
            "note": correction.note,
            "recorded": True,
            "reconciled": "history",
            "applied": None,
            "rebuilds": "unknown",
        }
    if args.state_dir is not None and result.get("applied"):
        review_pace.record_verdict(args.state_dir, str(result["note"]))
    return result


def _recorded_check(client: MemoryClient, instance: str, correction: Correction) -> bool:
    """One authenticated read after an uncertain write. An id alone can name other content."""
    try:
        checks: object = client.read(client.service.history_path, {"note": correction.note}).get(
            "checks"
        )
    except SetupError:
        return False
    if not isinstance(checks, list):
        return False
    events = [cast(dict[str, object], e) for e in cast(list[object], checks) if isinstance(e, dict)]
    matches = [event for event in events if event.get("id") == correction.id]
    return (
        len(matches) == 1
        and matches[0].get("instance") == instance
        and matches[0].get("note") == correction.note
        and matches[0].get("fingerprint") == check_fingerprint(correction)
    )


def _remember(
    args: argparse.Namespace, client: MemoryClient, service: ServiceSettings
) -> dict[str, Any]:
    """A handwritten entry, or a decision written as one, sent once; or the lookup or finish of
    an earlier request by its id."""
    given = [f"--{name.replace('_', '-')}" for name in LOCAL_MODELS if getattr(args, name, None)]
    if given:
        raise NotSent(
            f"{', '.join(given)}: a {args.command} through the memory service links and places "
            "advice on the service's models and leaves card rebuilds to the finishing chain; a "
            "local model file cannot be used through it (nothing was sent)"
        )
    if args.finish and args.request_id is None:
        raise NotSent("--finish needs the --request-id of the accepted request (nothing was sent)")
    entry = decision_args(args) if args.command == "decide" else args
    body = {
        "kind": entry.kind,
        "text": entry.text,
        "author": entry.author,
        "session": entry.session,
        "record": entry.record,
        "entities": list(entry.entity),
        "event_time": entry.event_time,
        "project": entry.project,
        "said_by": getattr(entry, "said_by", None),
    }
    client.require(REMEMBER_ONCE)
    request = args.request_id or new_request_id()
    write = Write(
        request,
        resolve=args.request_id is not None and not args.finish,
        finish=args.finish,
        expect=("note", "state"),
    )
    result = {**client.write(service.remember_command_path, body, write), "request_id": request}
    if result["state"] != "stored":
        result["next"] = f"finish it: the same command with --request-id {request} --finish"
    elif not write.resolve and entry.kind in ADVICE_KINDS and result.get("note"):
        # Hand-written advice is linked to its activities and joins a lesson, on the service's
        # models, as a captured note does. The two model steps take from seconds to a minute,
        # so a first send leaves them to the same command finishing in the background; a
        # --finish runs them here.
        stored = (request, str(result["note"]))
        if args.finish:
            result.update(_advice_steps(args, client, service, stored))
        else:
            result["advice_steps"] = remember_background.start(request)
    return result


def _advice_steps(
    args: argparse.Namespace,
    client: MemoryClient,
    service: ServiceSettings,
    stored: tuple[str, str],
) -> dict[str, Any]:
    """The concept link and the lesson placement of a stored advice note, each a model job on
    the service under an id drawn from the remember request's, so a replayed remember replays
    them too. A step that cannot run never undoes the note; its state is read, never guessed,
    and the answer says the one way on from that state."""
    request, note = stored
    parent = f"the same remember command with --request-id {request} --finish"
    steps = {
        "link_step": (
            service.link_concepts_path,
            {"notes": [note], "apply": True},
            f"anamnema link-concepts --instance {args.instance} --notes {note} --apply",
        ),
        "lesson_step": (
            service.lesson_build_path,
            {"notes": [note]},
            f"anamnema build-lessons --instance {args.instance} --note {note}",
        ),
    }
    done: dict[str, Any] = {}
    for step, (path, body, command) in steps.items():
        step_id = hashlib.sha256(f"{request}:{step}".encode()).hexdigest()[:32]
        try:
            client.require(MODEL_JOBS)
            done[step] = {**client.write(path, body, Write(step_id)), "request_id": step_id}
        except NotSent as exc:
            done[step] = _held(step_id, "not_accepted", str(exc), f"retry it: {parent}")
        except SetupError as exc:
            done[step] = _step_state(client, (path, body), step_id, (command, parent), str(exc))
    return done


def _step_state(
    client: MemoryClient,
    sent: tuple[str, dict[str, Any]],
    step_id: str,
    ways: tuple[str, str],
    why: str,
) -> dict[str, Any]:
    """What became of a step that did not answer with its result, read by a lookup that
    applies nothing: no record means it was never accepted, so the parent replays it under the
    same id; accepted means it is finished by its own id; stored is its result; no answer at
    all leaves it unknown, and a lookup comes first."""
    path, body = sent
    command, parent = ways
    lookup = f"look it up first: {command} --request-id {step_id}"
    try:
        found = client.write(path, body, Write(step_id, resolve=True))
    except NoRecord:
        # No receipt when it looked; a first request still on its way may yet arrive, so the
        # retry goes through the parent under the same ids, never under new ones.
        unseen = f"{why}; no receipt for this step at lookup time"
        return _held(step_id, "not_accepted", unseen, f"retry it: {parent}")
    except SetupError:
        return _held(step_id, "unknown", why, lookup)
    state, result = found.get("state"), found.get("result")
    if state == "stored" and isinstance(result, dict):
        return {**cast(dict[str, Any], result), "request_id": step_id, "replayed": True}
    if state == "accepted":
        finish = f"finish it: {command} --request-id {step_id} --finish"
        return _held(step_id, "accepted", why, finish)
    # Any other answer shows nothing sure about the step: it is looked up, never finished.
    return _held(step_id, "unknown", f"{why}; the lookup gave no known state", lookup)


def _held(step_id: str, state: str, why: str, way: str) -> dict[str, Any]:
    return {"done": False, "state": state, "reason": why, "request_id": step_id, "next": way}


def _entities(
    args: argparse.Namespace, client: MemoryClient, service: ServiceSettings
) -> dict[str, Any]:
    """An entity's status or questions are reads; any other operation is one write."""
    if args.questions:
        return client.read(service.entity_questions_path, {"limit": args.limit})
    request = entity_request(args)
    body = request.model_dump(mode="json", exclude_none=True)
    if request.operation == "status":
        return client.read(service.entity_command_path, body)
    return _once(args, client, service.entity_command_path, body, ("entity", "history"))


def _card(
    args: argparse.Namespace, client: MemoryClient, service: ServiceSettings
) -> dict[str, Any]:
    """A card read, or one move of a card line; a rebuild is ``build-cards``."""
    request = card_request(args)
    body = request.model_dump(mode="json", exclude_none=True)
    if request.operation == "read":
        return client.read(service.card_path, body)
    expect = ("forgotten",) if request.operation == "forget" else ("moved",)
    return _once(args, client, service.card_command_path, body, expect)


def _graph_command(
    args: argparse.Namespace, client: MemoryClient, service: ServiceSettings
) -> dict[str, Any]:
    command = str(args.command)
    if command == "entities":
        return _entities(args, client, service)
    if command == "card":
        return _card(args, client, service)
    if command == "fit":
        body = {
            "note": args.note,
            "subject": args.subject,
            "reason": args.reason,
            "check_id": args.check_id,
            "by": args.by,
            "restore": bool(args.restore),
        }
        return _once(args, client, service.fit_command_path, body, ("judged",))
    if command == "project":
        body = {
            "retire": args.retire,
            "restore": args.restore,
            "reason": args.reason,
            "apply": bool(args.apply),
        }
        if not args.apply:
            return client.read(service.project_command_path, body)
        return _once(args, client, service.project_command_path, body, ("applied",))
    if command == "rating":
        body = {"note": args.note, "history": bool(args.history)}
        return client.read(service.rating_command_path, body)
    if command == "lessons-stopped":
        return client.read(service.stopped_command_path, {})
    if command == "identity":
        return _identity(args, client, service)
    if command == "clean":
        return _clean(args, client, service)
    if command == "audit":
        return _audit(args, client, service)
    if command == "image" and args.action in ("rekind", "discard"):
        body = {"action": args.action, "id": args.id, "kind": args.kind, "reason": args.reason}
        return _model_write(args, client, service.image_command_path, body, ("id",))
    if command == "image":
        return picture(args, client, service, _once)
    if command == "turn":
        return run_turn(args, lambda ids: _texts(ids, client, service))
    if command == "loop-check":
        return run_loop_check(args, RemoteLoop(client, service))
    return _lesson_write(args, client, service)


def _lesson_write(
    args: argparse.Namespace, client: MemoryClient, service: ServiceSettings
) -> dict[str, Any]:
    """A hand write on one lesson; the routes or rules file is read and checked here."""
    command = str(args.command)
    body: dict[str, Any] = {"lesson": args.lesson}
    if command == "lesson-rules":
        body.update(operation="rules", rules=_rules(args.rules_file))
        expect: tuple[str, ...] = ("lesson", "rules")
    elif command == "reword-lesson":
        try:
            routes = ROUTES.validate_json(args.routes_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValidationError) as exc:
            raise SetupError(f"routes file is invalid ({type(exc).__name__})") from exc
        body.update(
            operation="reword",
            reason=args.reason,
            routes=[route.model_dump(mode="json") for route in routes],
        )
        expect = ("lesson", "version")
    elif command == "lesson-against":
        body.update(
            operation="against", note=args.note, condition=args.condition, reason=args.reason
        )
        expect = ("lesson_id",)
    else:
        body.update(operation=command.removesuffix("-lesson"), reason=args.reason)
        if command == "settle-lesson":
            body["statement"] = args.statement
        expect = ("lesson", "version")
    return _once(args, client, service.lesson_write_command_path, body, expect)


def _rules(path: Path) -> list[dict[str, Any]]:
    """The match rules file: a JSON list of objects; an empty list removes the rules."""
    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SetupError(f"rules file is invalid ({type(exc).__name__})") from exc
    if not isinstance(raw, list):
        raise SetupError("rules file must hold a JSON list")
    items = cast(list[object], raw)
    rules = [cast(dict[str, Any], rule) for rule in items if isinstance(rule, dict)]
    if len(rules) != len(items):
        raise SetupError("every match rule must be a JSON object")
    return rules


def _identity(
    args: argparse.Namespace, client: MemoryClient, service: ServiceSettings
) -> dict[str, Any]:
    """Add or drop an entry through the service, then write the boot file here from the read the
    service answered; ``export`` only reads and writes the file."""
    path = Path(args.file).expanduser()
    if not path.is_absolute():
        raise NotSent("the boot file must be an absolute path (nothing was sent)")
    if args.action == "add" and not (args.entity and args.text):
        raise NotSent("identity add needs --entity and --text (nothing was sent)")
    if args.action == "drop" and not (args.entry and args.reason):
        raise NotSent("identity drop needs --id and --reason (nothing was sent)")
    body = {
        "action": args.action,
        "entity": args.entity,
        "text": args.text,
        "entry": args.entry,
        "reason": args.reason,
    }
    if args.action == "export":
        answer = client.read(service.identity_command_path, body)
    else:
        answer = _once(args, client, service.identity_command_path, body, ("change", "critical"))
    critical = cast(dict[str, Any], answer["critical"])
    written = export_boot(lambda: critical, path, str(args.instance))
    return {
        "instance": args.instance,
        "file": str(path),
        "change": answer.get("change"),
        "boot_file": written,
    }


def _clean(
    args: argparse.Namespace, client: MemoryClient, service: ServiceSettings
) -> dict[str, Any]:
    """A cleanup plan or the list of marks is a read; clearing one mark is a write; applying a
    pass runs on the service's merge model, once per request id: ``--request-id`` alone looks it
    up, and with ``--finish`` resumes one the service accepted and did not finish."""
    if args.apply:
        body = {"subject": list(args.subject)}
        return _model_write(args, client, service.clean_apply_path, body, ("applied", "judged"))
    body = {
        "subject": list(args.subject),
        "list": bool(args.list),
        "undo": args.undo,
        "reason": args.reason,
    }
    if not args.undo:
        return client.read(service.clean_command_path, body)
    return _once(args, client, service.clean_command_path, body, ("undone",))


def _audit(
    args: argparse.Namespace, client: MemoryClient, service: ServiceSettings
) -> dict[str, Any]:
    """Count a corrections file here, or apply it through the service in parts: the batch's
    manifest (every part's digest, in order) is kept first, then each part once under its own
    id, checked against it. ``--request-id`` alone reads the kept state and needs no file;
    with ``--finish`` it sends only the parts with no receipt, and only while the file is
    readable, matches the manifest and no part's id is in conflict. An undo runs once. Without
    ``--apply`` nothing is sent."""
    asked = getattr(args, "request_id", None)
    finish = bool(getattr(args, "finish", False))
    path = service.audit_command_path
    if asked is not None and not finish:
        return _audit_lookup(args, client, path, asked)
    if args.undo:
        if not args.apply:
            return {"batch": args.batch, "undone": None, "applied": False}
        body = {"batch": args.batch, "undo": True}
        return {**_once(args, client, path, body, ("undone",)), "applied": True}
    if args.file is None:
        raise NotSent("audit needs --file to apply or finish a batch (nothing was sent)")
    try:
        rows = corrections(args.file)
    except (OSError, ValueError) as exc:
        raise NotSent(
            f"the corrections file cannot be read ({type(exc).__name__}): nothing was sent"
        ) from exc
    result: dict[str, Any] = {"batch": args.batch, "corrections": counted(rows)}
    if not args.apply:
        return {**result, "written": {}, "applied": False}
    parts = _parts(rows, service.max_request_bytes)
    digests = [part_digest(part) for part in parts]
    if asked is None:
        base = new_request_id()
        manifest = {"batch": args.batch, "manifest": digests}
        client.write(path, manifest, Write(base, expect=("manifest",)))
        outcomes = {n: {"part": n, "state": "no receipt yet"} for n in range(1, len(parts) + 1)}
    else:
        base = asked
        state = client.read(path, {"batch": args.batch, "state_of": base})
        outcomes = {int(p["part"]): p for p in cast(list[dict[str, Any]], state["parts"])}
        if state["manifest"] != digests or state["batch"] != args.batch:
            raise NotSent(
                f"the corrections file no longer matches the manifest kept for audit request "
                f"{base}: no further part was sent"
            )
        conflicts = [str(n) for n, o in sorted(outcomes.items()) if o["state"] == "conflict"]
        if conflicts:
            raise NotSent(
                f"audit request {base}: the ids of parts {', '.join(conflicts)} hold receipts "
                "that are not this batch's parts; no further part was sent"
            )
    for number in sorted(n for n, o in outcomes.items() if o["state"] != "applied"):
        body = {"batch": args.batch, "part": number, "rows": parts[number - 1]}
        try:
            done = client.write(path, body, Write(f"{base}p{number}", expect=("written",)))
        except SetupError as exc:
            raise _cut_short(args.batch, base, (number, len(parts)), outcomes, exc) from exc
        outcomes[number] = {"part": number, "state": "applied", "written": done["written"]}
    return _audit_result(result, base, outcomes, True)


def _audit_lookup(
    args: argparse.Namespace, client: MemoryClient, path: str, base: str
) -> dict[str, Any]:
    """A batch's kept state by its id, changing nothing. The file is compared with the kept
    manifest when it can be read; when it is absent or unreadable the match is unknown."""
    state = client.read(path, {"batch": args.batch, "state_of": base})
    outcomes = {int(p["part"]): p for p in cast(list[dict[str, Any]], state["parts"])}
    matches: bool | None = None
    result: dict[str, Any] = {"batch": state["batch"], "corrections": None}
    if args.file is not None:
        try:
            rows = corrections(args.file)
        except OSError, ValueError, SetupError:
            rows = None
        if rows is not None:
            result["corrections"] = counted(rows)
            try:
                parts = _parts(rows, client.service.max_request_bytes)
            except NotSent:
                # A row too large for any part: this file was never the batch's manifest.
                parts = None
            digests = None if parts is None else [part_digest(part) for part in parts]
            matches = digests == state["manifest"] and state["batch"] == args.batch
    return _audit_result(result, base, outcomes, matches)


def _audit_result(
    result: dict[str, Any],
    base: str,
    outcomes: dict[int, dict[str, Any]],
    matches: bool | None,
) -> dict[str, Any]:
    """A batch's answer: each part's state, the corrections written, and whether all applied."""
    written: dict[str, int] = {}
    for outcome in outcomes.values():
        for key, value in cast(dict[str, int], outcome.get("written", {})).items():
            written[key] = written.get(key, 0) + int(value)
    ordered = [outcomes[n] for n in sorted(outcomes)]
    complete = all(outcome["state"] == "applied" for outcome in ordered)
    return {
        **result,
        "request_id": base,
        "parts": ordered,
        "written": written,
        "applied": complete,
        "file_matches_manifest": matches,
    }


def _cut_short(
    batch: str,
    base: str,
    at: tuple[int, int],
    outcomes: dict[int, dict[str, Any]],
    failure: SetupError,
) -> SetupError:
    """The error of a batch cut short at one part: the parts applied before it, and how to look
    up and finish the rest; an outcome that is unknown stays unknown."""
    number, total = at
    applied = [str(n) for n in sorted(outcomes) if outcomes[n]["state"] == "applied"]
    done = f"parts {', '.join(applied)} of {total} applied" if applied else "no part applied"
    message = (
        f"audit batch {batch}, request {base}: {done}; part {number}: {failure}; the parts after "
        f"it were not sent. Look up every part with --request-id {base}; finish the batch with "
        f"--request-id {base} --finish, which sends only the parts with no receipt, while the "
        "file still matches the batch's manifest"
    )
    return Unresolved(message, base) if isinstance(failure, Unresolved) else SetupError(message)


def _parts(rows: list[dict[str, Any]], bound: int) -> list[list[dict[str, Any]]]:
    """The rows in consecutive parts whose request body stays within ``bound`` bytes.

    Raises:
        NotSent: When one row alone is over the bound.
    """
    room = bound // 2  # the body around the rows, and JSON escaping, stay well inside the rest
    parts: list[list[dict[str, Any]]] = [[]]
    size = 0
    for row in rows:
        width = len(json.dumps(row).encode("utf-8")) + 1
        if width > room:
            raise NotSent("one audit row is over the request bound (nothing was sent)")
        if size + width > room and parts[-1]:
            parts.append([])
            size = 0
        parts[-1].append(row)
        size += width
    return [part for part in parts if part]


NOTES_PER_READ = 64  # the notes batch route's own bound


def _texts(ids: list[str], client: MemoryClient, service: ServiceSettings) -> dict[str, str]:
    """The text of each owned note among ``ids``, read in batches; an absent one is empty."""
    texts = dict.fromkeys(ids, "")
    for first in range(0, len(ids), NOTES_PER_READ):
        part = ids[first : first + NOTES_PER_READ]
        found = client.read(service.notes_batch_path, {"notes": part})["notes"]
        for note in cast(list[dict[str, Any]], found):
            texts[str(note["id"])] = str(note.get("text") or "")
    return texts


class RemoteLoop:
    """The loop check's three reads, through the service."""

    def __init__(self, client: MemoryClient, service: ServiceSettings) -> None:
        self.client, self.path = client, service.loop_command_path

    def span_rows(self, read: str, span: Span) -> list[dict[str, Any]]:
        """The span's checks or added notes, read through the service."""
        body = {
            "read": read,
            "start": span.start.isoformat(),
            "end": span.end.isoformat(),
            "session": span.session,
        }
        return cast(list[dict[str, Any]], self.client.read(self.path, body)["rows"])

    def notes(self, ids: list[str]) -> dict[str, dict[str, Any]]:
        """Some notes by id, for the record's links."""
        if not ids:
            return {}
        answer = self.client.read(self.path, {"read": "notes", "ids": ids})
        return cast(dict[str, dict[str, Any]], answer["notes"])


def _build(
    args: argparse.Namespace, client: MemoryClient, service: ServiceSettings
) -> dict[str, Any]:
    """A card or lesson rebuild on the service's own model; this machine needs none. It runs
    once per request id: ``--request-id`` alone looks it up, and with ``--finish`` resumes one
    the service accepted and did not finish."""
    if args.command == "build-cards":
        body: dict[str, Any] = {"name": args.entity}
        return _model_write(args, client, service.card_build_path, body, ("entity", "statements"))
    body = {
        "lesson": args.lesson,
        "notes": list(args.lesson_notes or ()),
        "rejudge": bool(args.rejudge),
    }
    return _model_write(args, client, service.lesson_build_path, body, ("status",))


def _once(
    args: argparse.Namespace,
    client: MemoryClient,
    path: str,
    body: dict[str, Any],
    expect: tuple[str, ...],
) -> dict[str, Any]:
    """One write, sent once under a new request id; with ``--request-id`` it only looks up."""
    looked_up = getattr(args, "request_id", None)
    write = Write(looked_up or new_request_id(), resolve=looked_up is not None, expect=expect)
    return client.write(path, body, write)


def _model_write(
    args: argparse.Namespace,
    client: MemoryClient,
    path: str,
    body: dict[str, Any],
    expect: tuple[str, ...],
) -> dict[str, Any]:
    """One model job on the service: new under a fresh request id, or with ``--request-id``
    looked up, and with ``--finish`` resumed."""
    client.require(MODEL_JOBS)
    asked = getattr(args, "request_id", None)
    finish = bool(getattr(args, "finish", False))
    lookup = asked is not None and not finish
    write = Write(
        asked or new_request_id(), resolve=lookup, finish=finish, expect=() if lookup else expect
    )
    return client.write(path, body, write)


def _brief(args: argparse.Namespace, client: MemoryClient, service: Any) -> dict[str, Any]:
    """``brief --apply`` on the service's judge: the service composes the pages and their
    record, and they are saved here, under this machine's briefing root. ``--request-id`` alone
    reads the request's state and writes nothing; ``--materialize`` saves a stored briefing."""
    client.require(MODEL_JOBS)
    files = BriefFiles(args.briefing_root, brief_file_policy(args.briefing_files_config))
    if args.materialize:
        stored = client.write(
            service.brief_stored_path, {}, Write(args.materialize, resolve=True, expect=())
        )
        return {**_materialized(files, args.instance, stored), "request_id": args.materialize}
    previous: dict[str, Any] | None = None
    if args.rebuild:
        manifest, _ = files.read(args.instance, args.rebuild)
        previous = dict(manifest.metadata)
        subject, selectors, parent, origins = rebuild_request(previous)
    else:
        request = brief_request(args)
        subject, selectors, parent = request.subject, request.selectors, request.parent
        origins = tuple(origin.model_dump(mode="json") for origin in request.origins)
    body = {
        "subject": subject,
        "selectors": [selector.key for selector in selectors],
        "parent": parent,
        "origins": list(origins),
        "previous": previous,
        "rebuilt_from": args.rebuild or "",
    }
    finish = bool(args.finish)
    lookup = args.request_id is not None and not finish
    # The id is made here and kept, so a briefing composed but not saved can be named.
    request_id = args.request_id or new_request_id()
    if lookup:
        # The request's state and result; nothing is written here.
        return client.write(service.brief_path, body, Write(request_id, resolve=True))
    return compose_brief(client, (files, args.instance), body, (request_id, finish))


def compose_brief(
    client: MemoryClient,
    held: tuple[BriefFiles, str],
    body: dict[str, Any],
    sent: tuple[str, bool],
) -> dict[str, Any]:
    """A briefing composed on the service's judge under one request id (``sent``: the id and
    whether to finish it), saved here under ``held``'s briefing files for its instance.

    Raises:
        SetupError: When it was composed but saving it here failed: the id names it.
    """
    files, instance = held
    request_id, finish = sent
    write = Write(request_id, finish=finish, expect=("unchanged",))
    answer = client.write(client.service.brief_path, body, write)
    try:
        found = _materialized(files, instance, answer)
    except (OSError, SetupError) as exc:
        raise SetupError(
            f"the briefing was composed on the memory service under request id {request_id}, "
            f"but saving it here failed ({exc}); save it with: anamnema brief --instance "
            f"{instance} --materialize {request_id} --briefing-root {files.root}"
        ) from exc
    return {**found, "request_id": request_id}


def resolved_subject(client: MemoryClient, subject: str) -> Resolved:
    """A briefing subject's selectors, close notes and holders, found on the service."""
    found = client.read(client.service.brief_resolve_path, {"subject": subject})
    selectors = [brief_selector(str(key)) for key in found["selectors"]]
    return Resolved(selectors, [str(n) for n in found["notes"]], list(found["holders"]))


def selected_notes(client: MemoryClient, keys: list[str]) -> list[dict[str, Any]]:
    """The notes a held briefing's selectors hold now, read on the service."""
    found = client.read(client.service.brief_resolve_path, {"selectors": keys})
    return [dict(note) for note in found["notes"]]


def _materialized(files: BriefFiles, instance: str, answer: dict[str, Any]) -> dict[str, Any]:
    """A composed briefing saved under ``files``, or the kept one a current rebuild names."""
    rebuilt = str(answer.get("rebuilt_from") or "")
    if answer["unchanged"]:
        return kept(files, instance, rebuilt, str(answer["behind"]))
    shown = answer["rendered"]
    rendered = RenderedBrief(
        pages=tuple(shown["pages"]),
        tokens_estimated=tuple(shown["tokens_estimated"]),
        oversized_pages=tuple(shown["oversized_pages"]),
        review=str(shown["review"]),
        cited_pages=tuple(tuple(page) for page in shown["cited_pages"]),
    )
    result = saved(files, instance, rendered, answer["metadata"])
    if rebuilt:
        result.update({"unchanged": False, "rebuilt_from": rebuilt})
    return result


def _store(args: argparse.Namespace, client: MemoryClient) -> dict[str, Any]:
    """``store --apply`` on the service's own repeat merge; a merge option given here would be
    ignored there, so it is refused rather than dropped. The hook log is read here and only the
    deliveries inside each window are sent."""
    _refuse_local_merge(args, ())
    settings = archive_settings(args.archive_config)
    snapshot = ClaudeAdapter(settings).read(
        args.file, args.instance, args.session, closed=args.closed
    )
    journal = LocalJournal(journal_root(args.journal_dir))
    hooks = hook_deliveries(args.hook_state_dir) if args.hook_state_dir is not None else None
    return store_windows(
        client, journal, snapshot, (args.run, settings.batch_size, args.finish), hooks
    )


def _refuse_local_merge(args: argparse.Namespace, more: tuple[tuple[str, Any], ...]) -> None:
    """A merge option given here would be ignored on the service, which runs its own repeat
    merge, so it is refused rather than dropped.

    Raises:
        NotSent: When a merge option, or one in ``more``, is given.
    """
    options = (
        ("--merge-config", args.merge_config),
        ("--merge-model-file", args.merge_model_file),
        *more,
    )
    given = [option for option, value in options if value is not None]
    if given:
        raise NotSent(
            f"{args.command} through the memory service uses the service's own repeat merge; "
            f"{', '.join(given)} cannot apply there (nothing was sent)"
        )
