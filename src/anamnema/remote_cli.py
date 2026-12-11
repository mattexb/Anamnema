"""Typed memory commands that go through the memory service and open no store.

Each command sends its own arguments to the service the hooks use, with this instance's bearer,
and prints what the service answers: the same object the command printed when it ran on the
stores. Local files stay here: a check file is read and validated before it is sent, and the
review pace record is written only after the service applied the check.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from typing import Any

from pydantic import ValidationError

from anamnema import review_pace
from anamnema.archive_access import keyring_secret
from anamnema.decide_cli import decision_args
from anamnema.ingest_config import archive_settings
from anamnema.memory_client import MemoryClient, NotSent, Write, new_request_id
from anamnema.memory_models import Correction
from anamnema.service_config import ServiceSettings, load_service
from anamnema.service_protocol import (
    CHECK_SERVER_MODEL,
    CONCEPT_REVIEW,
    REMEMBER_ONCE,
    REWORD_ONCE,
    UNMERGE_ONCE,
)
from anamnema.setup_config import SetupError, load_config

REMOTE_COMMANDS = frozenset(
    {"concept", "search", "source", "history", "unmerge", "check", "reword", "remember", "decide"}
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


def client_for(args: argparse.Namespace) -> MemoryClient:
    """This instance's client: the service file's address and its access entry's bearer."""
    service = load_service(args.service_config)
    access = [a for a in service.access if a.instance == args.instance]
    if len(access) != 1:
        raise NotSent("memory service has no access entry for this instance; nothing was sent")
    setup, archive = load_config(args.config), archive_settings(args.archive_config)
    bearer = keyring_secret(setup, archive, access[0].entry, access[0].field)
    return MemoryClient(service, bearer)


def run_remote(args: argparse.Namespace, client: MemoryClient | None = None) -> dict[str, Any]:
    """One typed command through the service; ``client`` is given only by tests."""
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
    if command in ("remember", "decide"):
        return _remember(args, client, service)
    if command == "check":
        return _check(args, client, service)
    raise SetupError(f"{command} does not go through the memory service")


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
    result = client.write(
        service.check_command_path,
        correction.model_dump(mode="json", exclude_none=True),
        Write(None, state_hint=hint, expect=("check", "note", "applied")),
    )
    if args.state_dir is not None and result.get("applied"):
        review_pace.record_verdict(args.state_dir, str(result["note"]))
    return result


def _remember(
    args: argparse.Namespace, client: MemoryClient, service: ServiceSettings
) -> dict[str, Any]:
    """A handwritten entry, or a decision written as one, sent once; or the lookup or finish of
    an earlier request by its id."""
    given = [f"--{name.replace('_', '-')}" for name in LOCAL_MODELS if getattr(args, name, None)]
    if given:
        raise NotSent(
            f"{', '.join(given)}: a {args.command} through the memory service leaves card "
            "rebuilds and lesson placement to the finishing chain; a local model file cannot "
            "be used through it (nothing was sent)"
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
    result = client.write(service.remember_command_path, body, write)
    if result["state"] != "stored":
        result["next"] = f"finish it: the same command with --request-id {request} --finish"
    return result
