"""The identity boot file: an assistant's critical identity entries as JSONL, read at session start
without any database.

Ported from the source project (7b8d1c9, alignment feature 9, 2026-11-28): ``boot_core.py``. Its
conditions (the source project): the file names its schema and the store revision it was read
at; exports are serialized so an older one never replaces a newer file; count and content are
checked against one coherent read; a failed export keeps the last good file, says the snapshot is
stale and is retried idempotently; session start stays file-only and survives a malformed or
truncated file.

Line 1 is the header (``schema``, ``instance``, ``revision``, ``count``, ``sha256`` of the body
lines, ``exported_at``); every further line is one entry (``uuid``, ``entity``, ``entity_type``,
``content``, ``created_at``). The previous good file is kept beside it as ``<name>.prev``;
``<name>.stale`` exists while the file lags the store.
"""

import fcntl
import hashlib
import json
import os
from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

SCHEMA = 1
ROW_FIELDS = ("uuid", "entity", "entity_type", "content", "created_at")
PREVIOUS_SUFFIX = ".prev"


class BootFileError(Exception):
    """The boot file is missing, malformed, truncated or does not match its header."""


def _sibling(path: Path, suffix: str) -> Path:
    return path.with_name(path.name + suffix)


def _body(rows: list[dict[str, Any]]) -> list[str]:
    ordered = sorted(rows, key=lambda r: (r["entity"], r["created_at"] or "", r["uuid"]))
    return [json.dumps({f: r[f] for f in ROW_FIELDS}, ensure_ascii=False) for r in ordered]


def _digest(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def read_boot(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The header and rows of a boot file, checked line by line against its header."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise BootFileError(f"{path}: {exc}") from exc
    if not lines:
        raise BootFileError(f"{path}: empty")
    try:
        header: object = json.loads(lines[0])
        rows = [cast(dict[str, Any], json.loads(line)) for line in lines[1:]]
    except json.JSONDecodeError as exc:
        raise BootFileError(f"{path}: not JSON lines ({exc})") from exc
    if not isinstance(header, dict):
        raise BootFileError(f"{path}: schema is not {SCHEMA}")
    head = cast(dict[str, Any], header)
    if head.get("schema") != SCHEMA:
        raise BootFileError(f"{path}: schema is not {SCHEMA}")
    if head.get("count") != len(rows) or head.get("sha256") != _digest(lines[1:]):
        raise BootFileError(f"{path}: rows do not match the header (truncated or edited)")
    return head, rows


def is_boot_file(path: Path) -> bool:
    """Whether the file is a boot file: its first line names the schema, or, damaged past
    reading, it has a last good boot file beside it (``.prev``)."""
    try:
        with open(path, encoding="utf-8") as handle:
            first: object = json.loads(handle.readline() or "null")
        if isinstance(first, dict) and "schema" in cast(dict[str, Any], first):
            return True
    except OSError, UnicodeError, json.JSONDecodeError:
        pass
    try:
        read_boot(_sibling(path, PREVIOUS_SUFFIX))
    except BootFileError:
        return False
    return True


def boot_text(path: Path) -> str:
    """The text session start reads from a boot file: the file, else the last good one beside
    it, with a first line saying so; a stale mark is said the same way. Never a database."""
    stale = _sibling(path, ".stale")
    note = (
        f"boot snapshot stale: {stale.read_text(encoding='utf-8').strip()}\n"
        if stale.exists()
        else ""
    )
    try:
        read_boot(path)
        return note + path.read_text(encoding="utf-8")
    except BootFileError as exc:
        previous = _sibling(path, PREVIOUS_SUFFIX)
        read_boot(previous)
        return f"{exc}; using the previous good file\n" + previous.read_text(encoding="utf-8")


@contextmanager
def _locked(path: Path) -> Generator[None]:
    """One export at a time for this file (serialized refreshes)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(_sibling(path, ".lock"), "a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def export_boot(
    read_critical: Callable[[], dict[str, Any]], path: Path, instance: str
) -> dict[str, Any]:
    """Write the boot file from one coherent read (``revision`` and ``rows``). Under the lock: a
    revision older than the file's is refused, an equal one leaves the file as it is, a newer one
    is written to a temporary file, checked, and moved in place, the old file kept as ``.prev``.
    A failure leaves the last good file, marks it stale and is raised (the source project)."""
    with _locked(path):
        stale = _sibling(path, ".stale")
        try:
            snapshot = read_critical()
            revision = str(snapshot["revision"])
            current = None
            if path.exists():
                try:
                    current = str(read_boot(path)[0]["revision"])
                except BootFileError:
                    current = None
            if current is not None and revision < current:
                return {"written": False, "reason": "older than the file", "revision": current}
            if current == revision and not stale.exists():
                return {"written": False, "reason": "unchanged", "revision": revision}
            lines = _body(snapshot["rows"])
            header = {
                "schema": SCHEMA,
                "instance": instance,
                "revision": revision,
                "count": len(lines),
                "sha256": _digest(lines),
                "exported_at": datetime.now(UTC).isoformat(),
            }
            temporary = _sibling(path, ".tmp")
            descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as out:
                out.write("\n".join([json.dumps(header, ensure_ascii=False), *lines]) + "\n")
                out.flush()
                os.fsync(out.fileno())
            if read_boot(temporary)[0]["count"] != len(snapshot["rows"]):
                raise BootFileError(f"{temporary}: count differs from the read")
            if path.exists() and current is not None:
                os.replace(path, _sibling(path, PREVIOUS_SUFFIX))
            os.replace(temporary, path)
            stale.unlink(missing_ok=True)
            return {"written": True, "revision": revision, "count": len(lines)}
        except Exception as exc:
            stale.write_text(f"{datetime.now(UTC).isoformat()} {exc}\n", encoding="utf-8")
            raise
