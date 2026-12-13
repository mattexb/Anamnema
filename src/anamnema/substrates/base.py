"""Reusable source-reading loop; a substrate extends classification, not storage."""

from __future__ import annotations

import hashlib
import os
from abc import ABC, abstractmethod
from pathlib import Path

from pydantic import JsonValue, TypeAdapter

from anamnema.archive_models import Kind, Record, Snapshot, canonical
from anamnema.ingest_config import ArchiveSettings
from anamnema.setup_config import SetupError

JSON_OBJECT = TypeAdapter(dict[str, JsonValue])


class SubstrateAdapter(ABC):
    """Shared bounded reader; native event translation is a later M5 capability."""

    def __init__(self, settings: ArchiveSettings) -> None:
        self.settings = settings

    @abstractmethod
    def classify(self, source: dict[str, JsonValue]) -> Kind | None:
        """Choose conversation/summary or discard native bookkeeping."""

    def read(
        self, path: Path, instance: str, session: str, *, closed: bool = False, live: bool = False
    ) -> Snapshot:
        """Adapt the existing numbered-JSONL preservation loop without modifying input.

        A strict read refuses any change while it reads. A live read is for a transcript its
        host is still writing: the snapshot is the complete lines present when the file was
        opened, and what the host appends afterwards belongs to a later snapshot.
        """
        if not instance.strip() or not session.strip():
            raise SetupError("instance and session must be explicit and nonempty")
        if path.is_symlink() or not path.is_file():
            raise SetupError("transcript must be an existing regular file, not a symlink")
        try:
            return self._read(path, instance, session, closed=closed, live=live)
        except (OSError, UnicodeError) as exc:
            raise SetupError(f"transcript cannot be read ({type(exc).__name__})") from exc

    def _classified(self, raw: bytes, number: int) -> tuple[dict[str, JsonValue], Kind | None]:
        """The decoded source object of one line and its kind, None when it is bookkeeping."""
        try:
            source = JSON_OBJECT.validate_json(raw.decode(self.settings.reader.encoding))
            canonical(source)
            return source, self.classify(source)
        except ValueError as exc:
            raise SetupError(f"invalid transcript record at physical line {number}") from exc

    def _record(
        self, source: dict[str, JsonValue], kind: Kind, instance: str, session: str, number: int
    ) -> Record:
        timestamp = source.get(self.settings.reader.timestamp)
        if not isinstance(timestamp, str) or not timestamp:
            raise SetupError(f"missing source timestamp at physical line {number}")
        return Record(instance, self.settings.substrate, session, kind, timestamp, number, source)

    def _read(
        self, path: Path, instance: str, session: str, *, closed: bool, live: bool
    ) -> Snapshot:
        records: list[Record] = []
        ignored = blanks = total = 0
        hashed = hashlib.sha256()
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            if before.st_size > self.settings.max_file_bytes:
                raise SetupError("transcript exceeds configured read limit")
            bound = before.st_size if live else self.settings.max_file_bytes + 1
            lines = iter(lambda: stream.readline(bound - total), b"")
            for number, raw in enumerate(lines, start=1):
                if live and not raw.endswith(b"\n"):
                    break  # the host writes whole lines: an unterminated tail is unfinished
                total += len(raw)
                if total > self.settings.max_file_bytes:
                    raise SetupError("transcript grew beyond configured read limit")
                hashed.update(raw)
                if not raw.strip():
                    blanks += 1
                    continue
                source, kind = self._classified(raw, number)
                if kind is None:
                    ignored += 1
                    continue
                records.append(self._record(source, kind, instance, session, number))
            after = os.fstat(stream.fileno())
            named = path.stat()
        if not _unchanged(before, after, named, live=live) or path.is_symlink():
            raise SetupError("transcript changed while being read; retry from a stable snapshot")
        if closed and records and records[-1].kind != "summary":
            records.append(_closing(records[-1], instance, session))
        return Snapshot(path, hashed.hexdigest(), tuple(records), ignored, blanks, closed)


def _closing(last: Record, instance: str, session: str) -> Record:
    """The record that closes a session after its last one."""
    return Record(
        instance,
        last.substrate,
        session,
        "closing",
        last.timestamp,
        last.source_line,
        {"after": last.identity, "at": last.timestamp},
    )


def _unchanged(
    before: os.stat_result, after: os.stat_result, named: os.stat_result, *, live: bool
) -> bool:
    """Strict: nothing changed. Live: the same file, only grown; one that did not grow must
    keep its modification time, so a same-length rewrite is still refused."""
    if not live:
        return _stamp(before) == _stamp(after) == _stamp(named)
    if _stamp(after)[:2] != _stamp(before)[:2] or _stamp(named)[:2] != _stamp(before)[:2]:
        return False
    if min(after.st_size, named.st_size) < before.st_size:
        return False
    return after.st_size > before.st_size or after.st_mtime_ns == before.st_mtime_ns


def _stamp(value: os.stat_result) -> tuple[int, int, int, int]:
    """Check both the opened file and its current pathname for replacement/growth."""
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns
