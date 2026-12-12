"""Saying back what the memory just showed is not remembering.

A note is delivered, the assistant says it in its reply, extraction writes it again as a repeat,
the repeat raises the note, and the note is delivered again: over weeks a card's page one would
freeze. So a repeat that rests only on the assistant's own words, of a note the hooks delivered in
that same context window before it was said, joins the note without adding weight. Recalled on
its own later, or said by the owner, it counts. Without a delivery log nothing is an echo.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from anamnema.archive_mongo import MongoArchive
from anamnema.delivery_log import delivery_path, logged
from anamnema.hook_session import state_path
from anamnema.memory_models import MemoryNote

ASSISTANT_RECORD = "assistant"


def moment(value: object) -> datetime | None:
    """An aware time from an ISO string, or None."""
    if not isinstance(value, str) or not value:
        return None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return None
    return moment if moment.tzinfo is not None else None


class NoteEcho:
    """Tells whether a repeat only echoes a note delivered in its own window."""

    def __init__(
        self, archive: MongoArchive, deliveries: Callable[[str], list[dict[str, Any]]]
    ) -> None:
        """``deliveries`` gives a session's delivery rows (``at`` and the ``notes`` delivered):
        read from this machine's hook state, or given with a request to the service."""
        self.archive, self.deliveries = archive, deliveries
        self._logs: dict[str, list[dict[str, Any]]] = {}

    def _window_start(self, note: MemoryNote, said: datetime) -> datetime | None:
        """When the note's context window opened: the session's last compaction before it."""
        collection = self.archive.database[self.archive.settings.collections["summary"]]
        starts = [
            at
            for document in collection.find(
                {"instance": note.instance, "session": note.session, "substrate": note.substrate},
                {"timestamp": 1},
            )
            if (at := moment(document.get("timestamp"))) is not None and at <= said
        ]
        return max(starts, default=None)

    def _delivered(self, note: MemoryNote, kept: str) -> bool:
        said = moment(note.said_at)
        if said is None:
            return False
        if note.session not in self._logs:
            self._logs[note.session] = self.deliveries(note.session)
        rows = [row for row in self._logs[note.session] if kept in (row.get("notes") or [])]
        if not rows:
            return False
        start = self._window_start(note, said)
        return any(
            (at := moment(row.get("at"))) is not None
            and (start is None or start <= at)
            and at <= said
            for row in rows
        )

    def _assistant_only(self, note: MemoryNote) -> bool:
        """Every cited record is known and is the assistant's own words."""
        collection = self.archive.database[self.archive.settings.collections["conversation"]]
        roles: dict[str, object] = {}
        for document in collection.find(
            {"_id": {"$in": list(note.source_ids)}, "instance": note.instance},
            {"source.type": 1},
        ):
            source = cast(dict[str, object], document.get("source") or {})
            roles[str(document["_id"])] = source.get("type")
        # A record the archive does not know could be the owner's words: it is never an echo.
        if set(roles) != set(note.source_ids):
            return False
        return all(role == ASSISTANT_RECORD for role in roles.values())

    def __call__(self, note: MemoryNote, kept: str) -> bool:
        """True when ``note`` repeating ``kept`` is the assistant saying back what it was shown."""
        return self._delivered(note, kept) and self._assistant_only(note)


def hook_deliveries(hook_state: Path) -> Callable[[str], list[dict[str, Any]]]:
    """A session's delivery rows as this machine's hooks logged them; none without a log."""

    def rows(session: str) -> list[dict[str, Any]]:
        path = state_path(hook_state, session)
        return logged(delivery_path(path)) if path is not None else []

    return rows
