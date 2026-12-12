"""The loop check (memory plan step 12): does the self-correction loop work?

The system is not meant to make an assistant perfect; it is meant to let it correct itself. The
check follows three links, from the store and the hooks' delivery log, with no model call:

1. wrong notes get fixed: the checks made, each with its reason and the records it was judged
   against; a check of a handwritten note is flagged for a human, never taken as settled;
2. mistakes become notes: notes of the lesson kinds added, each with or without its source;
3. the note comes back: a corrected or lesson note delivered after it was made. Whether it
   shaped the action is the assistant's own judgement, so it stays ``pending``; an outdated or
   wrong note delivered is listed apart.

There is no error-rate target: the record is what happened, with a plain line. One record per
window: the compaction that closes a window starts it for that session's
stretch since its previous compaction, or since its first line; a day's record, over every
session, can be asked for by hand.
"""

import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from pathlib import Path
from typing import Any, Protocol, cast

from anamnema.delivery_log import logged
from anamnema.graph_store import GraphStore
from anamnema.private_files import PrivateFiles

DELIVERED_SUFFIX = ".deliveries.jsonl"
PENDING = "pending"
LESSON_KINDS = ("failure", "principle")
SCHEMA_VERSION = 1
FRACTION = re.compile(r"(\.\d{6})\d+")
COMPACT_BOUNDARY = "compact_boundary"
FILES = PrivateFiles(0o700, 0o600, ".loop-")


@dataclass(frozen=True)
class Span:
    """What one record covers: [start, end) in UTC, its label, and its session (None: every)."""

    label: str
    start: datetime
    end: datetime
    session: str | None = None


def when(value: Any) -> datetime | None:
    """A stored time as an aware datetime, or None."""
    if value is None:
        return None
    text = FRACTION.sub(r"\1", str(value).replace("Z", "+00:00"))
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def day_span(day: date, zone: tzinfo) -> Span:
    """A whole local day, every session."""
    start = datetime.combine(day, time.min, zone)
    return Span(day.isoformat(), start.astimezone(UTC), (start + timedelta(days=1)).astimezone(UTC))


def window_span(transcript: Path, session: str, end: datetime) -> Span:
    """The session's window that ends at ``end``: from its last compaction before ``end``, or
    from its first timed line when it has none yet."""
    start: datetime | None = None
    for line in transcript.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        found = cast(dict[str, Any], row)
        at = when(found.get("timestamp"))
        if at is None or at >= end:
            continue
        if start is None or found.get("subtype") == COMPACT_BOUNDARY:
            start = at
    if start is None:
        raise ValueError(f"no timed line before {end.isoformat()} in {transcript}")
    return Span(f"{session} {end:%Y-%m-%dT%H:%M:%SZ}", start, end, session)


def deliveries(state_dir: Path, span: Span) -> tuple[list[dict[str, Any]], int]:
    """Every delivery in the span with its session, and how many logs were read."""
    found: list[dict[str, Any]] = []
    pattern = f"{span.session}{DELIVERED_SUFFIX}" if span.session else f"*{DELIVERED_SUFFIX}"
    logs = sorted(state_dir.glob(pattern)) if state_dir.is_dir() else []
    for path in logs:
        session = path.name[: -len(DELIVERED_SUFFIX)]
        for row in logged(path):
            at = when(row.get("at"))
            if at is not None and span.start <= at < span.end:
                found.append({**row, "session": session})
    found.sort(key=lambda row: str(row.get("at")))
    return found, len(logs)


class LoopReads(Protocol):
    """The three reads a loop check makes, from the store or through the service."""

    def span_rows(self, read: str, span: Span) -> list[dict[str, Any]]:
        """``checks``: the checks recorded in the span; ``added``: the lesson-kind notes added."""
        ...

    def notes(self, ids: list[str]) -> dict[str, dict[str, Any]]: ...


class LoopGraph:
    """The store reads of the loop check, one assistant's own."""

    def __init__(self, store: GraphStore, instance: str) -> None:
        self.store, self.instance = store, instance

    def span_rows(self, read: str, span: Span) -> list[dict[str, Any]]:
        """The span's checks (``checks``) or its added lesson-kind notes (any other read)."""
        return self.checks(span) if read == "checks" else self.added(span)

    def checks(self, span: Span) -> list[dict[str, Any]]:
        s = self.store.settings
        return self.store.read(
            f"MATCH (c:{s.check_label} {{instance:$instance}}) "
            "WHERE c.at >= datetime($start) AND c.at < datetime($end) "
            "AND ($session IS NULL OR c.session = $session) "
            f"OPTIONAL MATCH (n:{s.note_label})-[:CHECKED_BY]->(c) "
            "RETURN c.check_id AS id, c.note AS note, c.outcome AS outcome, c.reason AS reason, "
            "c.against AS against, c.superseded_by AS superseded_by, toString(c.at) AS at, "
            "n.capture_origin IS NOT NULL AS handwritten ORDER BY c.at",
            instance=self.instance,
            start=span.start.isoformat(),
            end=span.end.isoformat(),
            session=span.session,
        )

    def added(self, span: Span) -> list[dict[str, Any]]:
        s = self.store.settings
        return self.store.read(
            f"MATCH (n:{s.note_label} {{instance:$instance}}) WHERE n.kind IN $kinds "
            "AND n.created_at >= datetime($start) AND n.created_at < datetime($end) "
            "AND ($session IS NULL OR n.session = $session) "
            "RETURN n.note_id AS id, n.kind AS kind, n.text AS text, n.source_ids AS records, "
            "n.capture_origin IS NOT NULL AS handwritten ORDER BY n.created_at",
            instance=self.instance,
            kinds=list(LESSON_KINDS),
            start=span.start.isoformat(),
            end=span.end.isoformat(),
            session=span.session,
        )

    def notes(self, ids: list[str]) -> dict[str, dict[str, Any]]:
        if not ids:
            return {}
        s = self.store.settings
        rows = self.store.read(
            f"MATCH (n:{s.note_label} {{instance:$instance}}) WHERE n.note_id IN $ids "
            "RETURN n.note_id AS id, n.kind AS kind, n.status AS status, n.text AS text, "
            "n.wrong_open AS wrong_open, toString(n.created_at) AS added_at, "
            "toString(n.checked_at) AS checked_at",
            instance=self.instance,
            ids=ids,
        )
        return {str(r["id"]): dict(r) for r in rows}


def record(graph: LoopReads, state_dir: Path, span: Span) -> dict[str, Any]:
    """The span's record of the three links, with its plain line."""
    corrections = [
        {
            "check": c["id"],
            "note": c["note"],
            "outcome": c["outcome"],
            "reason": c.get("reason"),
            "sources": len(cast(list[object], c.get("against") or [])),
            "superseded_by": c.get("superseded_by"),
            "at": c.get("at"),
            "handwritten_flagged": bool(c.get("handwritten")),
        }
        for c in graph.span_rows("checks", span)
    ]
    added = [
        {
            "note": n["id"],
            "kind": n.get("kind"),
            "text": str(n.get("text") or ""),
            "handwritten": bool(n.get("handwritten")),
            "has_source": bool(n.get("records")),
        }
        for n in graph.span_rows("added", span)
    ]
    delivered, logs = deliveries(state_dir, span)
    came_back, misleading = _came_back(graph, delivered)
    missing = [] if logs else ["no delivery log yet: the hooks have recorded no delivery"]
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "label": span.label,
        "session": span.session,
        "span": {"start": span.start.isoformat(), "end": span.end.isoformat()},
        "fixed": {
            "checks": corrections,
            "by_outcome": dict(Counter(str(c["outcome"]) for c in corrections)),
            "handwritten_flagged": [c for c in corrections if c["handwritten_flagged"]],
        },
        "noted": {
            "notes": added,
            "without_source": [a["note"] for a in added if not a["has_source"]],
        },
        "came_back": {
            "traces": came_back,
            "deliveries": len(delivered),
            "outdated_or_wrong_delivered": misleading,
        },
        "missing_data": missing,
    }
    result["line"] = plain_line(result)
    return result


def _trace_of(found: dict[str, Any], at: datetime, where: dict[str, Any]) -> dict[str, Any] | None:
    """The trace of an active note made before it was delivered; none for any other note."""
    checked = when(found.get("checked_at"))
    if checked is None and found.get("kind") not in LESSON_KINDS:
        return None
    times = [t for t in (when(found.get("added_at")), checked) if t is not None]
    made = max(times) if times else None
    if made is None or made >= at:
        return None
    return {
        **where,
        "kind": found.get("kind"),
        "text": str(found.get("text") or ""),
        "made_at": made.isoformat(),
        "judgement": PENDING,
    }


def _came_back(
    graph: LoopReads, delivered: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ids = sorted({str(n) for row in delivered for n in cast(list[object], row.get("notes") or [])})
    notes = graph.notes(ids)
    traces: list[dict[str, Any]] = []
    misleading: list[dict[str, Any]] = []
    for row in delivered:
        at = when(row.get("at"))
        for note_id in cast(list[object], row.get("notes") or []):
            found = notes.get(str(note_id))
            if found is None or at is None:
                continue
            where = {
                "note": found["id"],
                "delivered_at": row.get("at"),
                "channel": row.get("channel"),
                "session": row.get("session"),
            }
            _file_delivery(found, at, where, (traces, misleading))
    return traces, misleading


def _file_delivery(
    found: dict[str, Any],
    at: datetime,
    where: dict[str, Any],
    into: tuple[list[dict[str, Any]], list[dict[str, Any]]],
) -> None:
    """One delivered note: misleading when outdated or wrong, else its trace if it came back."""
    traces, misleading = into
    if found.get("status") != "active" or found.get("wrong_open"):
        state = {"status": found.get("status"), "wrong_open": bool(found.get("wrong_open"))}
        misleading.append({**where, **state})
        return
    trace = _trace_of(found, at, where)
    if trace is not None:
        traces.append(trace)


def plain_line(result: dict[str, Any]) -> str:
    """The record in one line."""
    fixed, noted, back = result["fixed"], result["noted"], result["came_back"]
    outcomes = ", ".join(f"{n} {o}" for o, n in sorted(fixed["by_outcome"].items()))
    parts = [
        f"{result['label']}: {len(fixed['checks'])} notes checked"
        + (f" ({outcomes})" if outcomes else ""),
        f"{len(fixed['handwritten_flagged'])} handwritten changes for a human",
        f"{len(noted['notes'])} mistakes or lessons noted, "
        f"{len(noted['without_source'])} without a source",
        f"{len(back['traces'])} came back after they were made, of {back['deliveries']} deliveries",
        f"{len(back['outdated_or_wrong_delivered'])} outdated or wrong delivered",
    ]
    line = "; ".join(parts)
    if result["missing_data"]:
        line += " (" + "; ".join(result["missing_data"]) + ")"
    return line


def write(reports: Path, result: dict[str, Any]) -> Path:
    """Store the record; a rerun of the same window or day replaces it."""
    FILES.directory(reports)
    name = str(result["label"]).replace(" ", "_").replace(":", "")
    path = reports / f"{name}.json"
    FILES.save(path, (json.dumps(result, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    return path
