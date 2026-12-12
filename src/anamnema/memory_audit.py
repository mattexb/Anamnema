"""A memory audit's corrections on stored notes and lessons, applied by batch and undone by batch.

One JSON line per correction, each with its ``reason``:

- ``id`` with ``kind`` and ``was``: a new kind, only on an active note still of the kind judged;
  the old one stays in ``kind_was``;
- ``id`` with ``drop: true``: the note is ``dropped``, no longer brought or found, nothing deleted;
- ``id`` with ``outdated_by``: the note is ``outdated`` and names the newer note replacing it;
- ``id`` with ``detach``: the note is no evidence for that lesson; its link is parked as
  ``EPISODE_UNFIT`` with every property it had;
- ``id`` with ``restates: true``: the note only says its lesson's rule again; its links share one
  event label, so they count once;
- ``retire_lesson``: a reviewed lesson that is no lesson is retired, its notes kept;
- ``wrong_lesson``: a reviewed lesson's rule is wrong; it stays a rule, delivered as wrong;
- ``scope_lesson`` with ``scope`` (general, kind_of_thing, project) and ``applies_to``: where the
  rule holds; its words never change.

Every change carries the batch name, and undoing a batch puts all of it back.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from neo4j import ManagedTransaction

from anamnema.graph_store import GraphStore, query
from anamnema.setup_config import SetupError

KINDS = frozenset(
    {
        "decision",
        "rule",
        "principle",
        "failure",
        "cause",
        "outcome",
        "design",
        "open",
        "person",
        "fact",
    }
)
SCOPES = ("general", "kind_of_thing", "project")
UNFIT = "EPISODE_UNFIT"
LESSON_KEYS = ("retire_lesson", "wrong_lesson", "scope_lesson")
NOTE_KEYS = ("drop", "outdated_by", "detach", "restates")


def corrections(path: Path) -> list[dict[str, Any]]:
    """The file's corrections, each checked before anything is written.

    Raises:
        SetupError: When a line names no correction it can make.
    """
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not makes_a_correction(row):
            raise SetupError(f"{path}:{number}: not a correction this command can make")
        rows.append(row)
    return rows


def makes_a_correction(row: dict[str, Any]) -> bool:
    """Whether one row names a correction the audit can make, with what that one needs."""
    ruled = (row.get("retire_lesson") or row.get("wrong_lesson")) and row.get("reason")
    scoped = row.get("scope_lesson") and row.get("scope") in SCOPES
    changed = any(row.get(k) for k in NOTE_KEYS) or (row.get("kind") in KINDS and row.get("was"))
    return bool(ruled or scoped or (row.get("id") and row.get("reason") and changed))


def counted(rows: list[dict[str, Any]]) -> dict[str, int]:
    """How many corrections of each kind the rows hold."""
    counts = {key: sum(1 for r in rows if r.get(key)) for key in (*NOTE_KEYS, *LESSON_KEYS)}
    counts["kind"] = sum(1 for r in rows if r.get("was"))
    return counts


class MemoryAudit:
    """One assistant's audit corrections in the graph."""

    def __init__(self, store: GraphStore) -> None:
        self.store = store
        s = store.settings
        self.note, self.lesson = s.note_label, s.lesson_label

    def _write(self, statement: str, **parameters: Any) -> int:
        def work(tx: ManagedTransaction) -> int:
            result = query(tx, statement, **parameters)
            return int(result[0]["n"]) if result else 0

        return self.store.write(work)

    def apply(self, instance: str, rows: list[dict[str, Any]], batch: str) -> dict[str, int]:
        """Write every correction under ``batch``: drops and outdated marks first, then the rest."""
        drops = [r for r in rows if r.get("drop")]
        gone = {r["id"] for r in drops}
        stale = [r for r in rows if r.get("outdated_by") and r["id"] not in gone]
        gone |= {r["id"] for r in stale}
        note = f"MATCH (n:{self.note} {{instance:$instance, note_id:row.id}}) "
        active = "WHERE coalesce(n.status,'active')='active' "
        done = {
            "dropped": self._write(
                f"UNWIND $rows AS row {note}{active}"
                "SET n.status='dropped', n.dropped_reason=row.reason, n.dropped_batch=$batch "
                "RETURN count(n) AS n",
                instance=instance,
                rows=drops,
                batch=batch,
            ),
            "outdated": self._write(
                f"UNWIND $rows AS row {note}"
                f"MATCH (newer:{self.note} {{instance:$instance, note_id:row.outdated_by}}) "
                "WHERE coalesce(n.status,'active')='active' "
                "AND coalesce(newer.status,'active')='active' "
                "SET n.status='outdated', n.superseded_by=row.outdated_by, "
                "n.outdated_reason=row.reason, n.outdated_batch=$batch RETURN count(n) AS n",
                instance=instance,
                rows=stale,
                batch=batch,
            ),
        }
        return done | self._links(instance, rows, batch) | self._kinds(instance, rows, gone, batch)

    def _links(self, instance: str, rows: list[dict[str, Any]], batch: str) -> dict[str, int]:
        detach = [r for r in rows if r.get("detach")]
        restates = [r["id"] for r in rows if r.get("restates")]
        return {
            "detached": self._write(
                f"UNWIND $rows AS row MATCH (n:{self.note} {{instance:$instance, note_id:row.id}})"
                f"-[r:EPISODE_OF]->(l:{self.lesson} {{lesson_id:row.detach}}) "
                f"CREATE (n)-[u:{UNFIT}]->(l) SET u += properties(r), "
                "u.unfit_reason=row.reason, u.unfit_batch=$batch DELETE r RETURN count(u) AS n",
                instance=instance,
                rows=detach,
                batch=batch,
            ),
            "counted_once": self._write(
                f"MATCH (n:{self.note} {{instance:$instance}})-[e:EPISODE_OF]->(:{self.lesson}) "
                "WHERE n.note_id IN $notes AND e.restates_batch IS NULL "
                "SET e.event_was=e.event, e.event='restates', e.restates_batch=$batch "
                "RETURN count(e) AS n",
                instance=instance,
                notes=restates,
                batch=batch,
            ),
        }

    def _kinds(
        self, instance: str, rows: list[dict[str, Any]], gone: set[str], batch: str
    ) -> dict[str, int]:
        kinds = [
            r
            for r in rows
            if r.get("was") and r["id"] not in gone and not any(r.get(k) for k in NOTE_KEYS)
        ]
        lessons = f"MATCH (l:{self.lesson} {{instance:$instance, lesson_id:row.lesson}}) "
        return {
            "relabelled": self._write(
                f"UNWIND $rows AS row MATCH (n:{self.note} {{instance:$instance, note_id:row.id}}) "
                "WHERE coalesce(n.status,'active')='active' AND n.kind=row.was "
                "SET n.kind_was=n.kind, n.kind=row.kind, n.kind_reason=row.reason, "
                "n.kind_batch=$batch RETURN count(n) AS n",
                instance=instance,
                rows=kinds,
                batch=batch,
            ),
            "retired": self._write(
                f"UNWIND $rows AS row {lessons}WHERE l.status='reviewed' "
                "SET l.status='retired', l.retired_reason=row.reason, l.retired_batch=$batch "
                "RETURN count(l) AS n",
                instance=instance,
                batch=batch,
                rows=[
                    {"lesson": r["retire_lesson"], "reason": r["reason"]}
                    for r in rows
                    if r.get("retire_lesson")
                ],
            ),
            "marked_wrong": self._write(
                f"UNWIND $rows AS row {lessons}WHERE l.status='reviewed' "
                "SET l.wrong_reason=row.reason, l.wrong_batch=$batch RETURN count(l) AS n",
                instance=instance,
                batch=batch,
                rows=[
                    {"lesson": r["wrong_lesson"], "reason": r["reason"]}
                    for r in rows
                    if r.get("wrong_lesson")
                ],
            ),
            "scoped": self._write(
                f"UNWIND $rows AS row {lessons}"
                "WHERE NOT coalesce(l.status,'') IN ['retired','merged'] "
                "SET l.scope=row.scope, l.applies_to=row.applies_to, l.scope_batch=$batch "
                "RETURN count(l) AS n",
                instance=instance,
                batch=batch,
                rows=[
                    {
                        "lesson": r["scope_lesson"],
                        "scope": r["scope"],
                        "applies_to": r.get("applies_to", ""),
                    }
                    for r in rows
                    if r.get("scope_lesson")
                ],
            ),
        }

    def undo(self, instance: str, batch: str) -> dict[str, int]:
        """Put back everything this batch changed."""
        note = f"MATCH (n:{self.note} {{instance:$instance}}) "
        lesson = f"MATCH (l:{self.lesson} {{instance:$instance}}) "
        steps = {
            "kinds": f"{note}WHERE n.kind_batch=$batch SET n.kind=n.kind_was "
            "REMOVE n.kind_was, n.kind_reason, n.kind_batch RETURN count(n) AS n",
            "dropped": f"{note}WHERE n.dropped_batch=$batch AND n.status='dropped' "
            "SET n.status='active' REMOVE n.dropped_reason, n.dropped_batch RETURN count(n) AS n",
            "outdated": f"{note}WHERE n.outdated_batch=$batch AND n.status='outdated' "
            "SET n.status='active' REMOVE n.superseded_by, n.outdated_reason, n.outdated_batch "
            "RETURN count(n) AS n",
            "links": f"{note}MATCH (n)-[u:{UNFIT} {{unfit_batch:$batch}}]->(l) "
            "CREATE (n)-[r:EPISODE_OF]->(l) SET r += properties(u) "
            "REMOVE r.unfit_reason, r.unfit_batch DELETE u RETURN count(r) AS n",
            "restated": f"{note}MATCH (n)-[e:EPISODE_OF {{restates_batch:$batch}}]->() "
            "SET e.event=e.event_was REMOVE e.event_was, e.restates_batch RETURN count(e) AS n",
            "lessons": f"{lesson}WHERE l.retired_batch=$batch AND l.status='retired' "
            "SET l.status='reviewed' REMOVE l.retired_reason, l.retired_batch RETURN count(l) AS n",
            "wrong": f"{lesson}WHERE l.wrong_batch=$batch "
            "REMOVE l.wrong_reason, l.wrong_batch RETURN count(l) AS n",
            "scopes": f"{lesson}WHERE l.scope_batch=$batch "
            "REMOVE l.scope, l.applies_to, l.scope_batch RETURN count(l) AS n",
        }
        return {
            name: self._write(text, instance=instance, batch=batch) for name, text in steps.items()
        }


def add_audit_arguments(parser: argparse.ArgumentParser) -> None:
    """``anamnema audit --file F --batch NAME [--apply]`` or ``--undo --batch NAME [--apply]``;
    a lookup by ``--request-id`` needs neither."""
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--file", type=Path, help="corrections, one JSON line each")
    action.add_argument("--undo", action="store_true", help="put the whole batch back")
    parser.add_argument("--batch", required=True, help="the name every change is kept under")
    parser.add_argument("--apply", action="store_true", help="do it; without, only count")


def part_digest(rows: list[dict[str, Any]]) -> str:
    """One audit part's digest: its rows in order, normalized, so the manifest can hold it."""
    normal = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(normal.encode()).hexdigest()
