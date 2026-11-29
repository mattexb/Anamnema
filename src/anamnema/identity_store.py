"""The critical identity entries in the store, and the ``identity`` command that keeps their boot
file current.

Ported from the source project (7b8d1c9, alignment feature 9, 2026-11-28): ``cli/identity.py`` and the
CRITICAL observations of ``graph_entities.py`` (``memory_add_observations``,
``memory_tombstone``, ``memory_critical``). The entries live in the store; session start reads
them from the boot file, so the identity base loads even when the store cannot be reached.
Every change rewrites the file at once, so the file never lags the store by
a forgotten export.

Anamnema has no observation layer on entities, so an entry is its own node (``identity_label``),
about one live entity, and a drop keeps it with its reason. The file goes to an explicit,
instance-owned path (``--file``), never a private default; list it in the continuity
deployment's ``identity_files`` so session start reads it.
"""

import argparse
import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from neo4j import ManagedTransaction

from anamnema.archive_models import digest
from anamnema.card_graph import CardGraph
from anamnema.graph_store import GraphStore, MemoryConflict, MemoryDenied, query
from anamnema.identity_boot import export_boot
from anamnema.setup_config import SetupError

LOGGER = logging.getLogger(__name__)
ACTIONS = ("export", "add", "drop")


class IdentityStore:
    """One assistant's critical identity entries."""

    def __init__(self, store: GraphStore) -> None:
        self.store = store
        self.label = store.settings.identity_label

    def add(self, instance: str, entity: str, text: str) -> str:
        """A new entry about one live entity; the same text on the same entity is refused."""
        content = text.strip()
        if not content or len(content) > self.store.settings.max_note_characters:
            raise SetupError("an identity entry needs its text, within the note bound")
        identity = uuid.uuid4().hex
        s = self.store.settings

        def work(tx: ManagedTransaction) -> None:
            found = query(
                tx,
                f"MATCH (e:{s.entity_label} {{id:$key, instance:$instance}}) "
                "WHERE e.status <> 'dropped' RETURN e.type AS type",
                key=CardGraph.key(instance, entity),
                instance=instance,
            )
            if not found:
                raise MemoryDenied(f"no live entity named exactly {entity!r}")
            if query(
                tx,
                f"MATCH (i:{self.label} {{instance:$instance, content:$content}})"
                f"-[:IDENTITY_OF]->(e:{s.entity_label} {{id:$key}}) "
                "WHERE i.dropped_at IS NULL RETURN i.id AS id",
                instance=instance,
                key=CardGraph.key(instance, entity),
                content=content,
            ):
                raise MemoryConflict(f"{entity!r} already holds that entry")
            # The entry points at the entity node, so a rename or a drop reaches it
            # (the source project reads the entity through its ABOUT link at every export).
            query(
                tx,
                f"MATCH (e:{s.entity_label} {{id:$entity}}) "
                f"CREATE (i:{self.label})-[:IDENTITY_OF]->(e) "
                "SET i.id=$key, i.uuid=$uuid, i.instance=$instance, i.content=$content, "
                "i.created_at=$now, i.changed_at=$now",
                entity=CardGraph.key(instance, entity),
                key=digest([instance, identity]),
                uuid=identity,
                instance=instance,
                content=content,
                now=datetime.now(UTC).isoformat(),
            )

        self.store.write(work)
        return identity

    def drop(self, instance: str, identity: str, reason: str) -> None:
        """The entry goes from the boot file; it is kept with why."""
        if not reason.strip():
            raise SetupError("identity drop needs a reason")

        def work(tx: ManagedTransaction) -> None:
            rows = query(
                tx,
                f"MATCH (i:{self.label} {{id:$key, instance:$instance}}) "
                "WHERE i.dropped_at IS NULL "
                "SET i.dropped_at=$now, i.changed_at=$now, i.dropped_why=$reason "
                "RETURN i.uuid AS uuid",
                key=digest([instance, identity]),
                instance=instance,
                now=datetime.now(UTC).isoformat(),
                reason=reason.strip(),
            )
            if not rows:
                raise MemoryDenied(f"no live identity entry with the id {identity!r}")

        self.store.write(work)

    def critical(self, instance: str) -> dict[str, Any]:
        """One coherent read: the live entries of live entities, under each entity's current
        name and type, and the revision: the last change of any entry or of its entity, so a
        drop or a rename of the entity moves it too (the source project ``memory_critical``)."""
        rows = self.store.read(
            f"MATCH (i:{self.label} {{instance:$instance}})-[:IDENTITY_OF]->"
            f"(e:{self.store.settings.entity_label}) "
            "RETURN i.uuid AS uuid, e.name AS entity, e.type AS entity_type, "
            "i.content AS content, i.created_at AS created_at, i.changed_at AS changed_at, "
            "i.dropped_at AS dropped_at, e.status AS status, "
            "toString(e.updated_at) AS entity_changed",
            instance=instance,
        )
        times = [
            moment
            for row in rows
            for moment in (_moment(row["changed_at"]), _moment(row["entity_changed"]))
            if moment is not None
        ]
        revision = max(times).isoformat() if times else ""
        live = [
            {k: row[k] for k in ("uuid", "entity", "entity_type", "content", "created_at")}
            for row in rows
            if row["dropped_at"] is None and row["status"] != "dropped"
        ]
        return {"revision": revision, "rows": live}


def _moment(value: object) -> datetime | None:
    """A stored time as an aware UTC moment: the store and Python write them differently, so
    they are compared as times, never as text."""
    if not value:
        return None
    moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return (moment if moment.tzinfo else moment.replace(tzinfo=UTC)).astimezone(UTC)


def add_identity_arguments(parser: argparse.ArgumentParser) -> None:
    """``anamnema identity export|add|drop --instance ID --file PATH``."""
    parser.add_argument("action", choices=ACTIONS)
    parser.add_argument("--file", type=Path, required=True, help="the boot file it writes")
    parser.add_argument("--entity", help="add: the entity the entry is about, its exact name")
    parser.add_argument("--text", help="add: the entry")
    parser.add_argument("--id", dest="entry", help="drop: the entry's uuid, as the file shows")
    parser.add_argument("--reason", help="drop: why the entry goes")


def run_identity(args: argparse.Namespace, store: GraphStore) -> dict[str, Any]:
    """Add or drop an entry, then write the boot file from one read; ``export`` only writes."""
    path = Path(args.file).expanduser()
    if not path.is_absolute():
        raise SetupError("the boot file must be an absolute path")
    identity = IdentityStore(store)
    instance = str(args.instance)
    change: dict[str, Any] | None = None
    if args.action == "add":
        if not args.entity or not args.text:
            raise SetupError("identity add needs --entity and --text")
        change = {"added": identity.add(instance, args.entity, args.text), "entity": args.entity}
    elif args.action == "drop":
        if not args.entry or not args.reason:
            raise SetupError("identity drop needs --id and --reason")
        identity.drop(instance, args.entry, args.reason)
        change = {"dropped": args.entry, "reason": args.reason}
    written = export_boot(lambda: identity.critical(instance), path, instance)
    LOGGER.info("identity %s: boot file %s %s", args.action, path, written)
    return {"instance": instance, "file": str(path), "change": change, "boot_file": written}
