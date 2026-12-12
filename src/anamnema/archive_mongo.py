"""Neutralized idempotent upserts and independently checked Mongo read-back."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from pydantic import JsonValue
from pymongo import UpdateOne
from pymongo.database import Database
from pymongo.errors import PyMongoError

from anamnema.archive_codec import decode_source, encode_record, recover_record
from anamnema.archive_models import Kind, Record, Snapshot, canonical, digest
from anamnema.ingest_config import ArchiveSettings
from anamnema.setup_config import SetupError


class MongoArchive:
    """No deletes, replacements or private defaults; only explicit target databases."""

    def __init__(self, database: Database[dict[str, Any]], settings: ArchiveSettings) -> None:
        if not database.write_concern.acknowledged:
            raise SetupError("archive requires acknowledged writes")
        self.database = database
        self.settings = settings

    def write(self, records: list[Record]) -> set[str]:
        """Set-on-insert preserves earlier provenance and makes replay resumable."""
        grouped: dict[Kind, list[Record]] = defaultdict(list)
        for record in records:
            grouped[record.kind].append(record)
        inserted: set[str] = set()
        try:
            for kind, rows in grouped.items():
                operations = [
                    UpdateOne(
                        {"_id": row.identity},
                        {"$setOnInsert": encode_record(row, self.settings)},
                        upsert=True,
                    )
                    for row in rows
                ]
                result = self.database[self.settings.collections[kind]].bulk_write(operations)
                inserted.update(rows[index].identity for index in (result.upserted_ids or {}))
        except PyMongoError as exc:
            # Driver errors can contain entire records, authentication URIs or failed operations.
            raise SetupError(f"archive write failed ({type(exc).__name__}); safe to rerun") from exc
        return inserted

    def verify(self, records: list[Record], inserted: set[str] | None = None) -> None:
        """Recompute source content, not merely compare counts or stored digest fields."""
        grouped: dict[Kind, list[Record]] = defaultdict(list)
        for record in records:
            grouped[record.kind].append(record)
        try:
            for kind, rows in grouped.items():
                wanted = {row.identity: row for row in rows}
                found = list(
                    self.database[self.settings.collections[kind]].find(
                        {"_id": {"$in": list(wanted)}}
                    )
                )
                if len(found) != len(wanted):
                    raise SetupError("archive read-back is incomplete; no completed receipt")
                for document in found:
                    self._verify_document(document, wanted, inserted)
        except PyMongoError as exc:
            raise SetupError(
                f"archive read-back failed ({type(exc).__name__}); safe to rerun"
            ) from exc

    def _verify_document(
        self, document: dict[str, Any], wanted: dict[str, Record], inserted: set[str] | None
    ) -> None:
        """One stored document must match the record it was written from."""
        identity = document.get("_id")
        expected = wanted.get(identity) if isinstance(identity, str) else None
        if expected is None or digest(decode_source(document, self.settings)) != digest(
            expected.source
        ):
            raise SetupError("archive source differs; no completed receipt")
        if canonical({key: document.get(key) for key in expected.core()}) != canonical(
            expected.core()
        ):
            raise SetupError("archive ownership/identity differs; no completed receipt")
        line = document.get("source_line")
        if type(line) is not int or line < 1:
            raise SetupError("archive source line is invalid; no completed receipt")
        if inserted and identity in inserted and line != expected.source_line:
            raise SetupError("new archive source line differs; no completed receipt")

    def restore(self, instance: str, kind: Kind, identities: tuple[str, ...]) -> tuple[Record, ...]:
        """Recover only an explicit owned bounded identity set, retaining requested order."""
        if (
            not instance
            or not 1 <= len(identities) <= self.settings.batch_size
            or len(set(identities)) != len(identities)
        ):
            raise SetupError("archive restore request exceeds configured count or repeats an id")
        if kind not in self.settings.collections:
            raise SetupError("archive restore record kind is unavailable")
        try:
            documents = self.database[self.settings.collections[kind]].find(
                {"_id": {"$in": list(identities)}, "instance": instance}
            )
            found: dict[str, Record] = {}
            total = 0
            for document in documents:
                record = recover_record(document, self.settings)
                total += len(canonical(record.source))
                if total > self.settings.max_file_bytes:
                    raise SetupError("archive restore exceeds configured byte bound")
                if (
                    record.instance != instance
                    or record.kind != kind
                    or record.identity not in identities
                ):
                    raise SetupError("archive restore ownership/kind differs")
                found[record.identity] = record
        except PyMongoError as exc:
            raise SetupError(f"archive restore failed ({type(exc).__name__})") from exc
        if len(found) != len(identities):
            raise SetupError("archive restore is incomplete or belongs to another assistant")
        return tuple(found[identity] for identity in identities)

    def named_lines(
        self, instance: str, session: tuple[str, str], identities: tuple[str, ...]
    ) -> dict[str, int]:
        """The source line of each record named that this archive holds for ``instance`` in
        that session (its substrate and id); one not held is absent.

        Raises:
            SetupError: When the archive cannot be read.
        """
        substrate, name = session
        found: dict[str, int] = {}
        try:
            for kind in ("conversation", "summary", "closing"):
                documents = self.database[self.settings.collections[kind]].find(
                    {
                        "_id": {"$in": list(identities)},
                        "instance": instance,
                        "substrate": substrate,
                        "session": name,
                    },
                    {"source_line": 1},
                )
                for document in documents:
                    line = document.get("source_line")
                    if type(line) is int:
                        found[str(document["_id"])] = line
        except PyMongoError as exc:
            raise SetupError(f"archive read failed ({type(exc).__name__})") from exc
        return found

    def stage_part(self, part: dict[str, JsonValue], identities: list[str], last: int) -> None:
        """Keep one part of a snapshot's ordered membership (``part`` names its owner, session,
        manifest and index), set on insert and read back, so staging it again changes nothing.

        Raises:
            SetupError: When it cannot be written, or a different part is kept under its key.
        """
        document: dict[str, JsonValue] = {
            "_id": digest(["manifest-part", part]),
            "manifest_part": part,
            "identities": list[JsonValue](identities),
            "last_line": last,
        }
        try:
            collection = self.database[self.settings.collections["receipt"]]
            collection.update_one({"_id": document["_id"]}, {"$setOnInsert": document}, upsert=True)
            if canonical(collection.find_one({"_id": document["_id"]})) != canonical(document):
                raise SetupError("a different manifest part is kept under this key")
        except PyMongoError as exc:
            raise SetupError(f"manifest part failed ({type(exc).__name__}); safe to rerun") from exc

    def staged_parts(self, part: dict[str, JsonValue], count: int) -> list[dict[str, Any]]:
        """The kept parts 0 to ``count - 1`` of one manifest (``part`` names it, without an
        index), in order; a missing one is absent.

        Raises:
            SetupError: When the archive cannot be read.
        """
        keys = [digest(["manifest-part", {**part, "part": index}]) for index in range(count)]
        try:
            collection = self.database[self.settings.collections["receipt"]]
            found = {doc["_id"]: doc for doc in collection.find({"_id": {"$in": keys}})}
        except PyMongoError as exc:
            raise SetupError(f"archive read failed ({type(exc).__name__})") from exc
        return [found[key] for key in keys if key in found]

    def session_records(
        self, instance: str, session: tuple[str, str], limit: int
    ) -> tuple[Record, ...]:
        """Every archived record of one session of ``instance`` (its substrate and id), in the
        order the transcript holds them: by source line. More than ``limit`` is refused.

        Raises:
            SetupError: When the archive cannot be read or the session is over ``limit``.
        """
        substrate, name = session
        found: list[Record] = []
        try:
            # Every kind has its collection: the settings refuse a missing one.
            for kind in ("conversation", "summary", "closing"):
                documents = self.database[self.settings.collections[kind]].find(
                    {"instance": instance, "substrate": substrate, "session": name}
                )
                for document in documents:
                    found.append(recover_record(document, self.settings))
                    if len(found) > limit:
                        raise SetupError(f"the session holds over {limit} records; refused")
        except PyMongoError as exc:
            raise SetupError(f"archive session read failed ({type(exc).__name__})") from exc
        # A closing record shares the line of the record it closes and comes after it.
        return tuple(
            sorted(
                found,
                key=lambda record: (record.source_line, record.kind == "closing", record.identity),
            )
        )

    def complete(self, snapshot: Snapshot, records: list[Record]) -> str | None:
        """A deterministic receipt exists only after all imported records verify; its id."""
        if not records:
            return None
        first = records[0]
        owner = (first.instance, first.substrate, first.session)
        source = (snapshot.sha256, snapshot.closed)
        return self.completed(owner, source, [row.identity for row in records])

    def completed(
        self, owner: tuple[str, str, str], source: tuple[str, bool], identities: list[str]
    ) -> str:
        """The snapshot's receipt, for the records named in order, once they are verified: who
        and which session it is (``owner``), the source digest and whether it was closed."""
        instance, substrate, session = owner
        body: dict[str, JsonValue] = {
            "schema_version": self.settings.schema_version,
            "instance": instance,
            "session": session,
            "substrate": substrate,
            "source_sha256": source[0],
            "closed": source[1],
            "records": len(identities),
            "records_digest": digest(list[JsonValue](identities)),
        }
        receipt: dict[str, JsonValue] = {"_id": digest(body), **body}
        try:
            collection = self.database[self.settings.collections["receipt"]]
            collection.update_one({"_id": receipt["_id"]}, {"$setOnInsert": receipt}, upsert=True)
            if canonical(collection.find_one({"_id": receipt["_id"]})) != canonical(receipt):
                raise SetupError("archive receipt read-back differs")
        except PyMongoError as exc:
            raise SetupError(
                f"archive receipt failed ({type(exc).__name__}); safe to rerun"
            ) from exc
        return str(receipt["_id"])
