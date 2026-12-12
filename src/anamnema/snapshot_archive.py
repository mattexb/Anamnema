"""Owned immutable snapshot insertion and exact independent Mongo read-back."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

from bson import BSON
from pydantic import Field, field_validator, model_validator
from pymongo.errors import PyMongoError

from anamnema.archive_models import canonical, digest
from anamnema.archive_mongo import MongoArchive
from anamnema.graph_store import MemoryDenied
from anamnema.memory_client import MemoryClient, Write, new_request_id
from anamnema.setup_config import Nonempty, SetupError, StrictModel, load_policy


class SnapshotArchivePolicy(StrictModel):
    """No alternate database, secret or private host is embedded in snapshot policy."""

    collection: Nonempty
    batch_size: int = Field(gt=0)
    pair_batch_size: int = Field(gt=0)
    pair_window_seconds: int = Field(gt=0)
    max_summaries: int = Field(gt=0)
    max_pair_bytes: int = Field(gt=0)

    @model_validator(mode="after")
    def safe_collection(self) -> SnapshotArchivePolicy:
        """Keep collection selection distinct from arbitrary Mongo command syntax."""
        if re.fullmatch(r"[A-Za-z]\w*", self.collection, re.ASCII) is None:
            raise ValueError("invalid snapshot collection name")
        return self


def snapshot_archive_policy(path: Path | None = None) -> SnapshotArchivePolicy:
    """Load a complete packaged or explicit policy without connecting to the archive."""
    return load_policy(
        SnapshotArchivePolicy,
        "snapshot_archive.json",
        path,
        "invalid snapshot archive policy ({kind})",
    )


class PairStatus(StrEnum):
    """Source pairing states, distinct from operational command success/failure."""

    PENDING = "pending"
    PAIRED = "paired"
    AMBIGUOUS = "ambiguous"
    UNPAIRED = "unpaired"


class MongoSnapshots:
    """Snapshots are immutable archive events, never reclassified as native dialogue."""

    def __init__(self, archive: MongoArchive, policy: SnapshotArchivePolicy) -> None:
        if policy.collection in archive.settings.collections.values():
            raise SetupError("snapshot collection must differ from native archive collections")
        self.archive, self.policy = archive, policy

    @staticmethod
    def document(instance: str, session: str, text: str, written_at: str) -> dict[str, Any]:
        """Scope the content identity by assistant and session; keep first-write provenance."""
        hashed = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return {
            "_id": digest(["snapshot", instance, session, hashed]),
            "instance": instance,
            "session": session,
            "substrate": "claude",
            "sha256": hashed,
            "snapshot_digest": hashlib.sha256(text.rstrip().encode("utf-8")).hexdigest(),
            "text": text,
            "written_at": written_at,
            "pair_status": PairStatus.PENDING,
        }

    def ensure_schema(self) -> None:
        """Only apply creates indexes for the real owned lookup paths."""
        try:
            self.archive.database[self.policy.collection].create_index(
                [("instance", 1), ("session", 1), ("pair_status", 1)]
            )
            self.archive.database[self.archive.settings.collections["summary"]].create_index(
                [("instance", 1), ("session", 1)]
            )
        except PyMongoError as exc:
            raise SetupError(
                f"snapshot archive indexes unavailable ({type(exc).__name__})"
            ) from exc

    def keep(self, document: dict[str, Any]) -> bool:
        """Never overwrite an earlier source, even if its body or owner has become corrupt."""
        if len(BSON.encode(document)) > self.archive.settings.max_document_bytes:
            raise SetupError("snapshot exceeds archive document bound; local file retained")
        try:
            result = self.archive.database[self.policy.collection].update_one(
                {"_id": document["_id"]},
                {"$setOnInsert": document},
                upsert=True,
            )
            return result.upserted_id is not None
        except PyMongoError as exc:
            raise SetupError(
                f"snapshot archive write failed ({type(exc).__name__}); safe to retry"
            ) from exc

    def verify(self, document: dict[str, Any], inserted: bool) -> None:
        """Re-read source and ownership, not merely cached hashes or write acknowledgements."""
        try:
            stored = self.archive.database[self.policy.collection].find_one(
                {"_id": document["_id"]}
            )
        except PyMongoError as exc:
            raise SetupError(
                f"snapshot read-back failed ({type(exc).__name__}); local file retained"
            ) from exc
        keys = ("_id", "instance", "session", "substrate", "text", "sha256", "snapshot_digest")
        try:
            matches = stored is not None and canonical(
                {k: stored.get(k) for k in keys}
            ) == canonical({k: document[k] for k in keys})
        except (TypeError, ValueError) as exc:
            raise SetupError(
                "snapshot read-back has malformed fields; local file retained"
            ) from exc
        if not matches or stored is None:
            raise SetupError("snapshot read-back content or ownership differs; local file retained")
        if hashlib.sha256(stored["text"].encode("utf-8")).hexdigest() != document["sha256"]:
            raise SetupError("snapshot read-back hash differs; local file retained")
        try:
            timestamp = datetime.fromisoformat(stored["written_at"])
        except (KeyError, TypeError, ValueError) as exc:
            raise SetupError("snapshot archive timestamp is invalid; local file retained") from exc
        if timestamp.tzinfo is None or (
            inserted and stored["written_at"] != document["written_at"]
        ):
            raise SetupError("snapshot archive timestamp differs; local file retained")


class SnapshotCommand(StrictModel):
    """One compaction snapshot of the bearer's session, named by the id the client computed."""

    id: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    session: Nonempty
    text: Nonempty
    written_at: Nonempty

    @field_validator("written_at")
    @classmethod
    def zoned(cls, value: str) -> str:
        """A time with its zone, checked before anything is kept and kept as sent: the id holds
        no time, so a first write with a bad one would stand in the way of the right one."""
        try:
            moment = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError("written_at is not an ISO time") from exc
        if moment.tzinfo is None:
            raise ValueError("written_at needs its time zone")
        return value


def snapshot_command(
    snapshots: MongoSnapshots, instance: str, request: SnapshotCommand
) -> dict[str, Any]:
    """Keep one snapshot for the bearer, set on insert, then read it back and verify it; the
    document is rebuilt here, so its id must be the one the client computed.

    Raises:
        MemoryDenied: When the id is not this snapshot's for the bearer.
        SetupError: When the archive cannot keep it or the read-back differs.
    """
    document = MongoSnapshots.document(instance, request.session, request.text, request.written_at)
    if document["_id"] != request.id:
        raise MemoryDenied("the snapshot's id is not this assistant's snapshot; nothing was kept")
    snapshots.ensure_schema()
    inserted = snapshots.keep(document)
    snapshots.verify(document, inserted)
    return {"id": document["_id"], "inserted": inserted, "verified": True}


class RemoteSnapshots:
    """The service's snapshot collection, as ``SnapshotSync.apply`` uses it: each snapshot is
    sent once under its own id and verified there before the local file is removed."""

    def __init__(self, client: MemoryClient, policy: SnapshotArchivePolicy) -> None:
        self.client, self.policy = client, policy
        self._answers: dict[str, bool] = {}

    document = staticmethod(MongoSnapshots.document)

    def ensure_schema(self) -> None:
        """The service indexes its own collection."""

    def keep(self, document: dict[str, Any]) -> bool:
        """Send the snapshot; True when it is new there.

        Raises:
            SetupError: When it is over the request bound or the service cannot be reached;
                the local file is retained.
        """
        body = {key: document[key] for key in ("session", "text", "written_at")}
        write = Write(str(document["_id"]), expect=("id", "inserted", "verified"))
        answer = self.client.write(
            self.client.service.snapshot_archive_path, {"id": document["_id"], **body}, write
        )
        if answer["id"] != document["_id"] or answer["verified"] is not True:
            raise SetupError("the service kept a different snapshot; local file retained")
        self._answers[str(document["_id"])] = bool(answer["inserted"])
        return bool(answer["inserted"])

    def pair(self, instance: str, session: str) -> dict[str, Any]:
        """Settle the session's pending snapshots against its archived summaries, on the
        service; the answer is the pairing report. The owner is the bearer's, so ``instance``
        is the one this client was opened for and is not sent.

        Raises:
            SetupError: When the answer is not a pairing report.
        """
        report = self.client.write(
            self.client.service.snapshot_pair_path,
            {"session": session},
            Write(new_request_id(), expect=()),
        )
        if not isinstance(report.get("blocked_snapshots"), int):
            raise SetupError("the service's pairing answer is not a pairing report")
        return report

    def verify(self, document: dict[str, Any], inserted: bool) -> None:
        """The service read the snapshot back before answering; only that answer is checked.

        Raises:
            SetupError: When no verified answer was received for this snapshot.
        """
        if self._answers.get(str(document["_id"])) is not inserted:
            raise SetupError("no verified answer for this snapshot; local file retained")


class SnapshotPairCommand(StrictModel):
    """One session of the bearer whose pending snapshots are settled against its summaries."""

    session: Nonempty
