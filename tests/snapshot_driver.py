"""The memory service's side of a snapshot sync, in process: the snapshot store the service
keeps and verifies, and the pairing it runs for the bearer. The sync tests drive it with a real
archive, without a server between them."""

from typing import Any

from anamnema.snapshot_archive import MongoSnapshots
from anamnema.snapshot_pairing import SnapshotPairing


class ServedSnapshots(MongoSnapshots):
    """``MongoSnapshots`` with the pairing the ``snapshot-pair`` route runs."""

    def pair(self, instance: str, session: str) -> dict[str, Any]:
        return SnapshotPairing(self, instance).run(session)
