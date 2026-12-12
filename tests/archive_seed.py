"""Seed a disposable archive the way the service archives: bounded batches written, read back
and verified, then the snapshot's completion receipt."""

from anamnema.archive_models import Record, Snapshot
from anamnema.archive_mongo import MongoArchive


def import_snapshot(snapshot: Snapshot, archive: MongoArchive) -> dict[str, object]:
    """Write and verify every record of ``snapshot`` once, then complete it; a rerun is safe."""
    unique: dict[str, Record] = {}
    for row in snapshot.records:
        unique.setdefault(row.identity, row)
    records = list(unique.values())
    inserted = 0
    size = archive.settings.batch_size
    for batch in (records[start : start + size] for start in range(0, len(records), size)):
        new_ids = archive.write(batch)
        inserted += len(new_ids)
        archive.verify(batch, new_ids)
    archive.complete(snapshot, records)
    return {
        **snapshot.summary(),
        "mode": "apply",
        "verified": True,
        "inserted": inserted,
        "already_present": len(records) - inserted,
        "exact_source_repeats": len(snapshot.records) - len(records),
    }
