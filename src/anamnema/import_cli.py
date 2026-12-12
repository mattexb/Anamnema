"""Non-destructive transcript import under the single Anamnema command: the records are
archived, and the import completed, through the memory service alone."""

import argparse

from anamnema.ingest_config import archive_settings
from anamnema.local_journal import LocalJournal, journal_root
from anamnema.remote_cli import client_for
from anamnema.substrates.claude import ClaudeAdapter
from anamnema.transcript_client import archive_snapshot


def run_import(args: argparse.Namespace) -> dict[str, object]:
    """Prepare fully before any secret lookup or request; an apply archives the records in
    bounded batches, stages their order in bounded parts and asks the service for the import's
    receipt, which it keeps only once every record is verified. A held part is reported, and
    ``--finish`` resumes it."""
    settings = archive_settings(args.archive_config)
    snapshot = ClaudeAdapter(settings).read(
        args.file, args.instance, args.session, closed=args.closed
    )
    if not args.apply:
        return {**snapshot.summary(), "mode": "dry-run", "verified": False}
    client = client_for(args)
    journal = LocalJournal(journal_root(args.journal_dir))
    done = archive_snapshot(client, journal, snapshot, (settings.batch_size, args.finish))
    status = "partial" if done["held"] else "complete"
    return {**snapshot.summary(), "mode": "apply", "status": status, **done}
