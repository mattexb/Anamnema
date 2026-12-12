"""Explicit extraction with a model on this machine, its results kept by the memory service;
never runs in a dry-run."""

import argparse

from pydantic import JsonValue

from anamnema.archive_models import Snapshot
from anamnema.chunks import Chunk
from anamnema.extraction_config import extraction_config
from anamnema.extractor import Extractor
from anamnema.ingest_config import ArchiveSettings
from anamnema.local_journal import LocalJournal, journal_root
from anamnema.local_model import local_model
from anamnema.model_choice import model_choice
from anamnema.notes_policy import NotesPolicy
from anamnema.processing import Window
from anamnema.remote_cli import client_for
from anamnema.setup_config import SetupError, load_config
from anamnema.speech_policy import SpeechPolicy
from anamnema.transcript_client import RemoteResults, archive_snapshot


def apply(
    args: argparse.Namespace,
    snapshot: Snapshot,
    prepared: list[tuple[Window, tuple[Chunk, ...]]],
    archive: ArchiveSettings,
    notes: NotesPolicy,
    speech: SpeechPolicy,
) -> dict[str, JsonValue]:
    """Extract with the model on this machine and keep each chunk result on the memory service.
    The transcript records are archived there first; a batch held back stops the run before any
    model call, since the service rebuilds every chunk from its own archive."""
    setup = load_config(args.config)
    local = model_choice().model_for("notes").kind == "local"
    if local and setup.backend not in {"vulkan", "cpu"}:
        raise SetupError("extraction supports the local CPU/Vulkan llama.cpp route only")
    config = extraction_config(args.extraction_config)
    if local and (args.model_file.is_symlink() or not args.model_file.is_file()):
        raise SetupError("extraction requires an explicit regular model file")
    client = client_for(args)
    journal = LocalJournal(journal_root(args.journal_dir))
    finish = bool(args.finish)
    archived = archive_snapshot(client, journal, snapshot, (archive.batch_size, finish))
    if archived["held"]:
        return {
            "mode": "apply",
            "status": "partial",
            "archive_verified": False,
            "archive": archived,
            "model_calls": 0,
        }
    if not any(parts for _, parts in prepared):
        return {
            "mode": "apply",
            "archive_verified": True,
            "notes_generated": False,
            "model_calls": 0,
            "created_chunks": 0,
            "reused_chunks": 0,
            "notes": 0,
            "flagged_notes": 0,
        }
    provider = local_model(setup, archive, config, args.model_file, "notes")
    results = RemoteResults(client, journal, (config, notes, speech), finish)
    return Extractor(provider, results).run(prepared)
