"""The window-batch stages through the memory service: the client keeps its prepared window and
runs the notes model; the service archives, keeps each chunk result and stores the window.

Each stage looks its parts up before it sends anything, so a resumed job repeats no effect and
asks the model again for nothing already answered (the outbox keeps every validated answer). The
local payload is the client's only copy of the window for its own extraction, so it is retired
only once every stage of the job is durably complete.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from typing import Any

from anamnema.archive_models import Snapshot, digest
from anamnema.batch_config import WindowBatchConfig
from anamnema.batch_journal import BatchJournal
from anamnema.batch_models import BatchPlan, Metrics
from anamnema.batch_prepare import PreparedInputs, preparation_policy
from anamnema.binding import bindings
from anamnema.chunks import Chunk, chunks
from anamnema.extraction_config import ExtractionConfig, extraction_config
from anamnema.extractor import Extractor
from anamnema.ingest_config import archive_settings
from anamnema.local_journal import LocalJournal
from anamnema.local_model import local_model
from anamnema.memory_client import MemoryClient
from anamnema.model_provider import Provider
from anamnema.note_echo import hook_deliveries
from anamnema.notes_policy import NotesPolicy, notes_policy
from anamnema.notes_request import run_identity
from anamnema.processing import Window
from anamnema.remote_cli import client_for
from anamnema.setup_config import SetupError, load_config
from anamnema.speech_policy import SpeechPolicy, speech_policy
from anamnema.substrates.claude_speech import ClaudeSpeechReader
from anamnema.transcript_client import (
    Deliveries,
    RemoteResults,
    archive_snapshot,
    part_id,
    send_part,
    window_deliveries,
)
from anamnema.transcript_results import WindowResult

STORE_COUNTS = tuple(WindowResult.model_fields)
EXTRACT_COUNTS = ("created_chunks", "reused_chunks", "model_calls", "notes", "flagged_notes")


class PayloadRetirement:
    """The prepared window's local payload, removed only once the whole job is complete."""

    def __init__(self, inputs: PreparedInputs, instance: str, identity: str) -> None:
        self.inputs, self.instance, self.identity = inputs, instance, identity

    def retire_payload(self, journal: BatchJournal) -> bool:
        """Remove the payload when every stage succeeded; keep it while any stage is open.

        Raises:
            SetupError: When the journal does not match the prepared input.
        """
        journal.verify_input()
        if not journal.inspect().complete:
            return False
        return self.inputs.remove_payload(self.instance, self.identity)


class ServiceStages:
    """Archive, extract and store one prepared window through the memory service."""

    def __init__(
        self,
        prepared: tuple[PreparedInputs, str, str],
        reach: tuple[MemoryClient, LocalJournal, Provider],
        policies: tuple[ExtractionConfig, NotesPolicy, SpeechPolicy],
        settings: tuple[int, Deliveries | None],
    ) -> None:
        self.inputs, self.instance, self.identity = prepared
        self.client, self.journal, self.provider = reach
        self.policies = policies
        self.batch_size, self.deliveries = settings
        self.manifest = self.inputs.manifest(self.instance, self.identity)
        self.archive = PayloadRetirement(self.inputs, self.instance, self.identity)
        _, notes, speech = policies
        self.run_key = run_identity(self.provider.identity, notes, speech)
        self.profile = digest(
            {
                "model": self.provider.identity,
                "service": self.client.service.bind.model_dump(mode="json"),
                "notes": notes.model_dump(mode="json"),
                "speech": speech.model_dump(mode="json"),
                "extraction": policies[0].model_dump(mode="json"),
                "hook_deliveries": self.deliveries is not None,
            }
        )
        self._plan = BatchPlan(
            instance=self.instance,
            session=self.manifest.session,
            input_path=self.inputs.path(self.instance, self.identity),
            input_digest=self.manifest.identity,
            profile_digest=self.profile,
            stages=("archive", "extract", "store"),
        )

    def operations(self) -> dict[str, Callable[[], Metrics]]:
        return {"archive": self.archive_input, "extract": self.extract, "store": self.store}

    def plan(self) -> BatchPlan:
        return self._plan

    def archive_input(self) -> Metrics:
        window = self.inputs.load(self.instance, self.identity)
        records = (*window.records, window.boundary)
        payload = self.inputs.path(self.instance, self.identity).parent
        snapshot = Snapshot(
            payload / self.inputs.policy.payload_file,
            self.manifest.payload_sha256,
            records,
            0,
            0,
            window.boundary.kind == "closing",
        )
        done = archive_snapshot(self.client, self.journal, snapshot, (self.batch_size, True))
        if done["held"]:
            raise SetupError(f"the window's archive is held: {done['held'][0]}")
        return {"verified": True, "records": len(records), "batches": int(done["batches"])}

    def _parts(self, window: Window) -> tuple[Chunk, ...]:
        _, notes, speech = self.policies
        rows = ClaudeSpeechReader(speech).read(window).rows
        return chunks(rows, bindings(rows, notes), notes)

    def extract(self) -> Metrics:
        window = self.inputs.load(self.instance, self.identity)
        results = RemoteResults(self.client, self.journal, self.policies, True)
        found = Extractor(self.provider, results).run([(window, self._parts(window))])
        return _counters(found, EXTRACT_COUNTS)

    def store(self) -> Metrics:
        window = self.inputs.load(self.instance, self.identity)
        boundary = window.boundary
        body: dict[str, Any] = {
            "substrate": boundary.substrate,
            "session": boundary.session,
            "window": window.report()["key"],
            "run": self.run_key,
        }
        inside = window_deliveries(window, self.deliveries)
        if inside:
            body["deliveries"] = inside
        request_id = part_id(boundary.instance, "store-window", body)
        route = (self.client.service.store_window_path, WindowResult)
        answer = send_part(self.client, route, body, request_id, True)
        if "held" in answer:
            raise SetupError(f"the window's store is held: {answer}")
        return _counters(answer, STORE_COUNTS)


def _counters(result: dict[str, Any], keys: tuple[str, ...]) -> Metrics:
    counts: Metrics = {}
    for key in keys:
        value = result.get(key)
        if type(value) is not int:
            raise SetupError("batch stage returned invalid verified progress counters")
        counts[key] = value
    return counts


# The submission journal's folder under the jobs root: ids and progress, never transcript text.
SUBMISSIONS = "submissions"


def service_stages(config: WindowBatchConfig, identity: str) -> ServiceStages:
    """The stages through the memory service ``config`` names: this machine keeps its prepared
    window, its submission journal and its notes model, and opens no store."""
    setup, archive = load_config(config.setup_config), archive_settings(config.archive_config)
    execution = extraction_config(config.extraction_config)
    speech, notes = speech_policy(config.speech_config), notes_policy(config.notes_config)
    inputs = PreparedInputs(config.inputs_root, preparation_policy(config.preparation_policy))
    client = client_for(
        argparse.Namespace(
            instance=config.instance,
            service_config=config.service_config,
            config=config.setup_config,
            archive_config=config.archive_config,
        )
    )
    journal = LocalJournal(config.jobs_root / SUBMISSIONS)
    provider = local_model(setup, archive, execution, config.model_file, "notes")
    hooks = hook_deliveries(config.hook_state_dir) if config.hook_state_dir else None
    return ServiceStages(
        (inputs, config.instance, identity),
        (client, journal, provider),
        (execution, notes, speech),
        (archive.batch_size, hooks),
    )
