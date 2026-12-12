"""One web facts file stored by the memory service, once per request id.

The file is typed here, so input wrong in itself is refused before anything is reserved and the
client can move it aside; an outage or an unknown outcome is never such a refusal. The draft
archives the facts' records and runs the repeat judge, saving its plan; the commit writes the
notes, records the occurrences, places them and outdates the older of each changed pair in one
transaction, so a crash leaves none of it and a finish never asks the judge again.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anamnema.archive_models import digest
from anamnema.archive_mongo import MongoArchive
from anamnema.graph_store import GraphStore
from anamnema.memory_models import MemoryInputError
from anamnema.model_jobs import ModelJob, model_command
from anamnema.repeat_merge import MergeResult, restored_plan, saved_plan
from anamnema.search_services import CPUEncoder
from anamnema.service_http import Delivery
from anamnema.setup_config import Nonempty, StrictModel
from anamnema.web_store import WebRepeatMerger, WebServices, WebStorePolicy, WebStorer


class WebFactBody(StrictModel):
    """One extracted fact, as the facts file keeps it."""

    id: Nonempty
    text: Nonempty
    source: Nonempty
    basis: Nonempty
    date: Nonempty


class WebFactsFile(StrictModel):
    """One facts file, as the web extraction writes it."""

    capture: Nonempty
    session: str | None = None
    agent: str | None = None
    tool: str | None = None
    at: Nonempty
    facts: tuple[WebFactBody, ...]
    fetch: str = ""
    fetch_prompt: str = ""


class WebStoreCommand(StrictModel):
    """One facts file to store for the bearer."""

    file: WebFactsFile


@dataclass(frozen=True)
class WebReach:
    """What storing a facts file needs on this service."""

    store: GraphStore
    archive: MongoArchive
    encoder: CPUEncoder
    merger: WebRepeatMerger | None
    policy: WebStorePolicy


def web_store_command(
    reach: WebReach, instance: str, request: WebStoreCommand, delivery: Delivery
) -> dict[str, Any]:
    """Store one facts file once per request id; its notes are the bearer's."""

    def job() -> ModelJob:
        # Checked before anything is reserved; a lookup reads the receipt alone.
        kept = request.file.model_dump(mode="json")
        storer = WebStorer(
            WebServices(reach.store, reach.archive, reach.encoder, reach.merger),
            reach.policy,
            instance,
            Path("web"),
        )
        try:
            records, notes = storer.prepared(kept)
        except (KeyError, TypeError, ValueError) as exc:
            raise MemoryInputError(f"the facts file is wrong in itself ({exc})") from exc
        fresh = [note for note in notes if not reach.store.known(instance, note.id)]
        by_id = {note.id: note for note in fresh}

        def draft(pinned: dict[str, Any], part: int) -> dict[str, Any]:
            reach.archive.verify(records, reach.archive.write(records))
            merger = reach.merger
            return saved_plan(merger.plan(fresh) if merger and fresh else MergeResult(fresh))

        def commit(
            bound: GraphStore, pinned: dict[str, Any], parts: list[dict[str, Any]]
        ) -> dict[str, Any]:
            held = WebStorer(
                WebServices(bound, reach.archive, reach.encoder),
                reach.policy,
                instance,
                Path("web"),
            )
            counts, outdated = held.effects(notes, len(fresh), restored_plan(parts[0], by_id))
            return {**counts, **outdated}

        judge = reach.merger.judge.identity if reach.merger else "no-repeat-merge"
        pin = {"capture": request.file.capture, "fresh": sorted(by_id)}
        return ModelJob(digest({"judge": judge}), lambda: pin, draft, commit)

    return model_command(reach.store, instance, request, delivery, job)
