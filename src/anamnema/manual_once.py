"""``remember`` and ``decide`` through the service: an archived original and its note, once per
request id.

The archive and the graph share no transaction, so the write is staged under its receipt:

- **accepted**: reserved before any effect, holding the checked entry and its fixed time. The
  archived original's identity follows from them, so writing it again adds nothing, and the
  stored original is verified by its content, not only by its identity.
- **stored**: the note, its topic placement and its hand card links commit in one graph
  transaction that first takes the receipt's write lock and marks it stored with its result.

The model steps are not run here: a card's rebuild, the note's activity links and its lesson
placement are left to the finishing chain, and the result says so, as the command line said
when no model was given. So core success means the note is stored; enrichment is pending.

A lookup only reads the state. A finish (the same request id, sent again with ``finish``)
completes an accepted request from what was reserved; it never creates one. A second
submission of an id that is accepted and not stored is refused, not run.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from neo4j import ManagedTransaction

from anamnema.card_graph import CardGraph
from anamnema.card_policy import card_policy
from anamnema.graph_store import GraphStore, StoreUnavailable
from anamnema.graph_topics import GraphTopics
from anamnema.manual_memory import (
    ADVICE_KINDS,
    Checked,
    Entry,
    checked_entry,
    manual_note,
    manual_record,
    note_id,
    stored_result,
)
from anamnema.memory_sources import SourceLookup
from anamnema.receipts import (
    ACCEPTED,
    STORED,
    Receipt,
    RequestInProgress,
    locked,
    look_up,
    receipt_for,
    reserve,
    settle,
)
from anamnema.search_services import CPUEncoder
from anamnema.service_http import Delivery
from anamnema.setup_config import Nonempty, SetupError, StrictModel
from anamnema.speech_policy import SpeechPolicy

OPERATION = "remember"
CHAIN = "left to the finishing chain"


class RememberCommand(StrictModel):
    """``anamnema remember``'s arguments; ``decide`` sends its decision note as one of these."""

    kind: Nonempty
    text: Nonempty
    author: Nonempty | None = None
    session: Nonempty | None = None
    record: Nonempty | None = None
    entities: list[Nonempty] = []
    event_time: Nonempty | None = None
    project: Nonempty | None = None
    said_by: Nonempty | None = None


@dataclass(frozen=True)
class Manual:
    """What a handwritten entry needs on the service: the stores, the encoder, the speech rules."""

    store: GraphStore
    sources: SourceLookup
    encoder: CPUEncoder
    speech: SpeechPolicy


def remember_command(
    manual: Manual, instance: str, request: RememberCommand, delivery: Delivery
) -> dict[str, Any]:
    """Look up, finish or submit one handwritten entry for the bearer's instance."""
    if delivery.request_id is None:
        raise SetupError("a remember needs a request id")
    receipt = receipt_for(instance, delivery.request_id, OPERATION, request.model_dump(mode="json"))
    if delivery.resolve:
        return _state(instance, look_up(manual.store, receipt))
    if delivery.finish:
        kept = look_up(manual.store, receipt)
    else:
        asked = Entry(
            request.kind,
            request.text,
            request.author or instance,
            request.session,
            request.record,
            tuple(request.entities),
            request.event_time,
            request.project,
            request.said_by,
        )
        checked = checked_entry(manual.store, manual.sources, manual.speech, instance, asked)
        held = {"entry": asdict(checked.entry), "at": datetime.now(UTC).isoformat()}
        found = reserve(manual.store, receipt, held)
        kept = found or {"state": ACCEPTED, "held": held}
        if found is not None and found["state"] == ACCEPTED:
            raise RequestInProgress(
                "this request id is accepted and not stored yet: look it up, or finish it "
                "with --finish; a second submission does not run it"
            )
    if kept["state"] == STORED:
        return {**kept["result"], "replayed": True}
    return _finish(manual, instance, receipt, kept["held"])


def _entry(held: dict[str, Any]) -> Entry:
    kept = held["entry"]
    return Entry(
        kept["kind"],
        kept["text"],
        kept["author"],
        kept["session"],
        kept["record"],
        tuple(kept["entities"]),
        kept["event_time"],
        kept["project"],
        kept["said_by"],
    )


def _state(instance: str, kept: dict[str, Any]) -> dict[str, Any]:
    """A lookup's answer: the stored result, or what an accepted request will store."""
    if kept["state"] == STORED:
        return kept["result"]
    original = manual_record(instance, _entry(kept["held"]), kept["held"]["at"])
    return {
        "state": ACCEPTED,
        "note": note_id(instance, original),
        "manual_entry": original.identity,
        "stored": False,
    }


def _finish(
    manual: Manual, instance: str, receipt: Receipt, held: dict[str, Any]
) -> dict[str, Any]:
    """Write the original (again, harmlessly), then store the note and settle the receipt."""
    entry = _entry(held)
    original = manual_record(instance, entry, held["at"])
    archive = manual.sources.archive
    try:
        inserted = archive.write([original])
        archive.verify([original], inserted)
    except SetupError as exc:
        raise StoreUnavailable(f"{exc}; the request stays accepted") from exc
    about = manual.sources.records(instance, (entry.record,)) if entry.record else ()
    checked = Checked(entry, tuple(about))
    try:
        vectors = manual.encoder.embed_note(entry.text)
    except SetupError as exc:
        raise StoreUnavailable(f"{exc}; the request stays accepted") from exc
    note = manual_note(manual.store, instance, checked, original, vectors)
    cards = CardGraph(manual.store, card_policy())
    reason = f"{entry.author}: added to the card by hand"
    for name in entry.entities:
        cards.validate_operation(instance, name, reason)
    label = manual.store.settings.receipt_label

    def effect(tx: ManagedTransaction) -> dict[str, Any]:
        kept = locked(tx, label, receipt)
        if kept["state"] == STORED:
            return {**kept["result"], "replayed": True}
        manual.store.insert(tx, instance, note)
        GraphTopics(manual.store).place_in(tx, instance, note.id)
        for name in entry.entities:
            cards.link_in(tx, instance, name, note.id, reason)
        result = {**stored_result(note, original), "state": STORED}
        if entry.entities:
            result["cards"] = [
                {"entity": name, "linked": True, "rebuilt": False, "why": CHAIN}
                for name in entry.entities
            ]
        if entry.kind in ADVICE_KINDS:
            result["link_step"] = {"notes": 1, "linked": False, "reason": CHAIN}
            result["lesson_step"] = {"notes": 1, "placed": False, "reason": CHAIN}
        settle(tx, label, receipt, result)
        return result

    return manual.store.write(effect)
