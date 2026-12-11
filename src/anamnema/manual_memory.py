"""``anamnema remember``: a fact, failure or principle written by hand, kept as its own original.

Before this the only way a handwritten note entered was a marked line in an assistant reply. The
entry is archived first as its own original record (substrate ``manual``), so the note rests on a
source like every other note and ``anamnema source`` shows it; with ``--record`` it also cites the
transcript record it is about. It is stored, given its exact facets and placed in its topics. With
``--entity`` it is linked to each named card by hand, which every relink keeps, and the card is
rebuilt when a card model is given (else the finishing chain does it).

A failure or principle is placed in a lesson at once when ``--lesson-model-file`` names the
lesson model; without one, or when the step cannot run, it waits for the finishing
chain and the result says why. Anamnema links lessons, not notes, to
concepts, so there is no ``--concepts``; a text holding a secret is refused instead of being
stored.
"""

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from pydantic import JsonValue

from anamnema.archive_models import Record, digest
from anamnema.archive_mongo import MongoArchive
from anamnema.card_builder import CardBuilder
from anamnema.card_graph import CardGraph
from anamnema.entity_link_graph import EntityLinkGraph
from anamnema.entity_link_policy import entity_link_policy
from anamnema.facets import facet_policy, facets_of, record_project
from anamnema.graph_store import GraphStore
from anamnema.graph_topics import GraphTopics
from anamnema.memory_models import CaptureOrigin, MemoryNote, Rewrite
from anamnema.memory_sources import SourceLookup
from anamnema.search_services import CPUEncoder
from anamnema.setup_config import SetupError
from anamnema.speech import scrub
from anamnema.speech_policy import SpeechPolicy

MANUAL_KINDS = ("fact", "failure", "principle", "rule")
# The hand-written kinds a lesson is made of, placed at once when a lesson model is given.
ADVICE_KINDS = ("failure", "principle", "rule")
# What ``remember`` stores: the hand-written kinds, and the decision ``decide`` writes.
ENTRY_KINDS = (*MANUAL_KINDS, "decision")
MANUAL_SUBSTRATE = "manual"
MANUAL_RUN = "manual"
MANUAL_MARKER = "remember"


@dataclass(frozen=True)
class Entry:
    """One handwritten entry as asked."""

    kind: str
    text: str
    author: str
    session: str | None = None
    record: str | None = None
    entities: tuple[str, ...] = ()
    # When the event happened, when known, and the project it
    # belongs to when no record names one.
    event_time: str | None = None
    project: str | None = None
    # Who stated a rule: a rule written down by the assistant is still its speaker's.
    said_by: str | None = None


def card_names(store: GraphStore, instance: str, asked: tuple[str, ...]) -> list[str]:
    """Each asked entity's exact name, by name or spoken name, before anything is written."""
    roster = EntityLinkGraph(store, entity_link_policy()).roster(instance)
    names: list[str] = []
    for name in asked:
        wanted = name.casefold()
        found = [
            e.name
            for e in roster
            if wanted == e.name.casefold() or wanted in {a.casefold() for a in e.aliases}
        ]
        if len(found) != 1:
            raise SetupError(f"{name!r} fits {len(found)} entities, not one: {found}")
        names.append(found[0])
    return names


def _aware(value: str | None) -> str | None:
    """An event time as given, which must carry its time zone."""
    if not value:
        return None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError as exc:
        raise SetupError("--event-time must be an ISO date and time") from exc
    if moment.tzinfo is None:
        raise SetupError("--event-time must carry its time zone")
    return moment.isoformat()


def manual_record(instance: str, entry: Entry, at: str) -> Record:
    """The entry's own original, as an archived record of the ``manual`` substrate."""
    source: dict[str, JsonValue] = {
        "manual": True,
        "author": entry.author,
        "kind": entry.kind,
        "text": entry.text,
        "at": at,
        "record": entry.record,
        "entities": list(entry.entities),
        "event_time": entry.event_time,
        "project": entry.project,
        "said_by": entry.said_by,
    }
    return Record(
        instance=instance,
        substrate=MANUAL_SUBSTRATE,
        session=entry.session or MANUAL_SUBSTRATE,
        kind="conversation",
        timestamp=at,
        source_line=1,
        source=source,
    )


@dataclass(frozen=True)
class Checked:
    """An entry checked before anything is written: its words, author and card names as they
    will be kept, and the archived records it is about."""

    entry: Entry
    about: tuple[Record, ...]


def checked_entry(
    store: GraphStore, sources: SourceLookup, speech: SpeechPolicy, instance: str, entry: Entry
) -> Checked:
    """Refuse a bad entry before any effect; reads only.

    Raises:
        SetupError: When the kind, text, rule speaker, event time, a card name or the cited
            record is wrong, or the text holds a secret.
    """
    text = entry.text.strip()
    if entry.kind not in ENTRY_KINDS:
        raise SetupError(f"a manual entry is one of {', '.join(ENTRY_KINDS)}")
    if entry.kind == "rule" and not (entry.said_by or "").strip():
        raise SetupError("a rule names who stated it: --said-by NAME")
    if not text or len(text) > store.settings.max_note_characters:
        raise SetupError("a manual entry needs its text, within the note bound")
    if scrub(text, speech)[1]:
        raise SetupError("a manual entry holding a secret is not stored")
    when = _aware(entry.event_time)
    names = card_names(store, instance, entry.entities)
    about = sources.records(instance, (entry.record,)) if entry.record else ()
    kept = Entry(
        entry.kind,
        text,
        entry.author.lower(),
        entry.session,
        entry.record,
        tuple(names),
        when,
        entry.project,
        entry.said_by,
    )
    return Checked(kept, tuple(about))


def note_id(instance: str, original: Record) -> str:
    """The note's id, which follows from its archived original."""
    return "manual-" + digest([instance, original.identity])[:24]


def manual_note(
    store: GraphStore, instance: str, checked: Checked, original: Record, vectors: Rewrite
) -> MemoryNote:
    """The note an archived manual original becomes; the same inputs give the same note."""
    entry, about, at = checked.entry, checked.about, original.timestamp
    project = record_project([r.source for r in about], facet_policy()) or entry.project
    event_kinds = store.settings.rating.event_time_kinds
    return MemoryNote(
        id=note_id(instance, original),
        instance=instance,
        text=entry.text,
        kind=entry.kind,
        source_ids=(original.identity, *(r.identity for r in about)),
        session=entry.session or MANUAL_SUBSTRATE,
        substrate=MANUAL_SUBSTRATE,
        window=None,
        run=MANUAL_RUN,
        said_at=at,
        # The event's own time when known; a failure written down at once
        # happened when it was written.
        event_time=entry.event_time or (at if entry.kind in event_kinds and not about else None),
        facets=facets_of(entry.text, project, facet_policy()),
        # Handwritten, as a marked line is: its origin is its own archived original.
        capture_origin=CaptureOrigin(
            source_id=original.identity,
            index=0,
            marker=MANUAL_MARKER,
            text_digest=digest(entry.text),
            entity=entry.entities[0] if len(entry.entities) == 1 else "",
        ),
        **vectors.model_dump(),
    )


def stored_result(note: MemoryNote, original: Record) -> dict[str, Any]:
    """What ``remember`` answers for the stored note, before any card step."""
    return {
        "note": note.id,
        "manual_entry": original.identity,
        "facets": [f"{f.kind}:{f.value}" for f in note.facets],
    }


def remember(
    services: tuple[GraphStore, MongoArchive, SourceLookup, CPUEncoder],
    speech: SpeechPolicy,
    instance: str,
    entry: Entry,
    builder: CardBuilder | None = None,
) -> dict[str, Any]:
    """Archive the entry, store it as a note, place it, and add it to the named cards."""
    store, archive, sources, encoder = services
    checked = checked_entry(store, sources, speech, instance, entry)
    original = manual_record(instance, checked.entry, datetime.now(UTC).isoformat())
    inserted = archive.write([original])
    archive.verify([original], inserted)
    note = manual_note(store, instance, checked, original, encoder.embed_note(checked.entry.text))
    store.put(instance, (note,))
    GraphTopics(store).place(instance, note.id)
    cards = CardGraph(store, builder.graph.policy) if builder else None
    result = stored_result(note, original)
    names = list(checked.entry.entities)
    if names:
        result["cards"] = _add_to_cards(
            store, cards, builder, instance, note.id, names, checked.entry
        )
    return result


def _add_to_cards(
    store: GraphStore,
    cards: CardGraph | None,
    builder: CardBuilder | None,
    instance: str,
    note: str,
    names: list[str],
    entry: Entry,
) -> list[dict[str, Any]]:
    """Link the note to each card by hand and rebuild it when a card model is given; the link
    stays when a rebuild fails, and the finishing chain picks it up."""
    from anamnema.card_policy import card_policy

    graph = cards or CardGraph(store, card_policy())
    done: list[dict[str, Any]] = []
    for name in names:
        graph.link(instance, name, note, f"{entry.author}: added to the card by hand")
        if builder is None:
            done.append({"entity": name, "linked": True, "rebuilt": False, "why": "no card model"})
            continue
        try:
            built = builder.rebuild(instance, name)
        except SetupError as exc:
            done.append({"entity": name, "linked": True, "rebuilt": False, "why": str(exc)})
            continue
        done.append({"entity": name, "linked": True, "rebuilt": True, **built})
    return done
