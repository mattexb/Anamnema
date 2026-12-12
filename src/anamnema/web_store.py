"""Extracted web facts become notes of kind ``web`` (web memory, parts 3 and 4).

Each fact is archived as its own original record (substrate ``web``), so the note rests on a source
like every other note and ``anamnema source`` shows it; the capture itself, with the search words,
stays in the install's own folder. The note keeps the fact's text, and its ``web_origin`` keeps the
source, the basis, the date the page gives, when it was searched and when to check it again.

Before a fact is written, the notes' own repeat judge compares it with the web notes already
stored, and only with those (``WebRepeatMerger``): a page's fact never folds into something a
person said, nor the other way round. A repeat becomes an occurrence beside the older note and
leaves it as it was. A changed claim is a newer state of the same subject: the older of the two,
by the dates the pages give, becomes ``outdated`` and superseded by the newer, through the
ordinary check. The search time never orders them, since a later search can find an older page;
with a date not stated, or one date inside the other, both stay.

A note is written once: its id comes from the fact's stable id, so storing a facts file again
writes nothing twice. The file moves to ``stored`` only after every note is written and placed.
Differences from one user, so no sharing between assistants.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import Field, JsonValue

from anamnema import settings_files
from anamnema.archive_models import Record, digest
from anamnema.archive_mongo import MongoArchive
from anamnema.facets import facet_policy, facets_of
from anamnema.graph_corrections import correct
from anamnema.graph_store import GraphStore, MemoryDenied
from anamnema.graph_topics import GraphTopics
from anamnema.memory_models import Correction, MemoryNote, Outcome, WebOrigin
from anamnema.merge_graph import MergeGraph
from anamnema.merge_judge import Pair
from anamnema.repeat_merge import MergeResult, RepeatMerger
from anamnema.search_services import CPUEncoder
from anamnema.setup_config import Nonempty, SetupError, StrictModel
from anamnema.source_display import WEB_SUBSTRATE
from anamnema.web_notes import WEB_KIND

WEB_RUN = "web"
NOTE_PREFIX = "web-"
JSON_SUFFIX = ".json"


class WebStorePolicy(StrictModel):
    """How long a fact holds before a recheck, and where stored facts files go."""

    recheck_days: int = Field(gt=0)
    stored_folder: Nonempty
    stuck_folder: Nonempty
    error_characters: int = Field(gt=0)
    note_id_characters: int = Field(gt=0)
    page_date_pattern: Nonempty
    not_stated: Nonempty


def web_store_policy(path: Path | None = None) -> WebStorePolicy:
    """The packaged store policy, or the one at ``path``.

    Raises:
        SetupError: When it cannot be read or does not validate.
    """
    try:
        text = path.read_text(encoding="utf-8") if path else settings_files.text("web.json")
        policy = WebStorePolicy.model_validate_json(json.dumps(json.loads(text)["store"]))
        re.compile(policy.page_date_pattern)
    except (OSError, ValueError, KeyError, re.error) as exc:
        raise SetupError(f"invalid web store policy ({type(exc).__name__})") from exc
    return policy


def recheck_date(searched_at: str, days: int) -> str:
    """The day a fact searched at ``searched_at`` (ISO time) should be checked again."""
    searched = datetime.fromisoformat(searched_at.replace("Z", "+00:00"))
    return (searched + timedelta(days=days)).date().isoformat()


def stated(given: str, policy: WebStorePolicy) -> bool:
    """Whether a page date is one of the three shapes and the calendar has it.

    "2026-02-30" or "2026-13", a model's typo, is not stated (review W-5).
    """
    if not re.fullmatch(policy.page_date_pattern, given):
        return False
    year, month, day = [*given.split("-"), "01", "01"][:3]
    try:
        date(int(year), int(month), int(day))
    except ValueError:
        return False
    return True


def waiting_files(facts: Path) -> list[Path]:
    """The facts files under ``facts`` not stored yet, oldest first."""
    found = list(facts.glob(f"*/*{JSON_SUFFIX}")) if facts.is_dir() else []
    return sorted(found, key=lambda path: path.stat().st_mtime)


def set_aside(path: Path, policy: WebStorePolicy, reason: str) -> None:
    """Move a facts file wrong in itself to the stuck folder, its reason beside it."""
    target = path.parent / policy.stuck_folder
    target.mkdir(exist_ok=True)
    (target / f"{path.stem}.error").write_text(reason[: policy.error_characters], encoding="utf-8")
    path.replace(target / path.name)


def file_stored(path: Path, policy: WebStorePolicy) -> None:
    """Move a facts file whose notes are all stored to the stored folder."""
    target = path.parent / policy.stored_folder
    target.mkdir(exist_ok=True)
    path.replace(target / path.name)


def page_date(given: str, policy: WebStorePolicy) -> str:
    """The date a fact keeps: the page's own when stated, else the not-stated word."""
    return given if stated(given, policy) else policy.not_stated


def older_of(new_date: str, old_date: str, policy: WebStorePolicy) -> str | None:
    """Which of two page dates is older: "new", "old", or None when it cannot be told."""
    if not (stated(new_date, policy) and stated(old_date, policy)):
        return None
    if new_date.startswith(old_date) or old_date.startswith(new_date):
        return None  # the same day, or one date is a part of the other
    return "new" if new_date < old_date else "old"


def web_record(instance: str, kept: dict[str, Any], place: int) -> Record:
    """One fact's own original, as an archived record of the ``web`` substrate."""
    fact = kept["facts"][place]
    source: dict[str, JsonValue] = {
        "web": True,
        "fact": fact["id"],
        "text": fact["text"],
        "source": fact["source"],
        "basis": fact["basis"],
        "date": fact["date"],
        "capture": kept["capture"],
        "tool": kept.get("tool"),
        "fetch": kept.get("fetch", ""),
        "fetch_prompt": kept.get("fetch_prompt", ""),
        "at": kept["at"],
    }
    return Record(
        instance=instance,
        substrate=WEB_SUBSTRATE,
        session=str(kept.get("session") or WEB_SUBSTRATE),
        kind="conversation",
        timestamp=str(kept["at"]),
        source_line=place + 1,
        source=source,
    )


class WebRepeatMerger(RepeatMerger):
    """The notes' own repeat merge, where a web fact meets only other web notes."""

    def candidates(self, fresh: list[MemoryNote]) -> list[Pair]:
        """The pairs the notes' merge finds, kept only when the older note is a web note."""
        return [pair for pair in super().candidates(fresh) if pair.old.get("kind") == WEB_KIND]


@dataclass(frozen=True)
class WebServices:
    """What storing needs: the graph, the archive, the encoder and the merge (optional)."""

    store: GraphStore
    archive: MongoArchive
    encoder: CPUEncoder
    merger: WebRepeatMerger | None = None


class WebStorer:
    """Stores the waiting facts files of one assistant as web notes."""

    def __init__(
        self, services: WebServices, policy: WebStorePolicy, instance: str, facts: Path
    ) -> None:
        """Facts files under ``facts``, stored for ``instance``.

        Raises:
            SetupError: When the merge does not use the same graph store.
        """
        if services.merger is not None and services.merger.store is not services.store:
            raise SetupError("web merge must use the same graph store as insertion")
        self._services = services
        self._policy = policy
        self._instance = instance
        self._facts = facts
        self._topics = GraphTopics(services.store)

    def run(self, limit: int) -> dict[str, Any]:
        """Store up to ``limit`` facts files; what was written, repeated and outdated."""
        totals = {"files": 0, "notes": 0, "already_stored": 0, "repeats": 0, "deferred": 0}
        totals["refused"] = 0
        dated = {"outdated": 0, "undecided": 0}
        for path in waiting_files(self._facts)[:limit]:
            try:
                counts, outdated = self._one(path)
            except SetupError:
                raise  # the store, archive or encoder: the run ends and the file waits
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                # A file wrong in itself never stops every later run (review W-4).
                set_aside(path, self._policy, f"{type(exc).__name__}: {exc}")
                totals["refused"] += 1
                continue
            totals["files"] += 1
            for key, value in counts.items():
                totals[key] += value
            for key, value in outdated.items():
                dated[key] += value
        return {**totals, **dated}

    def notes_of(self, kept: dict[str, Any], records: list[Record]) -> list[MemoryNote]:
        """The notes one facts file becomes, embedded, each on its archived record."""
        searched = str(kept["at"])
        notes: list[MemoryNote] = []
        for fact, record in zip(kept["facts"], records, strict=True):
            identity = (
                NOTE_PREFIX
                + digest([self._instance, fact["id"]])[: self._policy.note_id_characters]
            )
            origin = WebOrigin(
                source_id=record.identity,
                capture=str(kept["capture"]),
                tool=str(kept.get("tool")),
                source=fact["source"],
                basis=fact["basis"],
                page_date=page_date(str(fact["date"]), self._policy),
                searched_at=searched,
                recheck_after=recheck_date(searched, self._policy.recheck_days),
                fetch=str(kept.get("fetch", "")),
                fetch_prompt=str(kept.get("fetch_prompt", "")),
            )
            notes.append(
                MemoryNote(
                    id=identity,
                    instance=self._instance,
                    text=fact["text"],
                    kind=WEB_KIND,
                    source_ids=(record.identity,),
                    session=record.session,
                    substrate=WEB_SUBSTRATE,
                    window=None,
                    run=WEB_RUN,
                    said_at=searched,
                    facets=facets_of(fact["text"], None, facet_policy()),
                    web_origin=origin,
                    **self._services.encoder.embed_note(fact["text"]).model_dump(),
                )
            )
        return notes

    def _one(self, path: Path) -> tuple[dict[str, int], dict[str, int]]:
        kept = json.loads(path.read_text(encoding="utf-8"))
        store, archive = self._services.store, self._services.archive
        records, notes = self.prepared(kept)
        if records:
            archive.verify(records, archive.write(records))
        fresh = [note for note in notes if not store.known(self._instance, note.id)]
        merger = self._services.merger
        merge = merger.plan(fresh) if merger and fresh else MergeResult(fresh)
        counts, outdated = self.effects(notes, len(fresh), merge)
        file_stored(path, self._policy)
        return counts, outdated

    def prepared(self, kept: dict[str, Any]) -> tuple[list[Record], list[MemoryNote]]:
        """One facts file's archived records and the notes it becomes."""
        records = [web_record(self._instance, kept, n) for n in range(len(kept["facts"]))]
        return records, self.notes_of(kept, records)

    def effects(
        self, notes: list[MemoryNote], fresh: int, merge: MergeResult
    ) -> tuple[dict[str, int], dict[str, int]]:
        """Write the kept notes, record the occurrences, place every note of the file and
        outdate the older of each changed pair; in this storer's store, which may be one
        transaction holding all of it."""
        store = self._services.store
        for note in merge.kept:
            store.put(self._instance, (note,))
        # An occurrence is durable before any placement can fail.
        MergeGraph(store).append(self._instance, merge.occurrences)
        for note in notes:
            if self._stored(note.id):
                self._topics.place(self._instance, note.id)
        changes = {note.id: note.changes_note for note in merge.kept if note.changes_note}
        outdated = self.outdate(changes)
        counts = {
            "notes": len(merge.kept),
            "already_stored": len(notes) - fresh,
            "repeats": len(merge.occurrences),
            "deferred": merge.deferred,
        }
        return counts, outdated

    def _stored(self, identity: str) -> bool:
        try:
            self._services.store.note(self._instance, identity)
        except MemoryDenied:
            return False  # a repeat written as an occurrence has no note of its own
        return True

    def outdate(self, changes: dict[str, str]) -> dict[str, int]:
        """Mark the older fact of each changed pair outdated, superseded by the newer.

        ``changes`` maps a new note's id to the older note it changes; how many were outdated and
        how many were left undecided.
        """
        counts = {"outdated": 0, "undecided": 0}
        store = self._services.store
        for new, old in sorted(changes.items()):
            try:
                notes = {n: store.note(self._instance, n) for n in (new, old)}
            except MemoryDenied:
                counts["undecided"] += 1
                continue
            older = older_of(
                str(notes[new].get("web_page_date")),
                str(notes[old].get("web_page_date")),
                self._policy,
            )
            if older is None or notes[old].get("kind") != WEB_KIND:
                counts["undecided"] += 1
                continue
            stale, fresh = (new, old) if older == "new" else (old, new)
            check = Correction(
                id=f"web-merge-{stale}-{fresh}",
                note=stale,
                outcome=Outcome.OUTDATED,
                reason=(
                    f"A web fact on the same subject with a later page date ({fresh}) states a "
                    "newer state; the merge judge found the two changed."
                ),
                against=tuple(notes[fresh].get("source_ids") or (fresh,)),
                superseded_by=fresh,
            )
            correct(store, self._instance, check)
            counts["outdated"] += 1
        return counts
