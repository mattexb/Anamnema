"""The to-check list: suspect notes waiting for a check of their source, and its Stop batch.

Ported from the source project checkqueue.py (7b8d1c9, alignment feature 3, 2026-11-28): the reviews
read are Anamnema's briefing ``review.md`` files (``## Suspect``) and the page names
Anamnema's commands; unchanged otherwise.

The correction tools existed but nothing made the assistant use them: in one measured day, 0
checks while about 20 briefing suspects sat untouched and stale notes came back unmarked. Two
sources fill the list:
a suspect a briefing review flagged (already judged by the model as a same-claim conflict), and a
note the synth flags while answering (``anamnema flag``). Nothing enters for being older.
Both are suspicions until the sources settle them.

An entry is keyed by note, subject and reason, so the same suspicion is queued once, and moves
through ``pending`` → ``claimed`` (shown in a Stop batch) → ``checked`` (a check or a fit verdict
was recorded on the note after it was queued, or the note is gone) or ``deferred`` (the source
could not be read or the write failed: the reason is kept and shown, never a guessed verdict).
A batch holds at most ``check_batch`` entries, oldest first; the rest carry forward.
"""

from __future__ import annotations

import json
import re
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PENDING = "pending"
CLAIMED = "claimed"
CHECKED = "checked"
DEFERRED = "deferred"
STATES = (PENDING, CLAIMED, CHECKED, DEFERRED)
SOURCE_REVIEW = "briefing-review"
SOURCE_FLAG = "flag"
SOURCE_READING = "periodic-reading"  # a rule, a past mistake or a note about someone, read anew
DOUBT_CHARACTERS = 140  # how much of a suspicion's reason a delivered line repeats
SUSPECT_HEADING = "## Suspect"
SUSPECT_LINE = re.compile(r"^- (?P<note>[\w-]+): (?P<reason>.+)$")


@dataclass
class Entry:
    """One suspicion about one note, optionally about one of its subject links."""

    note: str
    reason: str
    source: str
    subject: str = ""
    session: str = ""
    state: str = PENDING
    queued_at: str = ""
    updated_at: str = ""
    defer_reason: str = ""

    def key(self) -> str:
        """The same note, subject and reason is the same suspicion. A periodic reading is one
        per note: its reason carries a count that rises, and keyed by it one unanswered rule
        filled a whole batch with itself.
        """
        if self.source == SOURCE_READING:
            return "|".join([self.note, self.source])
        return "|".join([self.note, self.subject, self.reason.strip().lower()])

    def owed_again(self, reason: str) -> bool:
        """Take a periodic reading's newest wording; True when the reading had been answered
        and is owed anew, which puts it back in the list as queued now.
        """
        self.reason = reason
        if self.state != CHECKED:
            return False
        self.state, self.queued_at, self.updated_at = PENDING, now(), now()
        return True


def now() -> str:
    """The current time as an ISO string in UTC."""
    return datetime.now(UTC).isoformat()


def _instant(value: str) -> datetime:
    """An ISO time from the store (ending in Z, nanoseconds) or from here (+00:00), comparable."""
    text = value.replace("Z", "+00:00")
    head, dot, rest = text.partition(".")
    if dot:
        fraction = re.match(r"\d*", rest)
        digits = fraction.group(0) if fraction else ""
        text = f"{head}.{digits[:6].ljust(6, '0')}{rest[len(digits) :]}"
    return datetime.fromisoformat(text)


def load(path: Path) -> list[Entry]:
    """The saved list, or an empty one."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return []
    return [Entry(**{k: str(v) for k, v in row.items()}) for row in raw]


def save(path: Path, entries: list[Entry]) -> None:
    """Write the list atomically: a crash leaves the old list or the new one, never half."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
    ) as handle:
        json.dump([asdict(e) for e in entries], handle, indent=1)
    Path(handle.name).replace(path)


def add(entries: list[Entry], new: list[Entry]) -> int:
    """Queue the new suspicions that are not already queued; how many were added or reopened.
    A periodic reading already in the list is never queued twice: an answered one is reopened
    when it is owed again, an open one only takes the newest wording.

    A note flagged again after its entries were deferred has them reopened instead of a new
    entry: their source could not be read then, and the new flag says it can be now (deferred
    notes otherwise never came back). A flag no newer than the deferral is
    the same old review read again at the next turn end and leaves it deferred (otherwise
    deferred notes came back at every Stop).
    """
    known = {e.key(): e for e in entries}
    added = 0
    for entry in new:
        held = [e for e in entries if e.note == entry.note and e.state == DEFERRED]
        flagged = _instant(entry.queued_at) if entry.queued_at else None
        reopened = [e for e in held if flagged is None or flagged > _instant(e.updated_at)]
        for item in reopened:
            item.state, item.defer_reason, item.updated_at = PENDING, "", now()
        added += len(reopened)
        same = known.get(entry.key())
        if held or same is not None:
            if not held and same is not None and same.source == SOURCE_READING:
                added += same.owed_again(entry.reason)
            continue
        entry.queued_at = entry.queued_at or now()
        entry.updated_at = entry.queued_at
        entries.append(entry)
        known[entry.key()] = entry
        added += 1
    return added


def review_suspects(reviews: list[Path], session: str) -> list[Entry]:
    """The suspect notes in the review files of the briefings the session holds: a briefing
    dropped, replaced or unread is not the subject at hand (otherwise notes from an unrelated
    project hold the turns open).
    """
    found: list[Entry] = []
    for review in sorted(reviews):
        if not review.is_file():
            continue
        # A suspicion is as new as the review that raised it, not as the turn that re-reads it.
        flagged = datetime.fromtimestamp(review.stat().st_mtime, UTC).isoformat()
        inside = False
        for line in review.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                inside = line.strip() == SUSPECT_HEADING
                continue
            match = SUSPECT_LINE.match(line) if inside else None
            if match:
                found.append(
                    Entry(
                        match["note"],
                        match["reason"].strip(),
                        SOURCE_REVIEW,
                        session=session,
                        queued_at=flagged,
                    )
                )
    return found


def settle(entries: list[Entry], judged: dict[str, str], held: frozenset[str]) -> int:
    """Mark checked every open or deferred entry whose note was judged after it was queued, or
    whose note is in ``held``: judged so few turns ago that a briefing review's doubt about it
    is the verdict's own suspicion reworded (26 of 149 notes, 2026-11-05). The hold is counted
    in turns by the caller (``review_pace``), and covers only a review's doubt: a flag from the
    synth and a note due its periodic reading always count.

    ``judged`` maps a note id to the time of its latest check or fit verdict; a note missing from
    the store maps to ``""`` (deleted by a wrong check: settled). Returns how many were settled.
    """
    settled = 0
    for entry in entries:
        if entry.state not in (PENDING, CLAIMED, DEFERRED) or entry.note not in judged:
            continue
        at = judged[entry.note]
        answered = entry.source == SOURCE_REVIEW and entry.note in held
        if at == "" or answered or _instant(at) >= _instant(entry.queued_at):
            entry.state, entry.updated_at = CHECKED, now()
            settled += 1
    return settled


def batch(entries: list[Entry], limit: int) -> list[Entry]:
    """The next entries to show, oldest first: claimed ones again, then pending ones."""
    open_entries = [e for e in entries if e.state in (CLAIMED, PENDING)]
    open_entries.sort(key=lambda e: (e.state != CLAIMED, e.queued_at))
    shown = open_entries[:limit]
    for entry in shown:
        if entry.state == PENDING:
            entry.state, entry.updated_at = CLAIMED, now()
    return shown


def defer(entries: list[Entry], note: str, reason: str) -> int:
    """Defer every open entry of a note with a visible reason; how many were deferred."""
    deferred = 0
    for entry in entries:
        if entry.note == note and entry.state in (PENDING, CLAIMED):
            entry.state, entry.defer_reason, entry.updated_at = DEFERRED, reason, now()
            deferred += 1
    return deferred


def counts(entries: list[Entry]) -> dict[str, int]:
    """How many entries are in each state."""
    return {state: sum(1 for e in entries if e.state == state) for state in STATES}


def batch_page(shown: list[Entry], remaining: int, usage: str) -> list[str]:
    """The review file for one Stop batch."""
    lines = [
        "# Check these notes against their sources",
        "",
        "Truth is judged once for the whole note; whether it belongs is judged per subject link.",
        "Read each source first: anamnema source --note <id>. Then record what it showed:",
        f"- {usage}",
        "- a note true on its date but replaced for now: outcome right with superseded_by "
        "<the newer note>",
        "- a source you cannot read now: anamnema flag --defer --note <id> "
        '--reason "<why>" (never guess a verdict)',
        "",
    ]
    for entry in shown:
        about = f" (subject {entry.subject})" if entry.subject else ""
        lines += [
            f"## {entry.note}{about}",
            f"- why suspect: {entry.reason}",
            f"- from: {entry.source}, queued {entry.queued_at[:16]}",
            "",
        ]
    if remaining:
        lines.append(f"{remaining} more wait for the next batch.")
    return lines


def doubts(path: Path) -> dict[str, str]:
    """Each note with an open suspicion, and why it is suspected: queued, shown or deferred,
    but not yet settled by a check. A note with several keeps the first.
    """
    open_entries = [entry for entry in load(path) if entry.state != CHECKED]
    found: dict[str, str] = {}
    for entry in open_entries:
        found.setdefault(entry.note, entry.reason)
    return found


def in_doubt(line: str, reason: str) -> str:
    """A delivered note's line, saying first that the note is suspected and not checked yet.

    A suspect note used to come back worded like any fact, and was acted on as one, so a
    suspect note is worded as doubtful. The why is cut short: the whole of it
    is in the check batch.
    """
    why = " ".join(reason.split())
    why = why if len(why) <= DOUBT_CHARACTERS else why[: DOUBT_CHARACTERS - 1].rstrip() + "…"
    mark = f"IN DOUBT, not checked yet ({why}): "
    return f"- {mark}{line[2:]}" if line.startswith("- ") else mark + line


def entry_dict(entry: Entry) -> dict[str, Any]:
    """An entry as JSON for the command line."""
    return asdict(entry)
