"""The Stop hook's stale check: a memory line the synth called stale or wrong is settled now.

Ported from the source project stalecheck.py (7b8d1c9, alignment feature 3, 2026-11-28): the quote filter
is Anamnema's ``own_words``, the commands are Anamnema's, and only notes pushed in the session
are matched until cards are delivered (feature 5); unchanged otherwise.

A stale or wrong note left uncorrected spreads through every later recall, so the correction
cannot depend on the assistant choosing to make it. In practice, card lines named stale in a
reply went unrecorded although every memory block ended with the check usage.

At a turn end the synth's final message is read. When one of its sentences, outside quotes and
code, calls a memory line stale or wrong (a ``stale_words`` phrase and a ``stale_memory_words``
word in the same sentence), the notes delivered in this context window (pushed notes and the
cards brought) with one sentence sharing at least ``stale_min_overlap`` words with that
sentence and the ``stale_following_sentences`` after it are written to a page, closest first,
and the turn is held open once with a pointer to it. A note no longer active, or checked in
the last ``stale_rejudge_hours``, is left out, so a settled note never asks again.
A note named there by its id is the only one brought, with no word matching.
Nothing is decided here: the synth reads each source and records a check or deletes the note.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from anamnema.recall_hook import own_words

SENTENCE = re.compile(r"(?<=[.!?;])\s+|\n+")
CODE = re.compile(r"`[^`]*`")
COMMIT_SUBJECT = re.compile(r"\b(feat|fix|docs|chore|refactor|test|perf|build|ci)(\([^)]*\))?!?:")
WORD = re.compile(r"[a-z][a-z0-9'-]+")
TOKEN = re.compile(r"[a-z0-9][a-z0-9'-]*")
ACTIVE = "active"
SETTLE_USAGE = (
    "Read the source: anamnema source --note <id>. Then record what it showed with anamnema "
    "check --file <check.json> (outcome right|partly|wrong|outdated, against the record ids, a "
    "reason saying what the source says; a wrong note can be deleted, an outdated one names the "
    "newer note in superseded_by, a partly wrong one carries its full corrected text in "
    "rewrite)."
)


class HookSettings(Protocol):
    """The stale check's settings, as the source project names them (the turn review policy holds them)."""

    @property
    def stale_words(self) -> tuple[str, ...]: ...
    @property
    def stale_memory_words(self) -> tuple[str, ...]: ...
    @property
    def stale_ignore_phrases(self) -> tuple[str, ...]: ...
    @property
    def stale_general_words(self) -> tuple[str, ...]: ...
    @property
    def stale_specific_words(self) -> tuple[str, ...]: ...
    @property
    def stale_lookback_words(self) -> int: ...
    @property
    def stale_following_sentences(self) -> int: ...
    @property
    def stale_word_length(self) -> int: ...
    @property
    def stale_min_overlap(self) -> int: ...
    @property
    def stale_review_limit(self) -> int: ...
    @property
    def stale_rejudge_hours(self) -> float: ...
    @property
    def stale_id_characters(self) -> int: ...
    @property
    def stale_named_rejudge_minutes(self) -> float: ...
    @property
    def line_characters(self) -> int: ...
    @property
    def state_dir(self) -> Path: ...


class StaleStore(Protocol):
    """The store reads the stale check needs."""

    def notes(self, ids: list[str]) -> list[dict[str, Any]]:
        """Stored notes by id."""
        ...

    def judged_at(self, ids: list[str]) -> dict[str, str]:
        """When each note was last checked or had a link judged."""
        ...


def flagged(message: str, settings: HookSettings) -> list[str]:
    """The sentences of the synth's message that call a memory line stale or wrong, judged on
    the synth's own words: quoted text and code never count.
    """
    found: list[str] = []
    for sentence in SENTENCE.split(message):
        own = own_words(CODE.sub(" ", sentence))
        lowered = own.lower()
        # A commit subject names a change ("fix(x): stale lines settled"); it judges no note.
        if COMMIT_SUBJECT.search(lowered):
            continue
        # The check's own name ("the stale check") never calls a line stale.
        for name in settings.stale_ignore_phrases:
            lowered = lowered.replace(name, " ")
        # A denied word ("not wrong", "isn't stale") calls nothing stale.
        stale = any(
            re.search(rf"(?<!\bnot )(?<!n't )\b{re.escape(w)}\b", lowered)
            for w in settings.stale_words
        )
        if stale and names_a_line(lowered, settings):
            found.append(own)
    return found


def spoken_of(message: str, settings: HookSettings) -> str:
    """The judging sentences and the ``stale_following_sentences`` after each, where a reply
    names the line it judged. Matched against the whole message, a long report shared words
    with any delivered note and the turn was held for nothing.
    """
    parts = SENTENCE.split(message)
    kept: set[int] = set()
    for index, sentence in enumerate(parts):
        if flagged(sentence, settings):
            kept.update(range(index, index + 1 + settings.stale_following_sentences))
    return " ".join(parts[i] for i in sorted(kept) if i < len(parts))


def _pointing(tokens: list[str], index: int, settings: HookSettings) -> str | None:
    """Whether the words just before a memory word make it talk in general or of particular ones."""
    kind = None
    for before in reversed(tokens[max(0, index - settings.stale_lookback_words) : index]):
        if before in settings.stale_general_words:
            kind = "general"
        elif before in settings.stale_specific_words or before[:1].isdigit():
            kind = "specific"
        elif before.endswith("'s"):
            kind = "specific"
        if kind:
            break
    return kind


def names_a_line(lowered: str, settings: HookSettings) -> bool:
    """Whether a memory word in the sentence points at particular notes or lines.

    Finding 19 of the 2026-11-04 memory test: the check fired on rule talk ("a partly wrong note
    is rewritten", "outdated notes are kept"). Looking back at most ``stale_lookback_words`` from
    each memory word, a ``stale_general_words`` word ("a", "any", "every") makes it talk in
    general, a ``stale_specific_words`` word ("the", "this", "some", "three"), a number or a
    possessive points at particular ones; with neither, a singular word points and a bare plural
    is general. Without general words configured, every memory word points, as before.
    """
    tokens = TOKEN.findall(lowered)
    for index, token in enumerate(tokens):
        if token not in settings.stale_memory_words:
            continue
        if not settings.stale_general_words:
            return True
        kind = _pointing(tokens, index, settings)
        if kind == "specific" or (kind is None and not token.endswith("s")):
            return True
    return False


def _words(text: str, shortest: int) -> set[str]:
    return {w for w in WORD.findall(text.lower()) if len(w) >= shortest}


def _closest(said: set[str], text: str, shortest: int) -> int:
    """The words said that one sentence of the text holds. Counted over a whole note, a long
    note reached the overlap with four words scattered through it (2026-11-05).
    """
    return max(len(said & _words(part, shortest)) for part in SENTENCE.split(text))


def _named(text: str, delivered: set[str], shortest: int) -> list[str]:
    """The delivered notes the text names by id, whole or by its first ``shortest`` characters
    or more: the subject as data, so no word has to be matched.
    """
    tokens = {t for t in TOKEN.findall(text.lower()) if len(t) >= shortest}
    return sorted(n for n in delivered if any(n.lower().startswith(t) for t in tokens))


def _unnamed(message: str, delivered: set[str], settings: HookSettings) -> str:
    """The message without the sentences a named note answers for: the one naming it and the
    ones after it, unless they judge on their own. What is left is matched by its words, so a
    second note judged beside a named one is not lost.
    """
    parts = SENTENCE.split(message)
    gone: set[int] = set()
    for index, sentence in enumerate(parts):
        if _named(sentence, delivered, settings.stale_id_characters):
            gone.add(index)
            after = range(index + 1, index + 1 + settings.stale_following_sentences)
            gone.update(i for i in after if i < len(parts) and not flagged(parts[i], settings))
    return " ".join(p for i, p in enumerate(parts) if i not in gone)


def candidates(
    store: StaleStore,
    synth: str,
    message: str,
    pushed: list[str],
    cards: list[str],
    settings: HookSettings,
    now: datetime,
) -> list[tuple[int, str, str]]:
    """(shared words, note id, text shown) for the notes delivered in this window that the
    message most likely speaks of, closest first, at most ``stale_review_limit``.
    """
    # The judging words themselves name no note: every note about notes shares them.
    judging = {*settings.stale_words, *settings.stale_memory_words}
    shown: dict[str, tuple[int, str]] = {}
    # Card lines join with the cards on first mention (alignment feature 5); until then the
    # notes pushed in the session are the delivered lines.
    del cards, synth
    delivered = set(map(str, pushed))
    rest = _unnamed(message, delivered, settings)
    said = _words(rest, settings.stale_word_length) - judging
    for note in store.notes(list(pushed)):
        overlap = _closest(said, str(note.get("text", "")), settings.stale_word_length)
        if overlap > shown.get(str(note["id"]), (-1, ""))[0]:
            shown[str(note["id"])] = (overlap, str(note.get("text", "")))
    named = _named(message, set(shown), settings.stale_id_characters)
    close = {i: v for i, v in shown.items() if v[0] >= settings.stale_min_overlap}
    close |= {i: shown[i] for i in named}
    if not close:
        return []
    active = {
        str(n["id"]) for n in store.notes(list(close)) if (n.get("status") or ACTIVE) == ACTIVE
    }
    cutoff = (now - timedelta(hours=settings.stale_rejudge_hours)).isoformat()
    judged = store.judged_at(sorted(active))
    # Naming a note overrides the wait, but a check of the last minutes is that note's own
    # report, not a new judgement.
    just = (now - timedelta(minutes=settings.stale_named_rejudge_minutes)).isoformat()
    fresh = [i for i in active if not judged.get(i) or judged[i] < (just if i in named else cutoff)]

    def share(note: str) -> float:
        # A long note shares many words with anything; rank by the part of the note said.
        return close[note][0] / max(1, len(_words(close[note][1], settings.stale_word_length)))

    ranked = sorted(fresh, key=lambda i: (i not in named, -share(i), i))
    ranked = ranked[: settings.stale_review_limit]
    return [(close[i][0], i, close[i][1]) for i in ranked]


def stale_review(
    store: StaleStore,
    synth: str,
    settings: HookSettings,
    session: str,
    payload: dict[str, Any],
    window: tuple[list[str], list[str]],
    now: datetime,
) -> str | None:
    """The one-line pointer to the notes to settle, or None when the message called nothing
    stale or wrong, or no delivered note is close to what it said. ``window`` is the notes
    pushed and the cards brought in this context window.
    """
    message = str(payload.get("last_assistant_message") or "")
    sentences = flagged(message, settings)
    if not sentences:
        return None
    pushed, cards = window
    found = candidates(store, synth, spoken_of(message, settings), pushed, cards, settings, now)
    if not found:
        return None
    lines = [
        "# Settle the memory lines you called stale or wrong",
        "",
        "Your last message said:",
        *[f"> {s}" for s in sentences],
        "",
        "These notes reached you in this context window and share words with what you said, "
        "closest first. Settle each one you meant now, in this turn, never handing it on:",
        SETTLE_USAGE,
        "",
    ]
    for overlap, note, text in found:
        flat = " ".join(text.split())[: settings.line_characters]
        lines.append(f"- {note} ({overlap} shared words): {flat}")
    page = settings.state_dir / f"{session}.stale-review.md"
    page.parent.mkdir(parents=True, exist_ok=True)
    Path(page).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return f"Memory: you called a memory line stale or wrong; settle it now: {page}"
