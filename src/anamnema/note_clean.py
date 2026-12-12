"""The cleanup pass over notes already stored (memory plan step 14, the occasional pass).

The merge at store time stops a repeat before it is kept. Notes kept before it, or by a run that had
it off, still repeat each other. This pass compares the stored notes of a subject with their closest
stored notes and asks the same judge, with the same four verdicts.

It runs on the owner's word only, and shows first how many pairs it would judge and how much reading
that is. A stored repeat stays a note, exactly as it was, with its checks and links; it is marked as
a repeat of the older note (``repeat_of``) and no search, hook or briefing brings it any more.
Nothing moves, so one command undoes it. A handwritten note (one with a capture origin) is never
marked: it is listed for a check. The one exception is a word-for-word copy of at least
``copy_characters``. The judge still decides: identity alone marks nothing."""

import logging
import math
from dataclasses import dataclass, field
from typing import Any

from anamnema.merge_judge import MergeJudge, Verdict
from anamnema.merge_policy import MergePolicy
from anamnema.note_clean_graph import CleanGraph, CleanPolicy

LOGGER = logging.getLogger(__name__)
MERGES = (Verdict.CLAIM.value, Verdict.EVENT.value)


@dataclass(frozen=True)
class CleanPair:
    """A newer stored note and an older one, with their cosine."""

    new: str
    old: str
    score: float
    new_note: dict[str, Any]
    old_note: dict[str, Any]


@dataclass
class Plan:
    """The pairs a pass would judge, and how much reading that is."""

    notes: int
    pairs: list[CleanPair]
    characters: int
    calls: int
    already_judged: int = 0
    # A handwritten copy is marked only from this length on; 0 marks no handwritten note.
    copy_characters: int = 0


@dataclass
class Outcome:
    """What a pass did."""

    judged: int = 0
    merged: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    flagged: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    changed: int = 0
    different: int = 0
    deferred: int = 0


def live(note: dict[str, Any]) -> bool:
    """Whether a note can take part: active, not under a wrong finding, not itself a repeat."""
    if note.get("wrong_open") or note.get("repeat_of"):
        return False
    return str(note.get("status") or "active") == "active"


def older_first(a: dict[str, Any], b: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The two notes, the one said first leading; an undated note counts as the newer. Said at
    the same moment, the one that was checked leads, so the note that stays is the one with a
    history on it. Being checked only breaks a tie."""
    key_a = (str(a.get("said_at") or "9999"), not a.get("checked_at"), str(a["id"]))
    key_b = (str(b.get("said_at") or "9999"), not b.get("checked_at"), str(b["id"]))
    return (a, b) if key_a <= key_b else (b, a)


def _close_notes(
    by_id: dict[str, dict[str, Any]], graph: CleanGraph, merge: MergePolicy
) -> dict[frozenset[str], float]:
    """The pairs of notes close enough to be judged, each with its best score."""
    close: dict[frozenset[str], float] = {}
    for note_id, vector in graph.passage_vectors(sorted(by_id)).items():
        near = graph.nearest(vector, merge.candidates + 1)
        best = [(other, score) for other, score in near if other != note_id]
        for other, score in best[: merge.candidates]:
            if score >= merge.similarity:
                key = frozenset({note_id, other})
                close[key] = max(score, close.get(key, 0.0))
    return close


def _unjudged_pairs(
    close: dict[frozenset[str], float], known: dict[str, dict[str, Any]], seen: set[frozenset[str]]
) -> tuple[list[CleanPair], int]:
    """The close pairs of live notes not judged before, and how many were skipped as judged."""
    pairs: list[CleanPair] = []
    skipped = 0
    for key, score in sorted(close.items(), key=lambda item: (-item[1], sorted(item[0]))):
        first, second = sorted(key)
        if first not in known or second not in known:
            continue
        if not (live(known[first]) and live(known[second])):
            continue
        if key in seen:
            skipped += 1
            continue
        old, new = older_first(known[first], known[second])
        pairs.append(CleanPair(str(new["id"]), str(old["id"]), score, new, old))
    return pairs, skipped


def plan(
    subject: list[dict[str, Any]], graph: CleanGraph, merge: MergePolicy, clean: CleanPolicy
) -> Plan:
    """The pairs to judge among the subject's notes and their closest stored notes. Nothing is
    written and no model is called: this is what the pass shows before it runs."""
    chosen = sorted(
        (note for note in subject if live(note)),
        key=lambda note: str(note.get("said_at") or ""),
        reverse=True,
    )[: clean.max_notes]
    by_id = {str(note["id"]): note for note in chosen}
    close = _close_notes(by_id, graph, merge)
    outside = sorted({i for key in close for i in key} - set(by_id))
    known = {**by_id, **graph.notes(outside)}
    seen = graph.judged(sorted({i for key in close for i in key}))
    pairs, skipped = _unjudged_pairs(close, known, seen)
    shown = sum(
        len(str(p.old_note.get("text", ""))[: merge.note_characters])
        + len(str(p.new_note.get("text", ""))[: merge.note_characters])
        for p in pairs
    )
    calls = math.ceil(len(pairs) / merge.batch_pairs) if pairs else 0
    characters = shown + calls * len(merge.instructions)
    return Plan(len(chosen), pairs, characters, calls, skipped, clean.copy_characters)


def same_words(pair: CleanPair, least: int) -> bool:
    """Whether the two notes say exactly the same words, at least ``least`` characters of them:
    a copy, not a second note; ``least`` 0 finds no copy, and a note with no text is none."""
    new = str(pair.new_note.get("text") or "").strip()
    old = str(pair.old_note.get("text") or "").strip()
    return least > 0 and len(new) >= least and new == old


def final(note: str, target: dict[str, str]) -> str:
    """The note a chain of repeats ends at: a repeat of a repeat points at the first one."""
    seen = {note}
    while note in target and target[note] not in seen:
        note = target[note]
        seen.add(note)
    return note


def _row(pair: CleanPair, verdict: str, model: str, of: str) -> dict[str, Any]:
    return {
        "id": pair.new,
        "of": of,
        "verdict": verdict,
        "score": round(pair.score, 4),
        "model": model,
        "text": str(pair.new_note.get("text") or ""),
    }


def judge_pairs(
    planned: Plan, graph: CleanGraph, judge: MergeJudge, merge: MergePolicy
) -> tuple[list[tuple[CleanPair, str]], int]:
    """Every pair with its verdict, kept as a decision so a pair is never judged twice, and how
    many were deferred; a call that fails defers its pairs and records nothing."""
    verdicts: list[tuple[CleanPair, str]] = []
    deferred = 0
    for start in range(0, len(planned.pairs), merge.batch_pairs):
        part = planned.pairs[start : start + merge.batch_pairs]
        try:
            found = judge.stored_verdicts([(p.old_note, p.new_note) for p in part])
        except Exception as exc:  # one failed call must not lose the others
            LOGGER.warning("clean pass: %s pairs deferred: %s", len(part), exc)
            deferred += len(part)
            continue
        audit: list[dict[str, Any]] = []
        for place, pair in enumerate(part):
            if place not in found:
                deferred += 1
                continue
            verdict = found[place].value
            verdicts.append((pair, verdict))
            audit.append(
                {
                    "new": pair.new,
                    "old": pair.old,
                    "score": pair.score,
                    "verdict": verdict,
                    "model": judge.identity,
                    "by": "clean",
                }
            )
        graph.audit(audit)
    return verdicts, deferred


def _copies_to_check(
    verdicts: list[tuple[CleanPair, str]], listed: set[str], planned: Plan, model: str
) -> list[dict[str, Any]]:
    """The same words judged changed or different cannot both be true: the pair is shown for a
    check. A note already marked or listed is in one list, once."""
    flagged: list[dict[str, Any]] = []
    for pair, verdict in verdicts:
        if pair.new in listed or verdict in MERGES:
            continue
        if same_words(pair, planned.copy_characters):
            listed.add(pair.new)
            flagged.append(_row(pair, verdict, model, pair.old))
    return flagged


def run(planned: Plan, graph: CleanGraph, judge: MergeJudge, merge: MergePolicy) -> Outcome:
    """Judge the planned pairs and mark the repeats."""
    verdicts, deferred = judge_pairs(planned, graph, judge, merge)
    return mark(planned, graph, (verdicts, deferred), judge.identity)


def mark(
    planned: Plan,
    graph: CleanGraph,
    judged: tuple[list[tuple[CleanPair, str]], int],
    model: str,
) -> Outcome:
    """Mark the repeats the verdicts name, each at the end of its chain; a handwritten note is
    only listed for a check, and so is the same words judged not a repeat."""
    verdicts, deferred = judged
    outcome = Outcome(judged=len(verdicts), deferred=deferred)
    outcome.changed = sum(1 for _, verdict in verdicts if verdict == Verdict.CHANGED.value)
    outcome.different = sum(1 for _, verdict in verdicts if verdict == Verdict.DIFFERENT.value)
    target: dict[str, str] = {}
    chosen: dict[str, tuple[CleanPair, str]] = {}
    for pair, verdict in sorted(verdicts, key=lambda item: -item[0].score):
        if verdict in MERGES and pair.new not in target:
            target[pair.new] = pair.old
            chosen[pair.new] = (pair, verdict)
    rows: list[dict[str, Any]] = []
    for new, (pair, verdict) in chosen.items():
        row = _row(pair, verdict, model, final(new, target))
        handwritten = bool(pair.new_note.get("capture_origin"))
        if handwritten and not same_words(pair, planned.copy_characters):
            outcome.flagged.append(row)  # handwritten: never marked, only shown for a check
        else:
            rows.append(row)  # an extracted repeat, or a word-for-word copy of any source
    outcome.flagged.extend(_copies_to_check(verdicts, set(chosen), planned, model))
    if rows:
        graph.mark_repeats(rows)
    outcome.merged = rows
    return outcome


def grown(sizes: dict[str, int], before: dict[str, int], top: int) -> list[str]:
    """The ``top`` topic groups that gained most notes since the last pass; a group never seen
    counts whole, and a group that did not grow is never picked."""
    growth = {group: size - before.get(group, 0) for group, size in sizes.items()}
    ranked = sorted(growth, key=lambda group: (-growth[group], group))
    return [group for group in ranked if growth[group] > 0][:top]
