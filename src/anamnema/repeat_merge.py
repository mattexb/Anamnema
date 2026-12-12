"""Source repeat candidate/chain logic; judgments never mutate an older note."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from anamnema.graph_search import GraphSearch
from anamnema.graph_store import GraphStore, MemoryDenied
from anamnema.hook_session import cosine
from anamnema.memory_models import MemoryNote
from anamnema.merge_graph import MergeGraph, source_key
from anamnema.merge_judge import MergeJudge, Pair, Verdict
from anamnema.merge_policy import MergePolicy
from anamnema.setup_config import SetupError
from anamnema.web_notes import WEB_KIND

LOGGER = logging.getLogger(__name__)


@dataclass
class MergeResult:
    """Insertion proposals and occurrences are persisted by the caller before placement."""

    kept: list[MemoryNote]
    occurrences: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    judged: int = 0
    deferred: int = 0
    changed: int = 0
    replayed: int = 0


def saved_plan(merge: MergeResult) -> dict[str, Any]:
    """A merge plan as plain JSON, notes by id alone: what a job saves after the judge
    answered, so a finish applies the same plan without asking it again."""
    return {
        "kept": [
            {"id": n.id, "merge_deferred": n.merge_deferred, "changes_note": n.changes_note}
            for n in merge.kept
        ],
        "occurrences": [{**row, "note": row["note"].id} for row in merge.occurrences],
        "counts": [merge.judged, merge.deferred, merge.changed, merge.replayed],
    }


def restored_plan(plan: dict[str, Any], notes: dict[str, MemoryNote]) -> MergeResult:
    """The plan ``saved_plan`` gave, its notes taken from ``notes`` by id.

    Raises:
        SetupError: When the plan names a note that is not among ``notes``.
    """
    named = {row["id"] for row in plan["kept"]} | {row["note"] for row in plan["occurrences"]}
    if not named <= notes.keys():
        raise SetupError("the saved merge plan names notes this input no longer makes")
    return MergeResult(
        [
            notes[row["id"]].model_copy(
                update={
                    "merge_deferred": row["merge_deferred"],
                    "changes_note": row["changes_note"],
                }
            )
            for row in plan["kept"]
        ],
        [{**row, "note": notes[row["note"]]} for row in plan["occurrences"]],
        *plan["counts"],
    )


def _mergeable(old: dict[str, Any], note: MemoryNote) -> bool:
    """An active, unflagged, not yet merged note of the same side: web with web, said with said."""
    # A page's fact and something a person said are never one claim, either way
    # (review W-1, 2026-11-29): web notes pair only with web notes.
    same_kind = (old.get("kind") == WEB_KIND) == (note.kind == WEB_KIND)
    return (
        old.get("status", "active") == "active"
        and not old.get("wrong_open")
        and not old.get("repeat_of")
        and same_kind
    )


class RepeatMerger:
    """Compare earlier in-run and stored active notes, then resolve repeat chains."""

    def __init__(
        self,
        store: GraphStore,
        policy: MergePolicy,
        judge: MergeJudge,
        echo: Callable[[MemoryNote, str], bool] | None = None,
    ) -> None:
        if not policy.enabled or policy.candidates + 1 > store.settings.max_items:
            raise SetupError("repeat merge is disabled or candidate budget exceeds graph bound")
        self.store, self.policy, self.judge = store, policy, judge
        # A repeat that only says back a note the hooks delivered joins it without weight.
        self.echo = echo
        self.graph = MergeGraph(store)

    def _earlier_or_stored(
        self, earlier: dict[str, MemoryNote], note: MemoryNote, identity: str
    ) -> dict[str, Any] | None:
        """The candidate note from this run or the store; none when it vanished before judgment."""
        try:
            return (
                earlier[identity].model_dump(mode="json")
                if identity in earlier
                else self.store.note(note.instance, identity)
            )
        except MemoryDenied:
            LOGGER.info("repeat candidate disappeared before judgment")
            return None

    def candidates(self, fresh: list[MemoryNote]) -> list[Pair]:
        """Cosine selects pairs only; wrong/outdated notes are never merge targets."""
        pairs: list[Pair] = []
        earlier: dict[str, MemoryNote] = {}
        for note in fresh:
            close = dict(
                GraphSearch(self.store).meaning(
                    note.instance, note.passage_vector, self.policy.candidates + 1
                )
            )
            close.update(
                {
                    old.id: cosine(note.passage_vector, old.passage_vector)
                    for old in earlier.values()
                }
            )
            close.pop(note.id, None)
            ranked = sorted(close.items(), key=lambda pair: (-pair[1], pair[0]))
            for identity, score in ranked[: self.policy.candidates]:
                if score < self.policy.similarity:
                    continue
                old = self._earlier_or_stored(earlier, note, identity)
                if old is not None and _mergeable(old, note):
                    pairs.append(Pair(note, old, score))
            earlier[note.id] = note
        return pairs

    def plan(self, fresh: list[MemoryNote]) -> MergeResult:
        """Failed/incomplete batches persist visible deferrals rather than speculative merges."""
        if not fresh:
            return MergeResult([])
        instance = fresh[0].instance
        if any(note.instance != instance for note in fresh):
            raise SetupError("repeat input mixes assistant instances")
        known = self.graph.known_sources(instance, fresh)
        remaining = [note for note in fresh if source_key(note) not in known]
        pairs = self.candidates(remaining)
        done: list[tuple[Pair, Verdict, str]] = []
        deferred: dict[str, str] = {}
        audit: list[dict[str, Any]] = []
        for start in range(0, len(pairs), self.policy.batch_pairs):
            part = pairs[start : start + self.policy.batch_pairs]
            audit.extend(self._judge_part(part, done, deferred))
        self.graph.audit(instance, audit)
        result = self._resolve(remaining, done, deferred)
        result.judged, result.replayed = len(pairs), len(fresh) - len(remaining)
        return result

    def _judge_part(
        self,
        part: list[Pair],
        done: list[tuple[Pair, Verdict, str]],
        deferred: dict[str, str],
    ) -> list[dict[str, Any]]:
        """Judge one batch of pairs; a failed call defers every pair in it."""
        found: dict[int, tuple[Verdict, str]] = {}
        failure = "repeat judge gave no valid verdict for this pair"
        try:
            found = self.judge.judged(part)
        except SetupError as exc:
            LOGGER.warning("repeat judgment deferred: %s", exc)
            failure = str(exc)
        audit: list[dict[str, Any]] = []
        for index, pair in enumerate(part):
            verdict, adds = found.get(index, (None, ""))
            if verdict is None:
                deferred[pair.new.id] = failure
            else:
                done.append((pair, verdict, adds))
            audit.append(
                {
                    "new": pair.new.id,
                    "old": pair.old["id"],
                    "score": pair.score,
                    "verdict": verdict.value if verdict else "deferred",
                    "model": self.judge.identity,
                    **({"adds": adds} if adds else {}),
                }
            )
        return audit

    def _resolve(
        self,
        fresh: list[MemoryNote],
        done: list[tuple[Pair, Verdict, str]],
        deferred: dict[str, str],
    ) -> MergeResult:
        targets: dict[str, tuple[Pair, Verdict, str]] = {}
        changes: dict[str, str] = {}
        for pair, verdict, adds in sorted(done, key=lambda item: -item[0].score):
            if verdict in (Verdict.CLAIM, Verdict.EVENT):
                targets.setdefault(pair.new.id, (pair, verdict, adds))
            elif verdict == Verdict.CHANGED:
                changes.setdefault(pair.new.id, str(pair.old["id"]))
        occurrences: list[dict[str, Any]] = []
        for identity, (pair, verdict, adds) in targets.items():
            root, seen = identity, {identity}
            while root in targets and str(targets[root][0].old["id"]) not in seen:
                root = str(targets[root][0].old["id"])
                seen.add(root)
            if root != identity and identity not in deferred:
                if verdict == Verdict.CLAIM and self.echo is not None and self.echo(pair.new, root):
                    verdict = Verdict.EVENT
                occurrences.append(
                    {
                        "note": pair.new,
                        "under": root,
                        "verdict": verdict.value,
                        "model": self.judge.identity,
                        "score": pair.score,
                        "adds": adds,
                    }
                )
        merged = {row["note"].id for row in occurrences}
        kept = [
            note.model_copy(
                update={
                    "merge_deferred": deferred.get(note.id),
                    "changes_note": changes.get(note.id),
                }
            )
            for note in fresh
            if note.id not in merged
        ]
        return MergeResult(
            kept,
            occurrences,
            deferred=sum(n.id in deferred for n in kept),
            changed=sum(n.id in changes for n in kept),
        )
