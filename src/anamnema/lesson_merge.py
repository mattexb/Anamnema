"""Merging lessons that already exist (memory plan step 14).

Ported from the source project (7b8d1c9, alignment feature 11, 2026-11-28): ``merging.py`` and the
``absorb_lessons``/``flag_discrepancies`` writes of ``graph_lessons.py``. The lesson judge places
new notes beside the nearest lessons but never joins two lessons it wrote earlier, so the same
mistake stated twice stays two lessons. This pass groups lessons close in meaning and asks the
assistant's own model, with each lesson's notes and their source rows in front of it, which of
them are one lesson.

A merge rewrites the lesson that holds the most episodes (its previous version kept in
``history``) with every episode of the lessons it joins, and absorbs the others: they leave the
vector index and the concept links, their episode links go, and they stay in the store marked
``merged`` with ``merged_into`` and the judge's reason, so every merge can be read back. Notes
are never rewritten; a handwritten note under a merged lesson is only reported, and a note the
judge finds contradicted by its own source rows is marked on its episode for a check.
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Annotated, Any, Literal, cast

from pydantic import Field, JsonValue, ValidationError

from anamnema.archive_models import canonical, digest
from anamnema.concepts import Vocabulary
from anamnema.graph_store import GraphStore, query
from anamnema.lesson_graph import LessonGraph
from anamnema.lesson_models import (
    NOTE_FIELDS,
    RETIRED,
    REVIEWED,
    LessonDocument,
    LessonEpisode,
    LessonJudgement,
    LessonRoute,
    LessonWrite,
)
from anamnema.lesson_search import LessonSearch
from anamnema.llama_provider import LlamaProvider
from anamnema.search_services import CPUEncoder
from anamnema.setup_config import Nonempty, SetupError, StrictModel

LABEL = re.compile(r"\b[nL]\d+\b")
MERGED = "merged"
EPISODE_FIELDS = tuple(LessonEpisode.model_fields)


class LessonMergePolicy(StrictModel):
    """Lessons at or above ``similarity`` (the index score) form groups of at most
    ``group_limit``, judged at most ``batch_notes`` notes per call, each note shown with up to
    ``source_rows`` of its source rows."""

    similarity: Annotated[float, Field(ge=0, le=1)]
    group_limit: Annotated[int, Field(ge=2)]
    batch_notes: Annotated[int, Field(gt=0)]
    note_characters: Annotated[int, Field(gt=0)]
    source_rows: Annotated[int, Field(ge=0)]
    row_characters: Annotated[int, Field(gt=0)]
    answer_tokens: Annotated[int, Field(gt=0)]
    model_options: dict[str, JsonValue]
    instructions: Nonempty


def lesson_merge_policy(path: Path | None = None) -> LessonMergePolicy:
    """The packaged lesson merge policy, or an explicit replacement."""
    try:
        raw = (
            path.read_text(encoding="utf-8")
            if path
            else files("anamnema").joinpath("config/lesson_merge.json").read_text(encoding="utf-8")
        )
        return LessonMergePolicy.model_validate_json(raw)
    except (OSError, UnicodeError, ValidationError) as exc:
        raise SetupError(f"invalid lesson merge policy ({type(exc).__name__})") from exc


class AnsweredRoute(StrictModel):
    condition: str
    correction: str
    notes: tuple[str, ...]
    exception: bool


class AnsweredDiscrepancy(StrictModel):
    note: str
    reason: str


class AnsweredMerge(StrictModel):
    lessons: tuple[str, ...]
    reason: str
    statement: str
    mechanism: str
    routes: tuple[AnsweredRoute, ...]
    concepts: tuple[str, ...]
    severity: Literal["high", "normal"]
    status: Literal["reviewed", "conflict"]
    conflict: str
    discrepancies: tuple[AnsweredDiscrepancy, ...]


class MergeAnswer(StrictModel):
    merges: tuple[AnsweredMerge, ...]


def groups_of(pairs: list[tuple[str, str, float]], limit: int) -> list[list[str]]:
    """Lessons joined through their closest pairs first, no group above ``limit``; only groups
    of two or more, the group holding the closest pair first."""
    parent: dict[str, str] = {}
    size: dict[str, int] = {}
    best: dict[str, float] = {}

    def root(item: str) -> str:
        parent.setdefault(item, item)
        size.setdefault(item, 1)
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    for a, b, score in sorted(pairs, key=lambda p: (-p[2], p[0], p[1])):
        ra, rb = root(a), root(b)
        if ra == rb or size[ra] + size[rb] > limit:
            continue
        parent[rb] = ra
        size[ra] += size[rb]
        best[ra] = max(best.get(ra, 0.0), best.pop(rb, 0.0), score)
    members: dict[str, list[str]] = {}
    for item in parent:
        members.setdefault(root(item), []).append(item)
    joined = [(best.get(head, 0.0), sorted(m)) for head, m in members.items() if len(m) > 1]
    return [m for _, m in sorted(joined, key=lambda g: (-g[0], g[1]))]


@dataclass(frozen=True)
class Merge:
    """One judged merge: the lessons it joins, what they become, why, and the notes whose own
    source rows contradict them."""

    lessons: tuple[str, ...]
    statement: str
    mechanism: str
    routes: tuple[LessonRoute, ...]
    concepts: tuple[str, ...]
    severity: str
    status: str
    conflict: str
    reason: str
    discrepancies: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class MergeJudgement:
    """One call's merges and what was dropped from its answer."""

    merges: list[Merge]
    model: str
    problems: list[str] = field(default_factory=list[str])


def _ids_in(text: str, ids: dict[str, str]) -> str:
    """The text with every lesson or note label of this call replaced by its id."""
    return LABEL.sub(lambda match: ids.get(match.group(0), match.group(0)), text)


def _merge_refusal(
    item: AnsweredMerge,
    lesson_ids: dict[str, str],
    joined: list[str],
    group_of: dict[str, int],
    used: set[str],
) -> str | None:
    """Why a merge cannot stand on its lessons, or None when they hold."""
    unknown = [label for label in item.lessons if label not in lesson_ids]
    if unknown:
        return f"unknown lessons {unknown}"
    if len(joined) < 2:
        return "fewer than two lessons"
    if len({group_of[i] for i in joined}) > 1:
        return "lessons of different groups"
    if used & set(joined):
        return "a lesson already merged in this answer"
    return None


def _kept_routes(
    item: AnsweredMerge,
    number: int,
    note_ids: dict[str, str],
    allowed: set[str],
    ids: dict[str, str],
    problems: list[str],
) -> list[LessonRoute]:
    """The routes of a merge that cite only its own notes, each drop reported."""
    routes: list[LessonRoute] = []
    for route in item.routes:
        cited = [note_ids.get(n, "") for n in route.notes]
        if any(n not in allowed for n in cited):
            problems.append(f"merge {number}: a route cites a note outside its lessons")
        kept = tuple(n for n in cited if n in allowed)
        if not kept or not route.condition.strip() or not route.correction.strip():
            problems.append(f"merge {number}: a route without its notes was dropped")
            continue
        routes.append(
            LessonRoute(
                condition=_ids_in(route.condition, ids),
                correction=_ids_in(route.correction, ids),
                notes=kept,
                exception=route.exception,
            )
        )
    return routes


def _found_discrepancies(
    item: AnsweredMerge,
    number: int,
    note_ids: dict[str, str],
    allowed: set[str],
    ids: dict[str, str],
    problems: list[str],
) -> list[tuple[str, str]]:
    """The discrepancies of a merge that name one of its own notes, each drop reported."""
    found: list[tuple[str, str]] = []
    for entry in item.discrepancies:
        note = note_ids.get(entry.note)
        if note not in allowed:
            problems.append(f"merge {number}: a discrepancy names a note outside it")
            continue
        found.append((str(note), _ids_in(entry.reason, ids)))
    return found


class Merger:
    """Asks the assistant's own model which lessons of each group are one lesson."""

    def __init__(
        self, provider: LlamaProvider, policy: LessonMergePolicy, vocabulary: Vocabulary
    ) -> None:
        self.provider, self.policy, self.vocabulary = provider, policy, vocabulary
        self.identity = digest(
            {"model": provider.identity, "policy": policy.model_dump(mode="json")}
        )

    def prompt(
        self, groups: list[list[dict[str, Any]]], notes: dict[str, Any], rows: dict[str, Any]
    ) -> tuple[str, dict[str, str], dict[str, str]]:
        """The prompt, and the lesson and note labels it used mapped to their ids."""
        concepts = "\n".join(f"- {c.id}: {c.definition}" for c in self.vocabulary.concepts.values())
        lesson_ids: dict[str, str] = {}
        note_ids: dict[str, str] = {}
        labels: dict[str, str] = {}
        blocks: list[str] = []
        for number, group in enumerate(groups, 1):
            lines = [f"Group {number}:"]
            for lesson in group:
                label = f"L{len(lesson_ids) + 1}"
                lesson_ids[label] = str(lesson["lesson_id"])
                lines.extend(self._lesson_lines(label, lesson, labels, note_ids, notes, rows))
            blocks.append("\n".join(lines))
        prompt = f"{self.policy.instructions}\n\nConcepts:\n{concepts}\n\n" + "\n\n".join(blocks)
        return prompt, lesson_ids, note_ids

    def _lesson_lines(
        self,
        label: str,
        lesson: dict[str, Any],
        labels: dict[str, str],
        note_ids: dict[str, str],
        notes: dict[str, Any],
        rows: dict[str, Any],
    ) -> list[str]:
        """The prompt lines of one lesson; its unseen notes get their labels."""
        for episode in lesson["episodes"]:
            if episode["note"] not in labels:
                labels[episode["note"]] = f"n{len(labels) + 1}"
                note_ids[labels[episode["note"]]] = episode["note"]
        routes = [
            {**r, "notes": [labels.get(n, n) for n in r.get("notes", [])]} for r in lesson["routes"]
        ]
        lines = [
            f"[{label}] {lesson['statement']}\n  mechanism: {lesson.get('mechanism')}\n"
            f"  routes: {json.dumps(routes, ensure_ascii=False)}\n"
            f"  concepts: {', '.join(lesson.get('concepts') or []) or 'none'}\n"
            f"  severity: {lesson.get('severity')}; status: {lesson.get('status')}"
            + (f"; conflict: {lesson['conflict']}" if lesson.get("conflict") else "")
            + "\n  notes:"
        ]
        for episode in lesson["episodes"]:
            note = notes.get(episode["note"], {})
            said = str(note.get("said_at") or "undated")[:10]
            hand = "; handwritten" if note.get("capture_origin") else ""
            text = str(note.get("text", ""))[: self.policy.note_characters]
            shown = "\n".join(f"        {row}" for row in rows.get(episode["note"], []))
            lines.append(
                f"    [{labels[episode['note']]}] ({episode.get('evidence')}; "
                f"{note.get('kind')}; {said}{hand}) {text}\n"
                f"      source rows:\n{shown or '        none'}"
            )
        return lines

    def judge(
        self, groups: list[list[dict[str, Any]]], notes: dict[str, Any], rows: dict[str, Any]
    ) -> MergeJudgement:
        """One call for these groups. A merge naming a lesson not given, lessons of two groups,
        a lesson already merged in this answer, or fewer than two lessons is dropped and
        reported in ``problems``, never guessed."""
        prompt, lesson_ids, note_ids = self.prompt(groups, notes, rows)
        body: dict[str, JsonValue] = {
            **self.policy.model_options,
            "model": str(self.provider.identity["alias"]),
            "stream": False,
            "max_tokens": self.policy.answer_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"schema": MergeAnswer.model_json_schema()},
            },
        }
        try:
            answer = MergeAnswer.model_validate_json(self.provider.generate(body))
        except ValidationError as exc:
            raise SetupError("lesson merge judge returned an invalid structured answer") from exc
        return self.checked(answer, groups, lesson_ids, note_ids)

    def checked(
        self,
        answer: MergeAnswer,
        groups: list[list[dict[str, Any]]],
        lesson_ids: dict[str, str],
        note_ids: dict[str, str],
    ) -> MergeJudgement:
        """The answer's merges that hold, each problem named."""
        group_of = {str(x["lesson_id"]): i for i, g in enumerate(groups) for x in g}
        notes_of: dict[str, set[str]] = {
            str(x["lesson_id"]): {str(e["note"]) for e in x["episodes"]} for g in groups for x in g
        }
        owned = {
            str(c) for g in groups for x in g for c in cast(list[object], x.get("concepts") or [])
        }
        ids = {**lesson_ids, **note_ids}
        problems: list[str] = []
        used: set[str] = set()
        merges: list[Merge] = []
        for number, item in enumerate(answer.merges, 1):
            joined = sorted({lesson_ids[label] for label in item.lessons if label in lesson_ids})
            refusal = _merge_refusal(item, lesson_ids, joined, group_of, used)
            if refusal:
                problems.append(f"merge {number}: {refusal}")
                continue
            allowed = {note for i in joined for note in notes_of[i]}
            routes = _kept_routes(item, number, note_ids, allowed, ids, problems)
            if not item.statement.strip():
                problems.append(f"merge {number}: no statement")
                continue
            if not routes:
                # Every route was dropped, so the write would leave the kept lesson with no
                # condition and correction, and the absorbed ones would lose theirs; the lessons
                # stay apart instead (the source project drops no route, so never meets this).
                problems.append(f"merge {number}: no route left, the lessons stay apart")
                continue
            used |= set(joined)
            known = {c for c in item.concepts if c in self.vocabulary.concepts or c in owned}
            if len(known) < len(set(item.concepts)):
                problems.append(f"merge {number}: unknown concepts dropped")
            found = _found_discrepancies(item, number, note_ids, allowed, ids, problems)
            merges.append(
                Merge(
                    tuple(joined),
                    _ids_in(item.statement, ids),
                    _ids_in(item.mechanism, ids),
                    tuple(routes),
                    tuple(sorted(known)),
                    item.severity,
                    item.status,
                    _ids_in(item.conflict, ids),
                    _ids_in(item.reason, ids),
                    tuple(found),
                )
            )
        return MergeJudgement(merges, self.identity, problems)


def survivor_of(lessons: list[dict[str, Any]]) -> str:
    """The lesson a merge keeps: the most episodes, then the oldest, then the lowest id."""
    ordered = sorted(
        lessons,
        key=lambda item: (
            -len(item["episodes"]),
            str(item.get("created_at")),
            str(item["lesson_id"]),
        ),
    )
    return str(ordered[0]["lesson_id"])


@dataclass(frozen=True)
class MergeServices:
    """What a pass reads and writes through: the store, the encoder for the merged lesson's
    vector, the judge, and each note's source rows."""

    store: GraphStore
    encoder: CPUEncoder
    merger: Merger
    rows: Callable[[str], list[str]]


def merge_lessons(
    services: MergeServices,
    instance: str,
    limit: int | None = None,
    given: list[list[str]] | None = None,
    write: bool = True,
) -> dict[str, Any]:
    """Group the lessons by closeness (or judge the ``given`` groups of lesson ids), judge the
    groups in calls of at most ``batch_notes`` notes, and write every merge (``write`` false: a
    dry run that judges and checks the same way and changes nothing). ``limit`` caps the groups
    judged."""
    policy = services.merger.policy
    if given:
        groups = [sorted(set(group)) for group in given if len(set(group)) > 1]
    else:
        pairs = LessonSearch(services.store).pairs(instance, policy.group_limit, policy.similarity)
        groups = groups_of(pairs, policy.group_limit)
    found = len(groups)
    groups = groups[:limit] if limit is not None else groups
    graph = LessonGraph(services.store)
    calls: list[dict[str, Any]] = []
    batch: list[list[dict[str, Any]]] = []
    batch_notes = 0
    for ids in groups:
        lessons = [graph.get(instance, identity) for identity in ids]
        if any(x.get("status") == MERGED for x in lessons):
            raise SetupError(f"group {ids}: a lesson is already merged")
        size = sum(len(x["episodes"]) for x in lessons)
        if batch and batch_notes + size > policy.batch_notes:
            calls.append(_judge_and_write(services, instance, batch, write))
            batch, batch_notes = [], 0
        batch.append(lessons)
        batch_notes += size
    if batch:
        calls.append(_judge_and_write(services, instance, batch, write))
    return {"groups_found": found, "groups_judged": len(groups), "calls": calls}


def merge_born(services: MergeServices, instance: str, born: dict[str, int]) -> dict[str, Any]:
    """Judge the lessons just born beside their twins, and write every merge.

    ``born`` maps each lesson a build just made to the revision that build wrote. A lesson is
    judged only while it is still that revision and reviewed, and only beside reviewed twins: a
    lesson in conflict waits for its review, a retired or merged one is never touched, and one
    revised since is left to ``merge-lessons``. Each group is its own call, so a failure stops
    after what was written, and the result says what is stored now, not what was attempted.
    """
    graph = LessonGraph(services.store)
    policy = services.merger.policy
    eligible = [i for i, revision in born.items() if _reviewed(graph, instance, i, revision)]
    skipped = sorted(set(born) - set(eligible))
    pairs = (
        LessonSearch(services.store).pairs(
            instance, policy.group_limit, policy.similarity, eligible
        )
        if eligible
        else []
    )
    groups = [
        group
        for group in groups_of(pairs, policy.group_limit)
        if all(_reviewed(graph, instance, i) for i in group if i not in born)
    ]
    result: dict[str, Any] = {"groups_found": len(groups), "calls": [], "skipped": skipped}
    try:
        for group in groups:
            result["calls"].extend(merge_lessons(services, instance, given=[group])["calls"])
    except SetupError as error:
        result["error"] = str(error)
    result["groups_judged"] = len(result["calls"])
    result["stored"] = {i: _stored(graph, instance, i) for i in sorted(born)}
    return result


def _reviewed(
    graph: LessonGraph, instance: str, identity: str, revision: int | None = None
) -> bool:
    """Whether the lesson is live, reviewed and, when given, still at ``revision``."""
    try:
        lesson = graph.get(instance, identity, current=False)
    except SetupError:
        return False
    if lesson.get("status") != REVIEWED:
        return False
    return revision is None or int(lesson["revision"]) == revision


def _stored(graph: LessonGraph, instance: str, identity: str) -> dict[str, Any]:
    """What the store holds for a lesson now: its status, revision and where it was merged."""
    try:
        lesson = graph.get(instance, identity, current=False)
    except SetupError as error:
        return {"error": str(error)}
    return {
        "status": lesson.get("status"),
        "revision": lesson.get("revision"),
        "merged_into": lesson.get("merged_into"),
    }


def _judge_and_write(
    services: MergeServices, instance: str, groups: list[list[dict[str, Any]]], write: bool
) -> dict[str, Any]:
    """Judge these groups and, with ``write``, store every merge."""
    note_ids = sorted({e["note"] for g in groups for x in g for e in x["episodes"]})
    notes = {n: services.store.note(instance, n) for n in note_ids}
    rows = {n: services.rows(n) for n in note_ids}
    judgement = services.merger.judge(groups, notes, rows)
    by_id = {str(x["lesson_id"]): x for g in groups for x in g}
    written: list[dict[str, Any]] = []
    for merge in judgement.merges:
        joined = [by_id[i] for i in merge.lessons]
        keep = survivor_of(joined)
        absorbed = [i for i in merge.lessons if i != keep]
        if write:
            _commit_merge(services, instance, merge, joined, judgement.model)
        handwritten = sorted(
            e["note"]
            for x in joined
            for e in x["episodes"]
            if notes.get(e["note"], {}).get("capture_origin")
        )
        written.append(
            {
                "kept": keep,
                "absorbed": absorbed,
                "before": {str(x["lesson_id"]): x["statement"] for x in joined},
                "statement": merge.statement,
                "routes": [r.model_dump(mode="json") for r in merge.routes],
                "status": merge.status,
                "reason": merge.reason,
                "discrepancies": [{"note": n, "source_says": r} for n, r in merge.discrepancies],
                "handwritten_flagged": handwritten,
            }
        )
    return {
        "groups": len(groups),
        "lessons": sum(len(g) for g in groups),
        "notes": len(note_ids),
        "merges": written,
        "problems": judgement.problems,
        "model": judgement.model,
        "written": write,
    }


def _merge_judgement(
    services: MergeServices,
    instance: str,
    merge: Merge,
    kept: dict[str, Any],
    joined: list[dict[str, Any]],
    model: str,
) -> LessonJudgement:
    """The kept lesson rewritten with the merge's content and every joined lesson's episodes,
    its embedding computed, before any transaction opens."""
    episodes: dict[str, LessonEpisode] = {}
    for lesson in joined:
        for stored in lesson["episodes"]:
            episodes.setdefault(
                stored["note"],
                LessonEpisode.model_validate_json(
                    json.dumps({k: stored[k] for k in EPISODE_FIELDS})
                ),
            )
    text = " ".join(
        [
            merge.statement,
            merge.mechanism,
            *(f"{route.condition} {route.correction}" for route in merge.routes),
        ]
    )
    document = LessonDocument(
        id=str(kept["lesson_id"]),
        statement=merge.statement,
        mechanism=merge.mechanism,
        routes=merge.routes,
        severity=merge.severity,
        status=merge.status,
        conflict=merge.conflict,
        concepts=merge.concepts,
        model=model,
        embedding=services.encoder.encode([text], passage=True)[0],
        episodes=tuple(episodes.values()),
    )
    tokens = {
        note: digest({f: services.store.note(instance, note)[f] for f in NOTE_FIELDS})
        for note in episodes
    }
    return LessonJudgement(
        lessons=(LessonWrite(lesson=document, revision=int(kept["revision"])),),
        source_tokens=tokens,
        model=model,
    )


def _commit_merge(
    services: MergeServices,
    instance: str,
    merge: Merge,
    joined: list[dict[str, Any]],
    model: str,
) -> None:
    """One merge, all or nothing (Elian, 2026-12-04): every joined lesson locked in one order
    and held at the revision it was judged at, the kept lesson's write with its own source and
    revision guards, the absorbs and the discrepancy flags, in one transaction. A lesson revised,
    retired or merged by anyone since the judge read it refuses the whole merge, and the other
    writer's change stands."""
    keep = survivor_of(joined)
    by_id = {str(x["lesson_id"]): x for x in joined}
    absorbed = {i: int(by_id[i]["revision"]) for i in merge.lessons if i != keep}
    graph = LessonGraph(services.store)
    judgement = _merge_judgement(services, instance, merge, by_id[keep], joined, model)
    graph.checked(instance, judgement)
    settings = services.store.settings

    def work(tx: Any) -> None:
        held = {i: int(x["revision"]) for i, x in by_id.items()}
        _hold_in(tx, settings, instance, held)
        graph.write_judgement_in(tx, instance, judgement)
        _absorb_in(tx, settings, instance, keep, absorbed, merge.reason, model)
        if merge.discrepancies:
            _flag_in(tx, settings, instance, keep, merge.discrepancies)
        _release_in(tx, settings, instance, list(held))

    services.store.write(work)


def _hold_in(tx: Any, s: Any, instance: str, judged: dict[str, int]) -> None:
    """Lock the joined lessons in one order, then refuse any changed since it was judged."""
    for identity in sorted(judged):
        rows = query(
            tx,
            f"MATCH (l:{s.lesson_label} {{id:$id, instance:$instance}}) "
            "SET l.merge_lock=true RETURN l.revision AS revision, l.status AS status",
            id=digest([instance, identity]),
            instance=instance,
        )
        if (
            not rows
            or rows[0]["status"] in (RETIRED, MERGED)
            or int(rows[0]["revision"]) != judged[identity]
        ):
            raise SetupError(f"lesson {identity} changed since it was judged; merge refused")


def _release_in(tx: Any, s: Any, instance: str, identities: list[str]) -> None:
    query(
        tx,
        f"MATCH (l:{s.lesson_label} {{instance:$instance}}) WHERE l.id IN $ids REMOVE l.merge_lock",
        instance=instance,
        ids=[digest([instance, i]) for i in identities],
    )


def _absorb_in(
    tx: Any,
    s: Any,
    instance: str,
    keep: str,
    absorbed: dict[str, int],
    reason: str,
    model: str,
) -> None:
    """``_absorb`` inside a transaction the caller owns."""
    for identity, revision in absorbed.items():
        held = query(
            tx,
            f"MATCH (a:{s.lesson_label} {{id:$id, instance:$instance}}) "
            "WHERE a.revision=$revision AND NOT coalesce(a.status,'') IN [$retired,$merged] "
            "RETURN count(a) AS held",
            id=digest([instance, identity]),
            instance=instance,
            revision=revision,
            retired=RETIRED,
            merged=MERGED,
        )
        if not held or held[0]["held"] != 1:
            raise SetupError(f"lesson {identity} changed before its absorb; merge refused")
        query(
            tx,
            f"MATCH (a:{s.lesson_label} {{id:$id, instance:$instance}}) "
            "OPTIONAL MATCH (a)-[c:APPLIES_WHEN]->() DELETE c",
            id=digest([instance, identity]),
            instance=instance,
        )
        query(
            tx,
            f"MATCH (a:{s.lesson_label} {{id:$id, instance:$instance}}) "
            f"OPTIONAL MATCH (:{s.note_label})-[e:EPISODE_OF]->(a) DELETE e",
            id=digest([instance, identity]),
            instance=instance,
        )
        query(
            tx,
            f"MATCH (a:{s.lesson_label} {{id:$id, instance:$instance}}) "
            "SET a.status=$merged, a.merged_into=$keep, a.merge_reason=$reason, "
            "a.merge_model=$model, a.merged_at=datetime(), a.revision=a.revision+1, "
            "a.history=a.history+[$previous] REMOVE a.passage_vector",
            id=digest([instance, identity]),
            instance=instance,
            merged=MERGED,
            keep=keep,
            reason=reason,
            model=model,
            previous=canonical({"merged_into": keep, "reason": reason}).decode("utf-8"),
        )


def _flag_in(tx: Any, s: Any, instance: str, keep: str, found: tuple[tuple[str, str], ...]) -> None:
    """``_flag`` inside a transaction the caller owns."""
    query(
        tx,
        f"UNWIND $found AS f MATCH (n:{s.note_label} {{instance:$instance}})"
        f"-[e:EPISODE_OF]->(:{s.lesson_label} {{id:$id}}) WHERE n.note_id = f.note "
        "SET e.discrepancy = f.reason, e.discrepancy_at = datetime()",
        instance=instance,
        id=digest([instance, keep]),
        found=[{"note": note, "reason": reason} for note, reason in found],
    )
