"""Model work as service operations: a card rebuild, a lesson rebuild and a lesson build on the
service's own model, so a client needs none.

A model call cannot sit inside a graph transaction, so each request runs in short steps under
one receipt keyed by the instance and the request id and holding the digest of its payload:

1. Accept: the receipt is created as accepted, pinning the input revisions the work starts from
   and the identity of the service's model and settings.
2. Claim: a finisher raises the receipt's generation and holds that number; a later claim fences
   out an earlier one.
3. Draft: the model runs outside any transaction. Its validated output is saved on the receipt
   while the claim still holds, so a finish after a crash commits it without calling the model
   again.
4. Commit: one transaction checks the claim and that the inputs are still at the pinned
   revisions, makes the graph effect and stores the result with the receipt. Stale input is
   refused and overwrites nothing.

A lookup only reads. A submission makes and commits the work at once; an accepted request left
unfinished is resumed only by an explicit finish with the same id; once stored, the same id
answers the stored result. The promise is at most one committed effect per request id, not at
most one model call: a crash before the output is saved calls the model again on finish.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Annotated, Any, Self, cast

from neo4j import ManagedTransaction
from pydantic import Field, JsonValue, model_validator

from anamnema.archive_models import digest
from anamnema.briefing_builder import BriefBuilder
from anamnema.briefing_select import brief_selector
from anamnema.card_builder import CardBuilder
from anamnema.card_graph import CardGraph
from anamnema.clean_cli import CleanServices, applied, planned_pass, record
from anamnema.concept_link_cli import (
    batch_report,
    judge_batch,
    link_batches,
    links_json,
    links_of,
    selected_notes,
    write_batch,
)
from anamnema.concept_link_graph import ConceptLinkGraph
from anamnema.concept_linker import ConceptLinker, concept_link_policy
from anamnema.concepts import load_vocabulary
from anamnema.entity_link_graph import EntityLinkGraph, commit_linking
from anamnema.entity_link_policy import entity_link_policy
from anamnema.entity_link_writer import EntityLinkWriter, linking_json, linking_of
from anamnema.graph_store import (
    GraphStore,
    MemoryConflict,
    MemoryDenied,
    StoreUnavailable,
    query,
)
from anamnema.lesson_builder import LessonBuilder
from anamnema.lesson_graph import LessonGraph
from anamnema.lesson_merge import (
    MERGED,
    RETIRED,
    Merger,
    MergeServices,
    PreparedMerge,
    merge_lessons,
    merge_plan,
    merge_report,
    prepare,
    still_judged,
    write_prepared,
)
from anamnema.lesson_merge import (
    judge_batch as judge_merges,
)
from anamnema.lesson_merge_cli import merge_services
from anamnema.memory_sources import SourceLookup
from anamnema.naming_builder import NamingBuilder
from anamnema.naming_cli import pending_ids
from anamnema.naming_graph import NamingGraph
from anamnema.native_judge import safe_details
from anamnema.note_clean import CleanPair, Plan, live, mark
from anamnema.note_clean_graph import CleanGraph
from anamnema.receipts import (
    STORED,
    Receipt,
    ReceiptUnknown,
    RequestInProgress,
    kept,
    locked,
    receipt_for,
    reserve,
    settle,
)
from anamnema.search_services import CPUEncoder
from anamnema.service_http import Delivery
from anamnema.setup_config import Nonempty, SetupError, StrictModel


class CardBuildCommand(StrictModel):
    """``anamnema build-cards``: rebuild one entity's card on the service's model."""

    name: Nonempty


class LessonBuildCommand(StrictModel):
    """``anamnema build-lessons``: rebuild one lesson, or judge a batch of notes into lessons."""

    lesson: Nonempty | None = None
    notes: tuple[Nonempty, ...] = ()
    rejudge: bool = False


@dataclass(frozen=True)
class ModelJob:
    """One piece of model work: what it pins, how it drafts and how it commits."""

    # The service's model and settings, digested: work accepted under one is never finished
    # under another.
    model: str
    # The input revisions the work starts from, read only.
    pin: Callable[[], dict[str, Any]]
    # The model's output for one part of the pinned inputs, refused when they moved; no graph
    # write. Each part's output is saved as it comes, so a finish drafts only the parts unsaved.
    draft: Callable[[dict[str, Any], int], dict[str, Any]]
    # The graph effect of every part's output in the given bound store, refused (or, part by
    # part, skipped) where the inputs moved.
    commit: Callable[[GraphStore, dict[str, Any], list[dict[str, Any]]], dict[str, Any]]
    # How many parts the pinned inputs make: one model call each.
    parts: Callable[[dict[str, Any]], int] = lambda _: 1


JOB = (
    "MATCH (r:{label} {{id:$id}}) RETURN r.digest AS digest, r.state AS state, r.held AS held, "
    "r.result AS result, r.output AS output, coalesce(r.generation, 0) AS generation"
)


def look_up_job(store: GraphStore, receipt: Receipt) -> dict[str, Any]:
    """A request's kept state, read only: stored, or accepted with how many of its parts have a
    saved output.

    Raises:
        ReceiptUnknown: When the id has no receipt: nothing was accepted under it.
        MemoryConflict: When the id holds another operation or payload.
    """
    rows = store.read(JOB.format(label=store.settings.receipt_label), id=receipt.key)
    if not rows:
        raise ReceiptUnknown(
            "no record of this request id for this operation: a lookup applies nothing"
        )
    row = rows[0]
    if row["digest"] != receipt.digest:
        raise MemoryConflict("this request id was used for a different operation or payload")
    if (row["state"] or STORED) == STORED:
        return {"state": STORED, "result": json.loads(row["result"])}
    saved: list[object] = json.loads(row["output"]) if row["output"] else []
    done = sum(1 for part in saved if part is not None)
    return {"state": "accepted", "parts_saved": done, "parts": len(saved) or None, "result": None}


def _finish(store: GraphStore, receipt: Receipt, job: ModelJob) -> dict[str, Any]:
    label = store.settings.receipt_label

    def claim(tx: ManagedTransaction) -> dict[str, Any]:
        found = locked(tx, label, receipt)
        if found["state"] == STORED:
            return {"stored": found["result"]}
        if found["held"]["model"] != job.model:
            raise MemoryConflict(
                "the service's model or its settings changed since this request was accepted; "
                "nothing was applied: send a new request"
            )
        pinned = found["held"]["pinned"]
        rows = query(
            tx,
            f"MATCH (r:{label} {{id:$id}}) SET r.generation = coalesce(r.generation, 0) + 1, "
            "r.output = coalesce(r.output, $empty) "
            "RETURN r.generation AS generation, r.output AS output",
            id=receipt.key,
            empty=json.dumps([None] * job.parts(pinned)),
        )
        return {
            "pinned": pinned,
            "generation": rows[0]["generation"],
            "outputs": json.loads(rows[0]["output"]),
        }

    claimed = store.write(claim)
    if "stored" in claimed:
        return {**claimed["stored"], "replayed": True}
    pinned, generation = claimed["pinned"], int(claimed["generation"])
    outputs: list[dict[str, Any] | None] = claimed["outputs"]
    for part, saved in enumerate(outputs):
        if saved is not None:
            continue
        outputs[part] = job.draft(pinned, part)
        text = json.dumps(outputs, sort_keys=True, ensure_ascii=False)

        def save(tx: ManagedTransaction, text: str = text) -> None:
            # The receipt's write lock first: no later claim can come between the check and the
            # write, so a fenced-out finisher never overwrites the parts a later one saved.
            locked(tx, label, receipt)
            _held(tx, label, receipt, generation)
            query(
                tx,
                f"MATCH (r:{label} {{id:$id}}) SET r.output = $output",
                id=receipt.key,
                output=text,
            )

        store.write(save)
    drafted = [output for output in outputs if output is not None]

    def commit(tx: ManagedTransaction) -> dict[str, Any]:
        found = locked(tx, label, receipt)
        if found["state"] == STORED:
            return {**found["result"], "replayed": True}
        _held(tx, label, receipt, generation)
        result = job.commit(store.bound(tx), pinned, drafted)
        settle(tx, label, receipt, result)
        return result

    return store.write(commit)


def _held(tx: ManagedTransaction, label: str, receipt: Receipt, generation: int) -> None:
    """The claim still holds: no later finisher raised the generation.

    Raises:
        RequestInProgress: When a later finish claimed the request.
    """
    rows = query(tx, f"MATCH (r:{label} {{id:$id}}) RETURN r.generation AS g", id=receipt.key)
    if not rows or rows[0]["g"] != generation:
        raise RequestInProgress("a later finish claimed this request; it carries the work on")


def card_job(builder: CardBuilder, instance: str, name: str) -> ModelJob:
    """A card rebuild: pinned to the entity's revision, committed only at that revision."""

    def pin() -> dict[str, Any]:
        return {"name": name, "revision": int(builder.graph.entity(instance, name)["revision"])}

    def commit(
        bound: GraphStore, _: dict[str, Any], output: list[dict[str, Any]]
    ) -> dict[str, Any]:
        # The draft is of the pinned revision, and the commit refuses any other current one.
        graph = CardGraph(bound, builder.graph.policy)
        return CardBuilder(graph, builder.writer).rebuild(instance, name, output[0])

    return ModelJob(
        builder.writer.identity,
        pin,
        lambda pinned, _: builder.draft(instance, name, int(pinned["revision"])),
        commit,
    )


def lesson_job(builder: LessonBuilder, instance: str, request: LessonBuildCommand) -> ModelJob:
    """A lesson rebuild pinned to the lesson's revision, or a batch build pinned to its notes'
    source tokens; the commit refuses a lesson or a source that moved since the draft, and the
    draft refuses inputs that moved since they were pinned.

    Raises:
        SetupError: When the request names neither a lesson nor notes, or both.
    """
    if (request.lesson is None) == (not request.notes):
        raise SetupError("a lesson build names one lesson to rebuild, or the notes to judge")
    graph = builder.graph

    def pin() -> dict[str, Any]:
        if request.lesson is not None:
            return {"revision": int(graph.get(instance, request.lesson, current=False)["revision"])}
        # The candidate lessons and their revisions are fixed here and cut into pages, each one
        # saved part: a finish drafts only the pages not saved, and never meets other lessons.
        # The tokens are read first and the plan's own read of the notes must match them, so the
        # plan and the tokens rest on one state of the notes.
        tokens = _tokens(graph, instance, request.notes)
        plan = builder.plan(instance, request.notes, rejudge=request.rejudge, tokens=tokens)
        return {
            "tokens": tokens,
            "pages": [[[key, revision] for key, revision in page] for page in plan],
        }

    def draft(pinned: dict[str, Any], part: int) -> dict[str, Any]:
        if request.lesson is not None:
            return builder.draft_rebuild(instance, request.lesson, int(pinned["revision"]))
        # A request accepted before plans were pinned has tokens and no pages: it is drafted
        # as it was then, one part meeting the lessons nearest now.
        pages = pinned.get("pages")
        page = None if pages is None else [(str(k), int(r)) for k, r in pages[part]]
        return builder.draft_build(
            instance, request.notes, rejudge=request.rejudge, tokens=pinned["tokens"], page=page
        )

    def commit(
        bound: GraphStore, pinned: dict[str, Any], drafts: list[dict[str, Any]]
    ) -> dict[str, Any]:
        output = drafts[0] if len(drafts) == 1 else builder.merge_pages(drafts)
        # The judgement carries the revisions and source tokens it was made from, and the write
        # refuses any that moved since.
        held = LessonGraph(bound)
        if request.lesson is not None:
            return builder.rebuild(instance, request.lesson, output, held)
        # A note left out of a lesson was left out against that lesson as it was planned: when
        # any planned lesson moved since, under this transaction's locks, nothing is decided and
        # every note stays owed, to be judged again against the lessons as they are.
        pages = cast(list[list[list[Any]]], pinned.get("pages", []))
        planned = [(str(k), int(r)) for page in pages for k, r in page]
        moved = held.moved(instance, planned)
        if moved:
            output = builder.owed_again(output, moved)
        result = builder.commit(instance, output, held)
        # The twin merge of the lessons born here is its own model work; it is never run after
        # this commit, where a crash would lose it, but left to ``merge-lessons``, which judges
        # every reviewed lesson beside its twins. The disposition is stored with the result.
        twins = {"state": "deferred", "by": "merge-lessons", "lessons": result["new"]}
        return {**result, "twin_merge": twins}

    def parts(pinned: dict[str, Any]) -> int:
        return 1 if request.lesson is not None else len(pinned.get("pages", [None]))

    return ModelJob(builder.writer.identity, pin, draft, commit, parts)


def _tokens(graph: LessonGraph, instance: str, notes: tuple[str, ...]) -> dict[str, str]:
    return {str(row["note"]): str(row["token"]) for row in graph.sources(instance, notes)}


def model_command(
    store: GraphStore,
    instance: str,
    request: StrictModel,
    delivery: Delivery,
    job: Callable[[], ModelJob],
) -> dict[str, Any]:
    """One model request under its receipt. The receipt is read first: a lookup, and a request
    already stored, are answered from it alone, with no model and no source read; only a first
    submission or a finish builds the job.

    Raises:
        SetupError: When the request carries no request id.
        RequestInProgress: When a submission finds its id accepted and not finished.
    """
    if delivery.request_id is None:
        raise SetupError(f"a {type(request).__name__} needs a request id")
    receipt = receipt_for(
        instance, delivery.request_id, type(request).__name__, request.model_dump(mode="json")
    )
    if delivery.resolve:
        return look_up_job(store, receipt)
    try:
        found = look_up_job(store, receipt)
    except ReceiptUnknown:
        found = None
    if found is not None and found["state"] == STORED:
        return {**found["result"], "replayed": True}
    if found is None and delivery.finish:
        raise ReceiptUnknown(
            "no record of this request id for this operation: there is nothing to finish"
        )
    if found is not None and not delivery.finish:
        raise RequestInProgress(
            "this request id is accepted and not finished; look it up with --request-id, or "
            "finish it with --request-id and --finish"
        )
    built = job()
    if not delivery.finish:
        # A twin submitted at the same moment may reserve first: its kept state answers.
        twin = reserve(store, receipt, {"pinned": built.pin(), "model": built.model})
        if twin is not None:
            if twin["state"] == STORED:
                return {**twin["result"], "replayed": True}
            raise RequestInProgress("a twin submission with this request id is running it")
    return _finish(store, receipt, built)


def need_model[T](builder: T | None) -> T:
    if builder is None:
        raise SetupError("this memory service has no model for this build: its model is not set")
    return builder


class CleanApplyCommand(StrictModel):
    """``anamnema clean --apply``: judge a cleanup pass's pairs on the service's merge model and
    mark the repeats; with no subject, the topic groups that grew most since the last pass."""

    subject: tuple[Nonempty, ...] = ()


STATE_FIELDS = ("text", "status", "repeat_of", "wrong_open", "capture_origin")


def _states(notes: dict[str, dict[str, Any]]) -> dict[str, str]:
    """What each pair's verdict rests on, by note: a note whose text or standing moved since the
    plan is not marked on that verdict."""
    return {
        identity: digest({field: str(note.get(field)) for field in STATE_FIELDS})
        for identity, note in notes.items()
    }


def clean_job(
    store: GraphStore,
    services: CleanServices,
    instance: str,
    request: CleanApplyCommand,
    characters_per_token: float,
) -> ModelJob:
    """A cleanup pass: pinned to its plan and the state of every note in it, judged one judge
    call per part, each part's verdicts saved as they come; the commit marks the repeats of the
    pairs whose notes are still as planned, and counts the rest as stale."""
    batch = services.merge.batch_pairs

    def pin() -> dict[str, Any]:
        graph = CleanGraph(store, instance)
        answer, planned, sizes = planned_pass(
            graph, list(request.subject), characters_per_token, services.policy, services.merge
        )
        pairs = [asdict(pair) for pair in planned.pairs]
        notes = {pair.new: pair.new_note for pair in planned.pairs} | {
            pair.old: pair.old_note for pair in planned.pairs
        }
        return json.loads(
            json.dumps(
                {
                    "answer": answer,
                    "pairs": pairs,
                    "plan": [
                        planned.notes,
                        planned.characters,
                        planned.calls,
                        planned.already_judged,
                    ],
                    "copy": planned.copy_characters,
                    "sizes": sizes,
                    "states": _states(notes),
                },
                default=str,
            )
        )

    def draft(pinned: dict[str, Any], part: int) -> dict[str, Any]:
        chunk = pinned["pairs"][part * batch : (part + 1) * batch]
        try:
            found = services.judge.stored_verdicts([(p["old_note"], p["new_note"]) for p in chunk])
        except Exception as exc:  # one failed call defers its pairs and loses no other
            return {"verdicts": {}, "deferred": len(chunk), "failed": type(exc).__name__}
        verdicts = {str(place): verdict.value for place, verdict in found.items()}
        return {"verdicts": verdicts, "deferred": len(chunk) - len(verdicts)}

    def commit(
        bound: GraphStore, pinned: dict[str, Any], parts: list[dict[str, Any]]
    ) -> dict[str, Any]:
        graph = CleanGraph(bound, instance)
        current = graph.notes(sorted(pinned["states"]))
        now = _states(current)
        pairs = [CleanPair(**p) for p in pinned["pairs"]]
        verdicts: list[tuple[CleanPair, str]] = []
        stale = deferred = 0
        for part, output in enumerate(parts):
            deferred += int(output["deferred"])
            for place, verdict in output["verdicts"].items():
                pair = pairs[part * batch + int(place)]
                moved = [
                    identity
                    for identity in (pair.new, pair.old)
                    if identity not in current
                    or not live(current[identity])
                    or now[identity] != pinned["states"][identity]
                ]
                if moved:
                    stale += 1
                    continue
                verdicts.append((pair, verdict))
        graph.audit(
            [
                {
                    "new": p.new,
                    "old": p.old,
                    "score": p.score,
                    "verdict": v,
                    "model": services.judge.identity,
                    "by": "clean",
                }
                for p, v in verdicts
            ]
        )
        notes, characters, calls, already = pinned["plan"]
        planned = Plan(notes, pairs, characters, calls, already, pinned["copy"])
        outcome = mark(planned, graph, (verdicts, deferred), services.judge.identity)
        answer = pinned["answer"]
        record(graph, answer["subjects"], (notes, pinned["sizes"]), outcome)
        return {**applied(answer, outcome), "stale": stale, "parts": len(parts)}

    model = digest(
        {
            "judge": services.judge.identity,
            "merge": services.merge.model_dump(mode="json"),
            "clean": services.policy.model_dump(mode="json"),
        }
    )
    return ModelJob(model, pin, draft, commit, lambda pinned: -(-len(pinned["pairs"]) // batch))


class NamingCommand(StrictModel):
    """``anamnema name-notes --apply``: name the given notes, or one pending batch, on the
    service's naming model."""

    notes: tuple[Nonempty, ...] = ()
    pending: bool = False
    sample: Annotated[int, Field(gt=0)] | None = None
    seed: int = 0

    @model_validator(mode="after")
    def one_selection(self) -> Self:
        """Explicit notes or the pending batch, as the command line's group requires."""
        if bool(self.notes) == self.pending:
            raise ValueError("a naming request names its notes or asks for the pending batch")
        return self


NAMING_FIELDS = ("text", "source_ids")


def naming_job(builder: NamingBuilder, instance: str, request: NamingCommand) -> ModelJob:
    """Naming: pinned to the selected notes and their text and sources, one model call per
    batch, each batch's subjects saved as they come. A note that changed since it was pinned
    is left out of its batch's draft; the commit writes every saved batch in one transaction,
    and the write itself skips a note that changed since its draft."""
    batch = builder.writer.policy.batch
    store = builder.graph.store

    def states(notes: list[dict[str, Any]]) -> dict[str, str]:
        return {
            str(note["id"]): digest({field: str(note.get(field)) for field in NAMING_FIELDS})
            for note in notes
        }

    def pin() -> dict[str, Any]:
        draw = (request.sample, request.seed)
        ids = list(request.notes) or pending_ids(builder, instance, draw)
        if len(ids) > store.settings.max_items or len(set(ids)) != len(ids):
            raise SetupError("naming selection exceeds graph bounds or repeats an identity")
        return {"notes": ids, "states": states([store.note(instance, i) for i in ids])}

    def draft(pinned: dict[str, Any], part: int) -> dict[str, Any]:
        chunk = pinned["notes"][part * batch : (part + 1) * batch]
        # Each note is read once: the very object compared with the pin is the one judged.
        read = read_once(store, instance, chunk)
        now = states(read)
        kept = [note for note in read if now[str(note["id"])] == pinned["states"][str(note["id"])]]
        made = builder.draft(instance, kept)
        moved = sorted(set(chunk) - {str(note["id"]) for note in kept})
        return {**made, "changed_since_asked": moved}

    def commit(
        bound: GraphStore, pinned: dict[str, Any], parts: list[dict[str, Any]]
    ) -> dict[str, Any]:
        graph = NamingGraph(bound)
        seeded = graph.seed(instance)
        calls: list[dict[str, Any]] = []
        for part, output in enumerate(parts):
            chunk = pinned["notes"][part * batch : (part + 1) * batch]
            notes = [bound.note(instance, i) for i in chunk]
            graph.attempted(instance, notes)
            written = builder.write(instance, notes, output, graph)
            calls.append({**written, "changed_since_asked": output["changed_since_asked"]})
        return {**NamingBuilder.report(calls), "seeded": seeded, "parts": len(parts)}

    return ModelJob(
        builder.writer.identity,
        pin,
        draft,
        commit,
        lambda pinned: -(-len(pinned["notes"]) // batch),
    )


class LinkConceptsCommand(StrictModel):
    """``anamnema link-concepts``: the notes owed a judgement, those that fit no concept, given
    notes, or the counts; judged on the service's linking model and its own concept list."""

    pending: bool = False
    no_fit: bool = False
    notes: tuple[Nonempty, ...] = ()
    status: bool = False
    limit: Annotated[int, Field(gt=0)] = 200
    apply: bool = False

    @model_validator(mode="after")
    def one_selection(self) -> Self:
        """Exactly one selection, as the command line's group requires."""
        if sum((self.pending, self.no_fit, bool(self.notes), self.status)) != 1:
            raise ValueError("a link-concepts request names exactly one selection")
        return self


def concept_selection(
    store: GraphStore, instance: str, request: LinkConceptsCommand, linker: ConceptLinker
) -> list[dict[str, Any]]:
    """The notes this request judges, as the command line selects them."""
    args = argparse.Namespace(
        instance=instance,
        limit=request.limit,
        notes=list(request.notes) or None,
        no_fit=request.no_fit,
    )
    return selected_notes(args, ConceptLinkGraph(store), linker.policy, load_vocabulary())


def link_concepts_command(
    store: GraphStore,
    reach: tuple[ConceptLinker | None, SourceLookup | None],
    instance: str,
    request: LinkConceptsCommand,
    delivery: Delivery,
) -> dict[str, Any]:
    """The counts and a judge-only run are answered at once, writing nothing at all, no receipt
    either; an apply is a model job under its request id."""
    linker, sources = reach
    vocabulary = load_vocabulary()
    if request.status:
        kinds = concept_link_policy().link_kinds
        counts = ConceptLinkGraph(store).counts(instance, kinds)
        return {"vocabulary": vocabulary.version, "counts": counts}
    if not request.apply:
        judge = need_model(linker)
        notes = concept_selection(store, instance, request, judge)
        calls = link_batches(judge, store, sources, instance, notes, vocabulary, write=False)
        return {
            "mode": "dry-run",
            "vocabulary": vocabulary.version,
            "notes": len(notes),
            "calls": calls,
        }
    return model_command(
        store,
        instance,
        request,
        delivery,
        lambda: concept_job(store, (need_model(linker), sources), instance, request),
    )


def concept_job(
    store: GraphStore,
    reach: tuple[ConceptLinker, SourceLookup | None],
    instance: str,
    request: LinkConceptsCommand,
) -> ModelJob:
    """Linking notes to concepts: pinned to the selected notes and their text, one model call per
    batch, each batch's links saved as they come with the texts they judged; the commit links
    only a note still holding the judged text."""
    linker, sources = reach
    batch = linker.policy.batch
    vocabulary = load_vocabulary()

    def text_of(notes: list[dict[str, Any]]) -> dict[str, str]:
        return {str(n["id"]): digest(str(n["text"])) for n in notes}

    def pin() -> dict[str, Any]:
        notes = concept_selection(store, instance, request, linker)
        return {
            "notes": [str(n["id"]) for n in notes],
            "texts": text_of(notes),
            "vocabulary": vocabulary.version,
        }

    def draft(pinned: dict[str, Any], part: int) -> dict[str, Any]:
        chunk = pinned["notes"][part * batch : (part + 1) * batch]
        kinds = linker.policy.link_kinds
        # Each note is read once: the very object compared with the pin is the one judged.
        read = ConceptLinkGraph(store).notes(instance, kinds, chunk)
        now = text_of(read)
        kept = [n for n in read if now[str(n["id"])] == pinned["texts"].get(str(n["id"]))]
        moved = sorted(set(chunk) - {str(n["id"]) for n in kept})
        if not kept:
            return {"links": None, "texts": {}, "changed_since_asked": moved}
        try:
            judged = judge_batch(linker, (store, sources), instance, kept, vocabulary)
        except StoreUnavailable:
            raise  # the store failing is not this batch's answer: the request stays resumable
        except SetupError as exc:
            return {
                "links": None,
                "texts": {},
                "error": str(exc),
                "error_details": safe_details(exc),
                "changed_since_asked": moved,
            }
        return {
            "links": links_json(judged),
            "texts": {str(n["id"]): str(n["text"]) for n in kept},
            "report": batch_report(kept, judged),
            "changed_since_asked": moved,
        }

    def commit(
        bound: GraphStore, pinned: dict[str, Any], parts: list[dict[str, Any]]
    ) -> dict[str, Any]:
        if pinned["vocabulary"] != vocabulary.version:
            raise MemoryConflict("the concept list changed since the request; nothing applied")
        calls: list[dict[str, Any]] = []
        for output in parts:
            moved = {"changed_since_asked": output["changed_since_asked"]}
            if output["links"] is None:
                failure = {k: output[k] for k in ("error", "error_details") if k in output}
                calls.append({**moved, **failure})
                continue
            judged = links_of(output["links"])
            notes = [{"id": i, "text": text} for i, text in output["texts"].items()]
            written = write_batch(bound, instance, notes, judged, vocabulary)
            calls.append({**output["report"], **written, **moved})
        failed = any("error" in call or call.get("deferred") for call in calls)
        return {
            "status": "partial" if failed else "complete",
            "mode": "apply",
            "vocabulary": vocabulary.version,
            "notes": len(pinned["notes"]),
            "calls": calls,
            "parts": len(parts),
        }

    return ModelJob(
        digest({"linker": linker.model, "policy": linker.policy.model_dump(mode="json")}),
        pin,
        draft,
        commit,
        lambda pinned: -(-len(pinned["notes"]) // batch),
    )


class LinkEntitiesCommand(StrictModel):
    """``anamnema link-entities``: count the due notes, or link them on the service's model."""

    limit: Annotated[int, Field(gt=0)] = 100
    apply: bool = False


def link_entities_command(
    store: GraphStore,
    writer: EntityLinkWriter | None,
    instance: str,
    request: LinkEntitiesCommand,
    delivery: Delivery,
) -> dict[str, Any]:
    """The count of due notes is a read and writes nothing; an apply is a model job under its
    request id."""
    policy = writer.policy if writer is not None else entity_link_policy()
    if not request.apply:
        due = EntityLinkGraph(store, policy).pending(instance, request.limit)
        return {"mode": "dry-run", "due": len(due), "version": policy.version}
    return model_command(
        store,
        instance,
        request,
        delivery,
        lambda: entity_job(store, need_model(writer), instance, request),
    )


def entity_job(
    store: GraphStore, writer: EntityLinkWriter, instance: str, request: LinkEntitiesCommand
) -> ModelJob:
    """Linking notes to entities: pinned to the due notes and their text, one model call per
    batch, each batch's linking saved as it comes; the commit writes each effect only for the
    notes still holding the text judged (``commit_linking``)."""
    graph = EntityLinkGraph(store, writer.policy)
    batch = writer.policy.batch

    def pin() -> dict[str, Any]:
        due = graph.pending(instance, request.limit)
        return {
            "notes": [str(n["id"]) for n in due],
            "texts": {str(n["id"]): digest(str(n["text"])) for n in due},
        }

    def draft(pinned: dict[str, Any], part: int) -> dict[str, Any]:
        chunk = pinned["notes"][part * batch : (part + 1) * batch]
        # Each note is read once: the very object compared with the pin is the one judged.
        read = read_once(store, instance, chunk)
        kept = [n for n in read if digest(str(n["text"])) == pinned["texts"][str(n["id"])]]
        moved = sorted(set(chunk) - {str(n["id"]) for n in kept})
        linking = writer.judge(kept, graph.roster(instance)) if kept else None
        return {
            # Every note given to the judge with the very text it saw: an unnamed proposal rests
            # on all of them, answered or not.
            "inputs": {str(n["id"]): str(n["text"]) for n in kept},
            "linking": linking_json(linking) if linking else None,
            "changed_since_asked": moved,
        }

    def commit(
        bound: GraphStore, pinned: dict[str, Any], parts: list[dict[str, Any]]
    ) -> dict[str, Any]:
        held = EntityLinkGraph(bound, writer.policy)
        report: dict[str, Any] = {"notes": len(pinned["notes"]), "written": 0, "created": []}
        calls: list[dict[str, Any]] = []
        for output in parts:
            if output["linking"] is None:
                calls.append({"changed_since_asked": output["changed_since_asked"]})
                continue
            linking = linking_of(output["linking"])
            done = commit_linking(held, instance, output["inputs"], linking)
            report["written"] += done["written"]
            report["created"] += done["created"]
            calls.append(
                {
                    **done,
                    "problems": list(linking.problems),
                    "changed_since_asked": output["changed_since_asked"],
                }
            )
        # Work held back is listed apart from the work done, so it never reads as complete.
        held_back = {
            key: sorted({note for call in calls for note in call.get(key) or ()})
            for key in ("stale", "deferred", "changed_since_asked")
        }
        partial = any(held_back.values())
        return {
            "mode": "apply",
            "status": "partial" if partial else "complete",
            **report,
            **{key: notes for key, notes in held_back.items() if notes},
            "calls": calls,
            "parts": len(parts),
        }

    return ModelJob(
        writer.identity, pin, draft, commit, lambda pinned: -(-len(pinned["notes"]) // batch)
    )


def read_once(store: GraphStore, instance: str, ids: list[str]) -> list[dict[str, Any]]:
    """The notes still here, each read once; one gone since the pin is left out, so it counts as
    changed rather than failing the job."""
    found: list[dict[str, Any]] = []
    for identity in ids:
        try:
            found.append(store.note(instance, identity))
        except MemoryDenied:
            continue
    return found


class MergeLessonsCommand(StrictModel):
    """``anamnema merge-lessons``: judge the lessons that may be one lesson, on the service's
    lesson merge model; a dry run judges and writes nothing."""

    limit: Annotated[int, Field(gt=0)] | None = None
    groups: tuple[tuple[Nonempty, ...], ...] = ()
    apply: bool = False


def merge_lessons_command(
    reach: tuple[GraphStore, CPUEncoder, SourceLookup],
    merger: Merger | None,
    instance: str,
    request: MergeLessonsCommand,
    delivery: Delivery,
) -> dict[str, Any]:
    """A dry run is judged at once and writes nothing at all, no receipt either; an apply is a
    model job under its request id."""
    store = reach[0]
    groups = [list(group) for group in request.groups] or None
    if not request.apply:
        services = merge_services(reach, need_model(merger), instance)
        result = merge_lessons(services, instance, request.limit, groups, write=False)
        return {"instance": instance, **result}
    return model_command(
        store,
        instance,
        request,
        delivery,
        lambda: merge_job(
            merge_services(reach, need_model(merger), instance), instance, groups, request.limit
        ),
    )


def merge_job(
    services: MergeServices, instance: str, groups: list[list[str]] | None, limit: int | None
) -> ModelJob:
    """Merging lessons: pinned to the planned groups and every lesson's revision, one judge call
    per planned call, each call's merges saved ready to write; the commit writes a merge only
    while every joined lesson is at the revision judged and every note as the judge saw it."""
    store = services.store
    lessons = LessonGraph(store)

    def pin() -> dict[str, Any]:
        found, batches = merge_plan(services, instance, limit, groups)
        ids = [[[str(x["lesson_id"]) for x in group] for group in batch] for batch in batches]
        revisions = {
            str(x["lesson_id"]): int(x["revision"])
            for batch in batches
            for group in batch
            for x in group
        }
        return {"found": found, "batches": ids, "revisions": revisions}

    def current(pinned: dict[str, Any], group: list[str]) -> list[dict[str, Any]] | None:
        found: list[dict[str, Any]] = []
        for identity in group:
            try:
                lesson = lessons.get(instance, identity, current=False)
            except MemoryDenied:  # gone; a store that cannot answer fails the draft instead
                return None
            if lesson.get("status") in (RETIRED, MERGED):
                return None
            if int(lesson["revision"]) != pinned["revisions"][identity]:
                return None
            found.append(lesson)
        return found

    def draft(pinned: dict[str, Any], part: int) -> dict[str, Any]:
        # Each lesson is read once: the very lesson compared with the pin is the one judged.
        read = [(group, current(pinned, group)) for group in pinned["batches"][part]]
        kept = [found for _, found in read if found is not None]
        moved = sorted(i for group, found in read if found is None for i in group)
        if not kept:
            return {"merges": [], "problems": [], "judged": 0, "changed_since_asked": moved}
        judgement, notes = judge_merges(services, instance, kept)
        by_id = {str(x["lesson_id"]): x for group in kept for x in group}
        merges: list[dict[str, Any]] = []
        for merge in judgement.merges:
            joined = [by_id[i] for i in merge.lessons]
            ready = prepare(services, instance, merge, (joined, notes), judgement.model)
            report = merge_report(merge, joined, notes)
            merges.append({"ready": ready.model_dump(mode="json"), "report": report})
        return {
            "merges": merges,
            "problems": judgement.problems,
            "model": judgement.model,
            "judged": len(kept),
            "changed_since_asked": moved,
        }

    def commit(
        bound: GraphStore, pinned: dict[str, Any], parts: list[dict[str, Any]]
    ) -> dict[str, Any]:
        calls: list[dict[str, Any]] = []
        stale: list[str] = []
        for output in parts:
            written: list[dict[str, Any]] = []
            for saved in output["merges"]:
                ready = PreparedMerge.model_validate_json(json.dumps(saved["ready"]))
                if not still_judged(bound, instance, ready):
                    stale.extend(sorted(ready.held))
                    continue
                write_prepared(bound, instance, ready)
                written.append(saved["report"])
            calls.append(
                {
                    "merges": written,
                    "problems": output["problems"],
                    "changed_since_asked": output["changed_since_asked"],
                }
            )
        moved = sorted({i for call in calls for i in call["changed_since_asked"]})
        held_back = {"stale": sorted(stale), "changed_since_asked": moved}
        return {
            "instance": instance,
            "status": "partial" if stale or moved else "complete",
            "groups_found": pinned["found"],
            "groups_judged": sum(int(output["judged"]) for output in parts),
            "calls": calls,
            **{key: ids for key, ids in held_back.items() if ids},
            "parts": len(parts),
        }

    return ModelJob(
        services.merger.identity, pin, draft, commit, lambda pinned: len(pinned["batches"])
    )


class BriefCommand(StrictModel):
    """``anamnema brief --apply``: a briefing composed on the service's judge; the client saves
    its files. ``previous`` is the record of the briefing a rebuild refreshes."""

    subject: Nonempty
    selectors: tuple[Nonempty, ...]
    parent: str = ""
    origins: tuple[dict[str, JsonValue], ...] = ()
    previous: dict[str, JsonValue] | None = None
    rebuilt_from: str = ""


def brief_job(builder: BriefBuilder, instance: str, request: BriefCommand) -> ModelJob:
    """One part: a rebuild whose briefing is still current answers how far behind it is; any
    other is composed. The commit stores the answer and writes nothing."""
    selectors = tuple(brief_selector(key) for key in request.selectors)

    def draft(pinned: dict[str, Any], part: int) -> dict[str, Any]:
        if request.previous is not None:
            behind = builder.still_current(instance, dict(request.previous))
            if behind is not None:
                return {"unchanged": True, "behind": behind, "rebuilt_from": request.rebuilt_from}
        origins = tuple(dict(origin) for origin in request.origins)
        rendered, metadata = builder.compose(
            instance, request.subject, selectors, request.parent, origins
        )
        # Plain JSON, tuples as lists: the answer is saved and sent exactly as it is stored.
        composed = {
            "unchanged": False,
            "rendered": asdict(rendered),
            "metadata": metadata,
            "rebuilt_from": request.rebuilt_from,
        }
        return json.loads(json.dumps(composed))

    def commit(
        bound: GraphStore, pinned: dict[str, Any], parts: list[dict[str, Any]]
    ) -> dict[str, Any]:
        return parts[0]

    identity = digest(
        {"judge": builder.judge.identity, "policy": builder.policy.model_dump(mode="json")}
    )
    return ModelJob(identity, lambda: {"subject": request.subject}, draft, commit)


class BriefStoredCommand(StrictModel):
    """A stored briefing asked for by its request id alone: no subject, no prior record."""


def brief_stored(store: GraphStore, instance: str, delivery: Delivery) -> dict[str, Any]:
    """The briefing a ``brief`` request id holds, read only, so a client that failed to save it
    can save it without the judge and without the request it sent.

    Raises:
        ReceiptUnknown: When the id holds no briefing.
    """
    if delivery.request_id is None:
        raise SetupError("a stored briefing is asked for by its request id")
    found = kept(store, instance, delivery.request_id, BriefCommand.__name__)
    if found is None:
        raise ReceiptUnknown("no briefing is stored under this request id")
    return found
