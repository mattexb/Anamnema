"""``anamnema link-concepts``: link advice notes to the activities they matter before.

``--pending`` takes the notes owed a judgement, ``--no-fit`` those judged to fit none (for another
pass now that one may be proposed), ``--notes`` the ones named; ``--status`` only counts. One call
per ``batch`` notes. Without ``--apply`` every note is judged and nothing is written, not even a
proposal. With it, each guarded proposal is stored unconfirmed before any link names it, every
judged note gets its state and links, and the lessons holding notes linked to a proposed concept are
linked to it.

The command is ``link-concepts`` beside ``link-entities``; it is dry-run by default as that one
is.
"""

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any

from anamnema.concept_link_graph import ConceptLinkGraph
from anamnema.concept_linker import (
    ConceptLinker,
    ConceptLinkPolicy,
    Links,
    concept_link_policy,
    source_rows,
)
from anamnema.concept_store import ConceptStore
from anamnema.concepts import Concept, Vocabulary
from anamnema.extraction_config import extraction_config
from anamnema.graph_store import GraphStore
from anamnema.ingest_config import ArchiveSettings
from anamnema.lesson_writer import Proposal
from anamnema.local_model import local_model
from anamnema.memory_sources import SourceLookup
from anamnema.model_choice import runs_locally
from anamnema.setup_config import SetupConfig, SetupError
from anamnema.speech_policy import speech_policy


def add_link_concepts_arguments(parser: argparse.ArgumentParser) -> None:
    """``link-concepts (--pending | --no-fit | --notes ID... | --status) [--limit N] [--apply]``."""
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--pending", action="store_true", help="the notes owed a judgement")
    which.add_argument("--no-fit", action="store_true", help="the notes judged to fit none")
    which.add_argument("--notes", nargs="+", help="these notes, whatever their state")
    which.add_argument("--status", action="store_true", help="count notes per kind and state")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--concept-links-config", type=Path)
    parser.add_argument("--vocabulary", type=Path, help="the concept list (default: packaged)")
    parser.add_argument("--model-file", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--dry-run", action="store_true")


def concept_linker_for(
    args: argparse.Namespace,
    setup: SetupConfig,
    archive: ArchiveSettings,
    model: Path | None = None,
) -> ConceptLinker | None:
    """The linker on the install's own local model: ``--model-file``, or the model given; none
    when no model file is named."""
    chosen = model or getattr(args, "model_file", None)
    if chosen is None and runs_locally("concept-links"):
        return None
    provider = local_model(
        setup,
        archive,
        extraction_config(getattr(args, "extraction_config", None)),
        chosen,
        "concept-links",
    )
    policy = concept_link_policy(getattr(args, "concept_links_config", None))
    return ConceptLinker(provider, policy, speech_policy(args.speech_config))


def selected_notes(
    args: argparse.Namespace,
    links: ConceptLinkGraph,
    policy: ConceptLinkPolicy,
    vocabulary: Vocabulary,
) -> list[dict[str, Any]]:
    """The notes this call judges."""
    if args.limit < 1:
        raise SetupError("--limit must be positive")
    kinds = policy.link_kinds
    if args.notes:
        return links.notes(args.instance, kinds, list(args.notes))
    if args.no_fit:
        return links.no_fit(args.instance, kinds, args.limit)
    return links.pending(args.instance, kinds, vocabulary.version, args.limit)


def link_batches(
    linker: ConceptLinker,
    store: GraphStore,
    sources: SourceLookup | None,
    instance: str,
    notes: list[dict[str, Any]],
    vocabulary: Vocabulary,
    *,
    write: bool,
) -> list[dict[str, Any]]:
    """One linking call per batch; a call that fails is reported and its notes stay owed."""
    calls: list[dict[str, Any]] = []
    for start in range(0, len(notes), linker.policy.batch):
        batch = notes[start : start + linker.policy.batch]
        try:
            judged = judge_batch(linker, (store, sources), instance, batch, vocabulary)
        except SetupError as exc:
            calls.append({"notes": len(batch), "error": str(exc)})
            continue
        call = batch_report(batch, judged)
        if not write:
            calls.append({**call, "would_link": judged.bindings, "would_relabel": judged.kinds})
            continue
        calls.append({**call, **write_batch(store, instance, batch, judged, vocabulary)})
    return calls


def judge_batch(
    linker: ConceptLinker,
    reach: tuple[GraphStore, SourceLookup | None],
    instance: str,
    batch: list[dict[str, Any]],
    vocabulary: Vocabulary,
) -> Links:
    """The model's links for one batch, from the notes' rows and the live concepts; nothing is
    written."""
    store, sources = reach
    concepts = ConceptStore(store)
    rows = {
        str(n["id"]): source_rows(sources, store, instance, str(n["id"]), linker.policy)
        for n in batch
    }
    live = concepts.vocabulary(instance, vocabulary)
    return linker.link(batch, rows, live, concepts.closed(instance))


def batch_report(batch: list[dict[str, Any]], judged: Links) -> dict[str, Any]:
    """What one call judged: its notes' states, the concepts it proposed and refused."""
    states: dict[str, int] = {}
    for state in judged.states:
        states[state["state"]] = states.get(state["state"], 0) + 1
    return {
        "notes": len(batch),
        "states": states,
        "proposed": [p.concept.id for p in judged.proposals],
        "rejected": judged.rejected,
        "model": judged.model,
    }


def write_batch(
    store: GraphStore,
    instance: str,
    batch: list[dict[str, Any]],
    judged: Links,
    vocabulary: Vocabulary,
) -> dict[str, Any]:
    """Write one call's effects, every one only for the notes that still hold the very text
    judged, read under their write locks in the writing transaction: the links, the kinds and
    the lessons bound. A proposal rests on the batch as a whole and cannot be traced to one note,
    so a batch with a proposal and a note that changed is deferred whole: nothing is written and
    its notes stay owed."""
    links, concepts = ConceptLinkGraph(store), ConceptStore(store)
    texts = {str(n["id"]): str(n["text"]) for n in batch}
    holding = links.holding(instance, texts)
    stale = sorted(set(texts) - holding)
    if stale and judged.proposals:
        return {"written": 0, "relabelled": 0, "lessons_bound": {}, "deferred": stale}
    current = Links(
        bindings={n: cs for n, cs in judged.bindings.items() if n in holding},
        states=[s for s in judged.states if s["note"] in holding],
        proposals=judged.proposals,
        rejected=judged.rejected,
        model=judged.model,
        kinds=[k for k in judged.kinds if k["id"] in holding],
    )
    for proposal in current.proposals:
        concepts.write_proposed(
            instance,
            proposal.concept,
            (proposal.fires_on, proposal.not_on),
            "proposed while linking notes",
            current.model,
        )
    held = {n: texts[n] for n in holding}
    written = links.write(instance, current, held, vocabulary.version)
    relabelled = links.relabel(instance, current.kinds, current.model)
    memory = {str(row["name"]) for row in concepts.proposed(instance)}
    linked = {c for cs in current.bindings.values() for c in cs if c in memory}
    return {
        "written": written,
        "relabelled": relabelled,
        "lessons_bound": {
            name: links.bind_lessons(
                instance, name, [n for n, cs in current.bindings.items() if name in cs]
            )
            for name in sorted(linked)
        },
        "stale": stale,
    }


def links_json(judged: Links) -> dict[str, Any]:
    """One call's links as JSON, so a job can save them and write them later."""
    return {
        "bindings": judged.bindings,
        "states": judged.states,
        "proposals": [
            {"concept": asdict(p.concept), "fires_on": p.fires_on, "not_on": p.not_on}
            for p in judged.proposals
        ],
        "rejected": judged.rejected,
        "model": judged.model,
        "kinds": judged.kinds,
    }


def links_of(data: dict[str, Any]) -> Links:
    """The links a job saved, as the write takes them."""
    proposals: list[Proposal] = []
    for p in data["proposals"]:
        c = p["concept"]
        concept = Concept(
            id=str(c["id"]),
            definition=str(c["definition"]),
            aliases=tuple(c["aliases"]),
            write_suffixes=tuple(c["write_suffixes"]),
            operators=tuple(c["operators"]),
            status=str(c["status"]),
            origin=str(c["origin"]),
        )
        proposals.append(Proposal(concept, dict(p["fires_on"]), dict(p["not_on"])))
    return Links(
        bindings={k: list(v) for k, v in data["bindings"].items()},
        states=list(data["states"]),
        proposals=proposals,
        rejected=list(data["rejected"]),
        model=str(data["model"]),
        kinds=list(data["kinds"]),
    )
