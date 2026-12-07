"""``anamnema link-concepts``: link advice notes to the activities they matter before.

Ported from the source project (7b8d1c9): ``run_link``, ``LinkTarget``, ``_link_batches`` and
``_dry_link_call`` of ``cli/lessons.py``, and the ``link`` parser. ``--pending`` takes the notes
owed a judgement, ``--no-fit`` those judged to fit none (for another pass now that one may be
proposed), ``--notes`` the ones named; ``--status`` only counts. One call per ``batch`` notes.
Without ``--apply`` every note is judged and nothing is written, not even a proposal. With it,
each guarded proposal is stored unconfirmed before any link names it, every judged note gets its
state and links, and the lessons holding notes linked to a proposed concept are linked to it.

The command is ``link-concepts`` beside ``link-entities``; it is dry-run by default as that one
is, where the source project writes unless ``--dry-run``.
"""

import argparse
from pathlib import Path
from typing import Any

from anamnema.concept_link_graph import ConceptLinkGraph
from anamnema.concept_linker import (
    ConceptLinker,
    ConceptLinkPolicy,
    concept_link_policy,
    source_rows,
)
from anamnema.concept_store import ConceptStore
from anamnema.concepts import Vocabulary, load_vocabulary
from anamnema.extraction_config import extraction_config
from anamnema.graph_store import GraphStore
from anamnema.ingest_config import ArchiveSettings
from anamnema.local_model import local_model
from anamnema.memory_sources import SourceLookup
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
    if chosen is None:
        return None
    provider = local_model(setup, archive, extraction_config(args.extraction_config), chosen)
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
    links, concepts = ConceptLinkGraph(store), ConceptStore(store)
    policy = linker.policy
    calls: list[dict[str, Any]] = []
    for start in range(0, len(notes), policy.batch):
        batch = notes[start : start + policy.batch]
        rows = {
            str(n["id"]): source_rows(sources, store, instance, str(n["id"]), policy) for n in batch
        }
        live = concepts.vocabulary(instance, vocabulary)
        try:
            judged = linker.link(batch, rows, live, concepts.closed(instance))
        except SetupError as exc:
            calls.append({"notes": len(batch), "error": str(exc)})
            continue
        states: dict[str, int] = {}
        for state in judged.states:
            states[state["state"]] = states.get(state["state"], 0) + 1
        call: dict[str, Any] = {
            "notes": len(batch),
            "states": states,
            "proposed": [p.concept.id for p in judged.proposals],
            "rejected": judged.rejected,
            "model": judged.model,
        }
        if not write:
            calls.append({**call, "would_link": judged.bindings, "would_relabel": judged.kinds})
            continue
        for proposal in judged.proposals:
            concepts.write_proposed(
                instance,
                proposal.concept,
                (proposal.fires_on, proposal.not_on),
                "proposed while linking notes",
                judged.model,
            )
        texts = {str(n["id"]): str(n["text"]) for n in batch}
        call["written"] = links.write(instance, judged, texts, vocabulary.version)
        call["relabelled"] = links.relabel(instance, judged.kinds, judged.model)
        memory = {str(row["name"]) for row in concepts.proposed(instance)}
        linked = {c for cs in judged.bindings.values() for c in cs if c in memory}
        call["lessons_bound"] = {
            name: links.bind_lessons(
                instance, name, [n for n, cs in judged.bindings.items() if name in cs]
            )
            for name in sorted(linked)
        }
        calls.append(call)
    return calls


def run_link_concepts(
    args: argparse.Namespace,
    store: GraphStore,
    sources: SourceLookup | None,
    linker: ConceptLinker | None,
) -> dict[str, Any]:
    """Count, or judge the selected notes; dry-run unless ``--apply``."""
    policy = concept_link_policy(args.concept_links_config)
    vocabulary = load_vocabulary(args.vocabulary)
    links = ConceptLinkGraph(store)
    if args.status:
        counts = links.counts(args.instance, policy.link_kinds)
        return {"vocabulary": vocabulary.version, "counts": counts}
    notes = selected_notes(args, links, policy, vocabulary)
    if linker is None:
        raise SetupError("link-concepts needs --model-file to judge notes")
    calls = link_batches(
        linker, store, sources, args.instance, notes, vocabulary, write=bool(args.apply)
    )
    return {
        "status": "partial"
        if any("error" in call or call.get("states", {}).get("failed", 0) for call in calls)
        else "complete",
        "mode": "apply" if args.apply else "dry-run",
        "vocabulary": vocabulary.version,
        "notes": len(notes),
        "calls": calls,
    }


def link_now(
    linker: ConceptLinker | None,
    store: GraphStore,
    sources: SourceLookup | None,
    instance: str,
    ids: list[str],
) -> dict[str, Any]:
    """Link these notes at once if they are owed it (a capture's or a remembered note); a step
    that cannot run says so and leaves them owed (the source project ``_chain``)."""
    if linker is None:
        return {"notes": len(ids), "linked": False, "reason": "no linking model given"}
    try:
        vocabulary = load_vocabulary()
        owed = ConceptLinkGraph(store).pending(
            instance, linker.policy.link_kinds, vocabulary.version, len(ids) or 1, ids
        )
        if not owed:
            return {"notes": 0, "linked": False, "reason": "no note owed a link"}
        calls = link_batches(linker, store, sources, instance, owed, vocabulary, write=True)
    except SetupError as exc:
        return {"notes": len(ids), "linked": False, "reason": str(exc)}
    failed = [c["error"] for c in calls if "error" in c]
    return {
        "notes": len(owed),
        "linked": not failed,
        **({"reason": "; ".join(failed)} if failed else {}),
        "calls": calls,
    }
