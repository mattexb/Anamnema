"""One command family over the shared memory core; setup remains separately gated."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol, cast

import uvicorn
from pydantic import ValidationError

from anamnema import review_pace
from anamnema.archive_access import connect, keyring_secret, keyring_uri
from anamnema.archive_mongo import MongoArchive
from anamnema.binding import bindings
from anamnema.brief_ask_cli import (
    add_brief_ask_arguments,
    run_brief_ask,
    run_subject_report,
)
from anamnema.briefing_cli import add_brief_arguments, brief_request, run_brief
from anamnema.capture_cli import (
    CaptureInput,
    add_capture_arguments,
    grow_capture,
    prepare_capture,
    store_capture,
)
from anamnema.card_cli import CARD_COMMANDS, add_card_arguments, run_cards, selected_builder
from anamnema.card_policy import card_policy
from anamnema.chunks import chunks
from anamnema.clean_cli import add_clean_arguments, run_clean
from anamnema.concept_cli import add_concept_arguments, run_concept
from anamnema.concept_link_cli import (
    add_link_concepts_arguments,
    concept_linker_for,
    link_now,
    run_link_concepts,
)
from anamnema.condition_judge import ConditionCheck, condition_check, condition_policy
from anamnema.decide_cli import add_decide_arguments, decision_args
from anamnema.extraction_config import extraction_config
from anamnema.extraction_store import ExtractionStore
from anamnema.fit_cli import add_fit_arguments, add_rating_arguments, run_fit, run_rating
from anamnema.graph_corrections import history
from anamnema.graph_store import GraphStore, connect_graph
from anamnema.identity_store import add_identity_arguments, run_identity
from anamnema.image_cli import add_image_arguments, run_image
from anamnema.image_policy import image_policy
from anamnema.ingest_config import ArchiveSettings, archive_settings
from anamnema.installed import needs
from anamnema.judge_config import judge_deployment
from anamnema.lesson_cli import (
    LESSON_COMMANDS,
    add_lesson_arguments,
    place_notes,
    run_against,
    run_lessons,
    run_lessons_stopped,
    run_retire,
    run_reword,
    run_rules,
    run_settle,
    selected_lessons,
)
from anamnema.lesson_graph import LessonGraph
from anamnema.lesson_merge_cli import add_merge_lessons_arguments, run_merge_lessons
from anamnema.lesson_policy import lesson_policy
from anamnema.lesson_read import LessonReader
from anamnema.local_model import local_model
from anamnema.loop_cli import add_loop_arguments, run_loop_check
from anamnema.manual_memory import ADVICE_KINDS, MANUAL_KINDS, Entry, remember
from anamnema.memory_audit import add_audit_arguments, run_audit
from anamnema.memory_config import load_memory
from anamnema.memory_engine import MemoryEngine
from anamnema.memory_loader import MemoryLoader
from anamnema.memory_models import Correction, Facet, RewordRequest
from anamnema.memory_service import create_memory_app
from anamnema.memory_sources import SourceLookup
from anamnema.merge_graph import MergeGraph
from anamnema.merge_judge import MergeJudge
from anamnema.merge_policy import merge_policy
from anamnema.model_choice import runs_locally
from anamnema.naming_cli import add_naming_arguments, run_naming
from anamnema.nightly import lesson_notes
from anamnema.note_echo import NoteEcho
from anamnema.notes_policy import notes_policy
from anamnema.onnx_ranker import ONNXRanker, load_onnx
from anamnema.processing import prepare
from anamnema.project_cli import add_project_arguments, run_project
from anamnema.repeat_merge import RepeatMerger
from anamnema.reranker_service import create_reranker_app
from anamnema.retrieval import Retriever
from anamnema.retrieval_config import RetrievalSettings, load_retrieval
from anamnema.search_services import (
    CPUEncoder,
    CPUReranker,
    LocalJSON,
    SearchServices,
    load_search_services,
)
from anamnema.service_config import ServiceSettings, load_service
from anamnema.setup_config import SetupConfig, SetupError, load_config
from anamnema.source_display import SourceDisplay
from anamnema.source_policy import source_policy
from anamnema.speech_policy import speech_policy
from anamnema.substrates.claude import ClaudeAdapter
from anamnema.substrates.claude_speech import ClaudeSpeechReader
from anamnema.turn_cli import add_turn_arguments, run_turn
from anamnema.web_store import WebRepeatMerger, WebServices, WebStorer, web_store_policy
from anamnema.window_store import WindowStore

COMMANDS = (
    "brief",
    "name-notes",
    "capture",
    "store",
    "web-store",
    "search",
    "source",
    "check",
    "reword",
    "history",
    "unmerge",
    "serve",
    "serve-reranker",
    "remember",
    "decide",
    "concept",
    "fit",
    "project",
    "audit",
    "rating",
    "identity",
    "image",
    "clean",
    "merge-lessons",
    "lessons-stopped",
    "brief-ask",
    "subject-report",
    "turn",
    "loop-check",
    "link-concepts",
    *CARD_COMMANDS,
    *LESSON_COMMANDS,
)


class CommandParsers(Protocol):
    """Only argparse's public parser-building surface is needed here."""

    def add_parser(self, name: str, **kwargs: Any) -> argparse.ArgumentParser:
        """Create a child command."""
        ...


def add_memory_commands(commands: CommandParsers) -> None:
    """Expose complete help without opening stores, loading models or looking up secrets."""
    descriptions = {
        "brief": "build source-backed recall from an explicit request; dry-run by default",
        "name-notes": "name owned notes from verified sources; dry-run by default",
        "capture": "capture marked self-notes without a notes-model call; dry-run by default",
        "store": "store already-extracted closed Claude stretches; dry-run by default",
        "web-store": "store extracted web facts as web notes, judged against older web notes",
        "search": "search your source-linked notes by meaning, words and identifiers",
        "source": "open a note's exact original archive records",
        "check": "apply an accountable source-backed correction from JSON",
        "reword": "the same note in new words, the old words kept; no check recorded",
        "history": "show a note's correction history, including after deletion",
        "unmerge": "restore a merged occurrence as its own source-linked note",
        "entities": "inspect or explicitly decide your source-linked entity state",
        "card": "read an entity's current source-backed card",
        "build-cards": "rebuild an entity card with an explicitly selected model",
        "lesson": "read an owned current lesson or explicitly inspect its history",
        "build-lessons": "aggregate source-backed notes or rebuild an existing lesson",
        "lesson-against": "nominate a source-backed counterexample without counting delivery",
        "reword-lesson": "reword an owned lesson's routes by hand, as a new version",
        "retire-lesson": "retire a wrong lesson (its rule changed, or a task now done)",
        "settle-lesson": "settle a lesson in conflict by the owner's words, as a new version",
        "lesson-rules": "set the match rules that bring an owned lesson before an action",
        "concept": "review the memory's proposed activity concepts, one decision per call",
        "remember": "write a fact, failure or principle by hand, kept as its own original",
        "decide": "keep a challenged decision as one note: case for, risks, verdict, holds",
        "identity": "add or drop a critical identity entry; write the identity boot file",
        "image": "keep, read, link, replace or discard a picture; decide pasted ones",
        "clean": "plan or run the cleanup pass that marks repeated stored notes; undo, list",
        "lessons-stopped": "every lesson with a counterexample, its vote, which ones stopped",
        "merge-lessons": "join lessons that are one lesson, judged with their notes and sources",
        "brief-ask": "a subject in words becomes a held briefing, unless one already covers it",
        "subject-report": "the session's subject requests and reminders, counted",
        "fit": "mark one subject link of a note incorrect, or restore it; the note is unchanged",
        "project": "retire a deleted project's decisions, or restore them; dry-run default",
        "audit": "apply a memory audit's corrections, or undo a batch; dry-run default",
        "rating": "a note's trust, usefulness and priority, for now or for the past",
        "turn": "what stands behind a turn line: one message's deliveries, by road",
        "loop-check": "does the self-correction loop work: one window's or one day's record",
        "link-concepts": "link advice notes to the activities they matter before; dry-run default",
        "serve": "serve memory on localhost with per-instance bearer authentication",
        "serve-reranker": "serve the packaged CPU ONNX reranker on localhost",
    }
    for name, description in descriptions.items():
        command = commands.add_parser(name, help=description, description=description)
        _add_common_arguments(name, command)
        _add_topic_arguments(name, command)
        _add_model_arguments(name, command)
        _add_review_arguments(name, command)
        _add_self_notes_arguments(name, command)
        _add_note_arguments(name, command)
        _add_operation_arguments(name, command)


_CONFIG_OPTIONS = (
    "config",
    "archive-config",
    "memory-config",
    "search-config",
    "retrieval-config",
    "service-config",
    "source-config",
    "speech-config",
    "cards-config",
    "lessons-config",
    "naming-config",
    "images-config",
)


def _add_common_arguments(name: str, command: argparse.ArgumentParser) -> None:
    """The configuration files every command takes, and the instance all but the services need."""
    for option in _CONFIG_OPTIONS:
        command.add_argument(f"--{option}", type=Path, help="complete nonsecret JSON configuration")
    if name not in ("serve", "serve-reranker"):
        command.add_argument(
            "--instance", help="assistant owning this local operation (default: installed)"
        )
        needs(command, "instance")


def _add_topic_arguments(name: str, command: argparse.ArgumentParser) -> None:
    """The arguments that belong to one family of commands (cards, lessons, briefs, capture)."""
    if name in CARD_COMMANDS:
        add_card_arguments(name, command)
    if name in LESSON_COMMANDS:
        add_lesson_arguments(name, command)
    adder = _TOPIC_ADDERS.get(name)
    if adder is not None:
        adder(command)


_TOPIC_ADDERS: dict[str, Callable[[argparse.ArgumentParser], None]] = {
    "name-notes": add_naming_arguments,
    "brief": add_brief_arguments,
    "concept": add_concept_arguments,
    "capture": add_capture_arguments,
}


def _add_model_arguments(name: str, command: argparse.ArgumentParser) -> None:
    """The judge deployment of ``serve`` and the lesson model file of the commands that place."""
    if name == "serve":
        command.add_argument(
            "--condition-judge-config",
            type=Path,
            help="judge deployment (executable, cwd, model) that checks lesson conditions",
        )
    if name in ("check", "serve", "build-lessons", "remember"):
        command.add_argument("--lesson-model-file", type=Path)


def _add_subject_report_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--session", required=True)
    command.add_argument("--deployment", type=Path, help="default: the installed recall deployment")
    needs(command, "deployment")


_REVIEW_ADDERS: dict[str, Callable[[argparse.ArgumentParser], None]] = {
    "identity": add_identity_arguments,
    "image": add_image_arguments,
    "clean": add_clean_arguments,
    "merge-lessons": add_merge_lessons_arguments,
    "brief-ask": add_brief_ask_arguments,
    "fit": add_fit_arguments,
    "project": add_project_arguments,
    "audit": add_audit_arguments,
    "rating": add_rating_arguments,
    "turn": add_turn_arguments,
    "link-concepts": add_link_concepts_arguments,
    "loop-check": add_loop_arguments,
    "subject-report": _add_subject_report_arguments,
    "decide": add_decide_arguments,
}


def _add_review_arguments(name: str, command: argparse.ArgumentParser) -> None:
    """The arguments of the commands that decide, review or report on stored memory."""
    adder = _REVIEW_ADDERS.get(name)
    if adder is not None:
        adder(command)


def _add_remember_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--kind", required=True, choices=MANUAL_KINDS)
    command.add_argument("--text", required=True)
    command.add_argument("--author", help="who wrote it (default: the instance)")
    command.add_argument("--session", help="the session it belongs to")
    command.add_argument("--record", help="the transcript record it is about")
    command.add_argument(
        "--entity", action="append", default=[], help="add it to this card (repeatable)"
    )
    command.add_argument("--event-time", help="when the event happened (ISO), when known")
    command.add_argument("--project", help="the project it belongs to, without --record")
    command.add_argument("--said-by", help="with --kind rule: who stated the rule")


def _add_self_notes_arguments(name: str, command: argparse.ArgumentParser) -> None:
    """``remember`` and the card model file, then the extraction config its group shares."""
    if name == "remember":
        _add_remember_arguments(command)
    if name in ("check", "serve", "build-cards", "remember", "decide"):
        command.add_argument("--card-model-file", type=Path)
    if name in (
        "check",
        "serve",
        "build-cards",
        "build-lessons",
        "name-notes",
        "remember",
        "decide",
        "link-concepts",
    ):
        command.add_argument("--extraction-config", type=Path)


def _add_note_arguments(name: str, command: argparse.ArgumentParser) -> None:
    """The note a command points at, and what it does with it."""
    if name in ("source", "history", "unmerge", "reword"):
        command.add_argument("--note", required=True)
    if name in ("unmerge", "reword"):
        command.add_argument("--reason", required=True)
    if name == "reword":
        command.add_argument("--text", required=True, help="the new full text, the same facts")
        command.add_argument("--by", help="who rewords (default: the assistant instance)")
    if name == "source":
        command.add_argument(
            "--raw", action="store_true", help="include exact raw original records"
        )


def _add_search_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("question")
    command.add_argument("--page", type=int, default=1)
    command.add_argument("--facet", action="append", default=[], help="exact kind=value identifier")
    command.add_argument(
        "--at", help="ask about this past time (ISO with its offset); default: now"
    )


def _add_check_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--file", type=Path, required=True, help="correction JSON document")
    command.add_argument(
        "--state-dir",
        type=Path,
        help="the hooks' state folder: an applied verdict is kept there, so the next review "
        "does not ask about the note again",
    )


def _add_reranker_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--model-dir", type=Path, required=True)
    command.add_argument("--onnx-config", type=Path)


def _add_web_store_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--merge-config", type=Path)
    command.add_argument("--merge-model-file", type=Path)
    command.add_argument("--extraction-config", type=Path)
    command.add_argument("--facts-dir", type=Path, required=True)
    command.add_argument("--limit", type=int, default=1, help="facts files to store")


def _add_store_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--merge-config", type=Path)
    command.add_argument("--merge-model-file", type=Path)
    command.add_argument(
        "--hook-state-dir",
        type=Path,
        help="hooks' state folder: a delivered note said back is no repeat",
    )
    command.add_argument("--file", type=Path, required=True)
    command.add_argument("--session", required=True)
    command.add_argument("--run", required=True, help="exact successful extraction run fingerprint")
    command.add_argument("--closed", action="store_true")
    for option in ("notes-config", "extraction-config"):
        command.add_argument(f"--{option}", type=Path)
    mode = command.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="report inputs without infrastructure (default)",
    )
    mode.add_argument(
        "--apply", action="store_true", help="verify saved chunks/sources and insert memory"
    )


_OPERATION_ADDERS: dict[str, Callable[[argparse.ArgumentParser], None]] = {
    "search": _add_search_arguments,
    "check": _add_check_arguments,
    "serve-reranker": _add_reranker_arguments,
    "web-store": _add_web_store_arguments,
    "store": _add_store_arguments,
}


def _add_operation_arguments(name: str, command: argparse.ArgumentParser) -> None:
    """The arguments of the operations that read, correct, serve or store."""
    adder = _OPERATION_ADDERS.get(name)
    if adder is not None:
        adder(command)


def _brief_preview(args: argparse.Namespace) -> dict[str, Any] | None:
    """The dry-run report of ``brief``; none when ``--apply`` goes on to the services."""
    request = brief_request(args)
    if args.apply and args.judge_config is None:
        raise SetupError("brief --apply requires --judge-config")
    if args.apply:
        return None
    return {
        "mode": "dry-run",
        "selectors": len(request.selectors),
        "owned_selection_verified": False,
        "model_called": False,
        "files_written": False,
    }


def _name_notes_preview(args: argparse.Namespace) -> dict[str, Any] | None:
    """The dry-run report of ``name-notes``; none when ``--apply`` goes on."""
    if args.sample is not None and not args.pending:
        raise SetupError("--sample draws from the pending notes: give it with --pending")
    if args.apply and args.model_file is None and runs_locally("naming"):
        raise SetupError("naming apply requires --model-file")
    if args.apply:
        return None
    return {
        "mode": "dry-run",
        "subjects_judged": False,
        "graph_written": False,
        "selection": "pending" if args.pending else "explicit",
        "requested_notes": len(args.note or []),
        "sample": args.sample,
        "seed": args.seed if args.sample is not None else None,
    }


def _store_preview(args: argparse.Namespace) -> dict[str, Any]:
    """The dry-run report of ``store``: the closed stretches the file holds."""
    settings = archive_settings(args.archive_config)
    snapshot = ClaudeAdapter(settings).read(
        args.file, args.instance, args.session, closed=args.closed
    )
    return {
        "mode": "dry-run",
        "closed_stretches": len(prepare(snapshot).windows),
        "run": args.run,
        "saved_notes_verified": False,
        "graph_written": False,
    }


def _local_preview(args: argparse.Namespace) -> tuple[CaptureInput | None, dict[str, Any] | None]:
    """Source preparation and no-op reports precede every credential/service operation."""
    if args.command == "brief":
        preview = _brief_preview(args)
        if preview is not None:
            return None, preview
    if args.command == "name-notes":
        preview = _name_notes_preview(args)
        if preview is not None:
            return None, preview
    capture = prepare_capture(args) if args.command == "capture" else None
    if capture is not None and (not args.apply or not capture.marks):
        return capture, capture.preview(args.apply)
    if args.command == "store" and not args.apply:
        return None, _store_preview(args)
    return capture, None


def _serve_reranker(
    args: argparse.Namespace,
    setup: SetupConfig,
    archive: ArchiveSettings,
    service: ServiceSettings,
    policy: SearchServices,
) -> dict[str, Any]:
    """Run the packaged reranker on its configured host and port until it stops."""
    tokens = _tokens(setup, archive, service)
    ranker = ONNXRanker(args.model_dir, load_onnx(args.onnx_config))
    app = create_reranker_app(ranker, service, tokens, policy.rerank_path)
    uvicorn.run(
        app,
        host=setup.services.reranker.host,
        port=setup.services.reranker.port,
        access_log=False,
    )
    return {"status": "success", "service": "reranker-stopped"}


def _source_command(
    args: argparse.Namespace,
    setup: SetupConfig,
    archive: ArchiveSettings,
    graph: GraphStore,
    sources: SourceLookup,
) -> dict[str, Any] | None:
    """The commands that need the sources but no encoder; none for any other command."""
    if args.command == "source":
        return sources.open_note(graph, args.instance, args.note, args.raw)
    if args.command == "lesson-against":
        return run_against(args, graph, sources)
    if args.command == "brief":
        return run_brief(args, graph, sources)
    if args.command == "lesson-rules":
        return run_rules(args, graph)
    if args.command == "identity":
        graph.ensure_schema()
        return run_identity(args, graph)
    if args.command == "concept":
        graph.ensure_schema()
        return run_concept(args, graph)
    if args.command == "link-concepts":
        graph.ensure_schema()
        linker = None if args.status else concept_linker_for(args, setup, archive)
        return run_link_concepts(args, graph, sources, linker)
    return None


def _run_capture(
    args: argparse.Namespace,
    capture: CaptureInput,
    original: MongoArchive,
    graph: GraphStore,
    sources: SourceLookup,
    encoder: CPUEncoder,
) -> dict[str, Any]:
    """Store the marked self-notes, then place the advice notes they made."""
    graph.ensure_schema()
    done = store_capture(capture, original, graph, sources, encoder)
    ids: object = done.get("note_ids") or []
    stored = [str(n) for n in cast(list[object], ids)] if isinstance(ids, list) else []
    # The capture's own advice notes no lesson has judged: the capture worker places
    # them at once, so a marked mistake never waits for a run.
    p = capture.policy
    owed = (
        lesson_notes(
            graph,
            args.instance,
            (*p.failure_kinds, *p.principle_kinds),
            p.chain_limit,
            stored,
        )
        if stored
        else []
    )
    return {
        **done,
        "lesson_notes": owed,
        "card_growth": grow_capture(args, capture, graph, stored),
    }


def _run_remember(
    args: argparse.Namespace,
    setup: SetupConfig,
    archive: ArchiveSettings,
    graph: GraphStore,
    original: MongoArchive,
    sources: SourceLookup,
    encoder: CPUEncoder,
) -> dict[str, Any]:
    """Write one fact, failure, principle or rule by hand; advice is linked and placed at once."""
    graph.ensure_schema()
    entry = Entry(
        args.kind,
        args.text,
        args.author or args.instance,
        args.session,
        args.record,
        tuple(args.entity),
        args.event_time,
        args.project,
        getattr(args, "said_by", None),
    )
    # The lesson model is loaded before anything is written: a bad model or extraction
    # file refuses the command with nothing stored, never after the note exists.
    advice = args.kind in ADVICE_KINDS
    builder = selected_lessons(args, setup, archive, graph, encoder, sources) if advice else None
    linker = concept_linker_for(args, setup, archive, args.lesson_model_file) if advice else None
    done = remember(
        (graph, original, sources, encoder),
        speech_policy(args.speech_config),
        args.instance,
        entry,
        selected_builder(args, setup, archive, graph),
    )
    if advice and done.get("note"):
        # A hand-written failure or principle is linked to its activities and joins a
        # lesson at once, as a captured one is; without the model
        # it waits for the chain.
        done["link_step"] = link_now(linker, graph, sources, args.instance, [str(done["note"])])
        done["lesson_step"] = place_notes(builder, graph, args.instance, (str(done["note"]),))
    return done


def _encoder_command(
    args: argparse.Namespace,
    configs: tuple[SetupConfig, ArchiveSettings],
    stores: tuple[GraphStore, MongoArchive, SourceLookup],
    encoder: CPUEncoder,
    capture: CaptureInput | None,
) -> dict[str, Any] | None:
    """The commands that need the encoder but no retrieval engine; none for any other."""
    setup, archive = configs
    graph, original, sources = stores
    if args.command == "store":
        graph.ensure_schema()
        return _store(args, original, graph, sources, encoder)
    if args.command == "web-store":
        graph.ensure_schema()
        return _web_store(args, original, graph, encoder)
    if args.command == "image":
        images = (image_policy(args.images_config), speech_policy(args.speech_config))
        return run_image(args, graph, encoder, images)
    if capture is not None:
        return _run_capture(args, capture, original, graph, sources, encoder)
    if args.command == "name-notes":
        return run_naming(args, setup, archive, graph, encoder, sources)
    if args.command == "remember":
        return _run_remember(args, setup, archive, graph, original, sources, encoder)
    if args.command == "decide":
        stored = decision_args(args)
        return _run_remember(stored, setup, archive, graph, original, sources, encoder)
    if args.command == "brief-ask":
        graph.ensure_schema()
        return run_brief_ask(args, graph, encoder, sources)
    if args.command == "merge-lessons":
        graph.ensure_schema()
        return run_merge_lessons(args, (setup, archive), graph, encoder, sources)
    if args.command == "reword-lesson":
        return run_reword(args, graph, encoder)
    if args.command == "retire-lesson":
        return run_retire(args, graph, encoder)
    if args.command == "settle-lesson":
        return run_settle(args, graph, encoder)
    return None


def _reranker_for(
    setup: SetupConfig,
    archive: ArchiveSettings,
    policy: SearchServices,
    retrieval: RetrievalSettings,
) -> CPUReranker | None:
    """The reranker client, when retrieval enables reranking."""
    if not retrieval.rerank_enabled:
        return None
    token = keyring_secret(setup, archive, policy.reranker_keyring_entry, policy.token_field)
    return CPUReranker(
        LocalJSON(setup.services.reranker, policy, token, policy.rerank_timeout_seconds)
    )


def run_memory(args: argparse.Namespace) -> dict[str, Any]:
    """Open only the resources the selected operation needs; close every owned connection."""
    capture, preview = _local_preview(args)
    if preview is not None:
        return preview
    setup, archive = load_config(args.config), archive_settings(args.archive_config)
    policy = load_search_services(args.search_config)
    service = load_service(args.service_config)
    if args.command == "serve-reranker":
        return _serve_reranker(args, setup, archive, service, policy)
    memory = load_memory(args.memory_config)
    with ExitStack() as resources:
        graph = connect_graph(setup, archive, memory)
        resources.callback(graph.close)
        inspected = _graph_command(args, setup, archive, graph)
        if inspected is not None:
            return inspected
        mongo = connect(keyring_uri(setup, archive), archive, setup.services.archive)
        resources.callback(mongo.close)
        original = MongoArchive(mongo[archive.database], archive)
        windows = WindowStore(original, source_policy(args.source_config))
        display = SourceDisplay(windows, ClaudeSpeechReader(speech_policy(args.speech_config)))
        sources = SourceLookup(original, memory.max_items, memory.max_source_bytes, display)
        sourced = _source_command(args, setup, archive, graph, sources)
        if sourced is not None:
            return sourced
        token = keyring_secret(setup, archive, policy.encoder_keyring_entry, policy.token_field)
        encoder = CPUEncoder(
            LocalJSON(setup.services.encoder, policy, token, policy.timeout_seconds)
        )
        encoded = _encoder_command(
            args, (setup, archive), (graph, original, sources), encoder, capture
        )
        if encoded is not None:
            return encoded
        lessons = selected_lessons(args, setup, archive, graph, encoder, sources)
        if args.command == "build-lessons":
            return run_lessons(args, lessons, graph)
        retrieval = load_retrieval(args.retrieval_config)
        reranker = _reranker_for(setup, archive, policy, retrieval)
        cards = selected_builder(args, setup, archive, graph)
        engine = MemoryEngine(
            graph,
            sources,
            encoder,
            Retriever(graph, retrieval, reranker),
            cards,
            card_policy(args.cards_config),
            lessons,
            lesson_policy(args.lessons_config),
            image_policy(args.images_config),
        )
        tokens = _tokens(setup, archive, service) if args.command == "serve" else {}
        return _dispatch(args, engine, service, tokens)


def _graph_command(
    args: argparse.Namespace, setup: SetupConfig, archive: ArchiveSettings, graph: GraphStore
) -> dict[str, Any] | None:
    if args.command == "history":
        return {"checks": history(graph, args.instance, args.note)}
    if args.command == "lesson":
        return LessonReader(LessonGraph(graph), lesson_policy(args.lessons_config)).read(
            args.instance, args.lesson, historical=args.historical, cwd=args.cwd
        )
    if args.command == "unmerge":
        return MergeGraph(graph).unmerge(args.instance, args.note, args.reason)
    if args.command in CARD_COMMANDS:
        return run_cards(args, setup, archive, graph)
    if args.command == "lessons-stopped":
        return run_lessons_stopped(args, graph)
    if args.command == "subject-report":
        return run_subject_report(args)
    if args.command == "fit":
        return run_fit(args, graph)
    if args.command == "project":
        return run_project(args, graph)
    if args.command == "audit":
        return run_audit(args, graph)
    if args.command == "rating":
        return run_rating(args, graph)
    if args.command == "turn":
        return run_turn(args, graph)
    if args.command == "loop-check":
        return run_loop_check(args, graph)
    if args.command == "clean":
        graph.ensure_schema()
        return run_clean(args, graph, load_retrieval(args.retrieval_config).characters_per_token)
    return None


def _tokens(
    setup: SetupConfig, archive: ArchiveSettings, service: ServiceSettings
) -> dict[str, str]:
    if not service.access:
        raise SetupError("service access needs explicit instance/keyring selectors")
    return {
        entry.instance: keyring_secret(setup, archive, entry.entry, entry.field)
        for entry in service.access
    }


def _dispatch(
    args: argparse.Namespace, engine: MemoryEngine, service: ServiceSettings, tokens: dict[str, str]
) -> dict[str, Any]:
    if args.command == "search":
        facets: list[Facet] = []
        for value in args.facet:
            kind, separator, text = value.partition("=")
            if not separator or not kind or not text:
                raise SetupError("facet must be an explicit kind=value pair")
            facets.append(Facet(kind=kind, value=text))
        return engine.search(
            args.instance, args.question, tuple(facets), _past(args.at), page=args.page
        )
    if args.command == "reword":
        request = RewordRequest(
            note=args.note, text=args.text, reason=args.reason, by=args.by or args.instance
        )
        return engine.reword(args.instance, request)
    if args.command == "check":
        try:
            with args.file.open("rb") as stream:
                raw = stream.read(service.max_request_bytes + 1)
            if len(raw) > service.max_request_bytes:
                raise SetupError("correction file exceeds configured request bound")
            correction = Correction.model_validate_json(raw)
        except (OSError, ValidationError) as exc:
            raise SetupError(
                f"correction file cannot be read/validated ({type(exc).__name__})"
            ) from exc
        result = engine.check(args.instance, correction)
        if args.state_dir is not None and result.get("applied"):
            review_pace.record_verdict(args.state_dir, str(result["note"]))
        return result
    app = create_memory_app(engine, service, tokens, _condition_check(args))
    uvicorn.run(app, host=service.bind.host, port=service.bind.port, access_log=False)
    return {"status": "success", "service": "memory-stopped"}


def _past(value: str | None) -> datetime | None:
    """A past moment for ``search --at``; its offset is required, so
    the moment is never read in an unstated zone."""
    if value is None:
        return None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError as exc:
        raise SetupError("--at must be an ISO time") from exc
    if moment.tzinfo is None:
        raise SetupError("--at needs its offset, e.g. 2026-11-01T09:00+01:00")
    return moment


def _condition_check(args: argparse.Namespace) -> ConditionCheck | None:
    """The advice route's condition check, when a judge deployment is named; else none."""
    path = getattr(args, "condition_judge_config", None)
    if path is None:
        return None
    policy = condition_policy()
    deployment = judge_deployment(
        path, policy.max_prompt_bytes, "condition judge deployment is invalid"
    )
    return condition_check(deployment, policy)


def _store(
    args: argparse.Namespace,
    archive: MongoArchive,
    graph: GraphStore,
    sources: SourceLookup,
    encoder: CPUEncoder,
) -> dict[str, Any]:
    notes, speech = notes_policy(args.notes_config), speech_policy(args.speech_config)
    snapshot = ClaudeAdapter(archive.settings).read(
        args.file, args.instance, args.session, closed=args.closed
    )
    archive.verify(list({record.identity: record for record in snapshot.records}.values()))
    prepared = prepare(snapshot)
    if not prepared.windows:
        raise SetupError("no closed stretches to store; an open tail is not a completed input")
    extraction = ExtractionStore(
        archive.database, extraction_config(getattr(args, "extraction_config", None)), notes, speech
    )
    hook_state = getattr(args, "hook_state_dir", None)
    echo = NoteEcho(archive, hook_state) if hook_state is not None else None
    loader = MemoryLoader(graph, sources, extraction, encoder, _merger(args, graph, echo))
    reader = ClaudeSpeechReader(speech)
    results: list[dict[str, int]] = []
    for window in prepared.windows:
        rows = reader.read(window).rows
        parts = chunks(rows, bindings(rows, notes), notes)
        results.append(loader.window(window, parts, args.run))
    return {"mode": "apply", "windows": results}


def _web_store(
    args: argparse.Namespace, archive: MongoArchive, graph: GraphStore, encoder: CPUEncoder
) -> dict[str, Any]:
    """Store up to ``--limit`` facts files; the merge judge runs when the merge is enabled."""
    merger = _merger(args, graph)
    web = WebRepeatMerger(graph, merger.policy, merger.judge) if merger else None
    storer = WebStorer(
        WebServices(graph, archive, encoder, web), web_store_policy(), args.instance, args.facts_dir
    )
    return storer.run(args.limit)


def _merger(
    args: argparse.Namespace, graph: GraphStore, echo: NoteEcho | None = None
) -> RepeatMerger | None:
    policy = merge_policy(args.merge_config)
    if not policy.enabled:
        return None
    if args.merge_model_file is None and runs_locally("merge"):
        raise SetupError("enabled repeat merge requires --merge-model-file")
    setup, archive = load_config(args.config), archive_settings(args.archive_config)
    config = extraction_config(args.extraction_config)
    provider = local_model(setup, archive, config, args.merge_model_file, "merge")
    return RepeatMerger(graph, policy, MergeJudge(provider, policy), echo)
