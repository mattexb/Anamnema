"""One command family over the shared memory core; setup remains separately gated."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Protocol

import uvicorn

from anamnema.archive_access import connect, keyring_secret, keyring_uri
from anamnema.archive_mongo import MongoArchive
from anamnema.brief_ask_cli import (
    add_brief_ask_arguments,
    run_brief_ask,
    run_subject_report,
)
from anamnema.briefing_cli import (
    add_brief_arguments,
    brief_request,
    briefing_builder,
)
from anamnema.capture_cli import (
    CaptureInput,
    add_capture_arguments,
    card_grower,
    prepare_capture,
)
from anamnema.card_cli import CARD_COMMANDS, add_card_arguments, selected_builder
from anamnema.card_policy import card_policy
from anamnema.clean_cli import add_clean_arguments, clean_services
from anamnema.concept_cli import add_concept_arguments
from anamnema.concept_link_cli import (
    add_link_concepts_arguments,
    concept_linker_for,
)
from anamnema.condition_judge import ConditionCheck, condition_check, condition_policy
from anamnema.decide_cli import add_decide_arguments
from anamnema.entity_link_policy import entity_link_policy
from anamnema.entity_link_writer import EntityLinkWriter
from anamnema.extraction_config import extraction_config
from anamnema.fit_cli import add_fit_arguments, add_rating_arguments
from anamnema.graph_store import GraphStore, connect_graph
from anamnema.identity_store import add_identity_arguments
from anamnema.image_cli import add_image_arguments
from anamnema.image_policy import image_policy
from anamnema.ingest_config import ArchiveSettings, archive_settings
from anamnema.installed import needs
from anamnema.judge_config import judge_deployment
from anamnema.lesson_cli import (
    LESSON_COMMANDS,
    add_lesson_arguments,
    selected_lessons,
)
from anamnema.lesson_merge_cli import (
    add_merge_lessons_arguments,
    lesson_merger,
)
from anamnema.lesson_policy import lesson_policy
from anamnema.local_model import local_model
from anamnema.loop_cli import add_loop_arguments
from anamnema.manual_memory import MANUAL_KINDS
from anamnema.marked_capture import capture_policy
from anamnema.memory_audit import add_audit_arguments
from anamnema.memory_config import load_memory
from anamnema.memory_engine import MemoryEngine
from anamnema.memory_service import create_memory_app
from anamnema.memory_sources import SourceLookup
from anamnema.merge_judge import MergeJudge
from anamnema.merge_policy import merge_policy
from anamnema.model_choice import runs_locally
from anamnema.naming_cli import add_naming_arguments, naming_builder
from anamnema.notes_policy import notes_policy
from anamnema.onnx_ranker import ONNXRanker, load_onnx
from anamnema.processing import prepare
from anamnema.project_cli import add_project_arguments
from anamnema.remote_cli import client_for, run_remote, through_service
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
from anamnema.transcript_jobs import TranscriptPolicies, checked_policies
from anamnema.turn_cli import add_turn_arguments
from anamnema.web_store import web_store_policy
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
        # The judge and policies a cleanup pass applies with, as ``clean`` takes them.
        command.add_argument("--merge-config", type=Path)
        command.add_argument("--merge-model-file", type=Path)
        command.add_argument("--clean-config", type=Path)
        command.add_argument("--naming-model-file", type=Path)
        command.add_argument("--concept-links-model-file", type=Path)
        command.add_argument("--entity-links-model-file", type=Path)
        command.add_argument("--lesson-merge-model-file", type=Path)
        command.add_argument("--briefing-judge-config", type=Path)
        command.add_argument("--growth-judge-config", type=Path)
        command.add_argument("--notes-config", type=Path)
        command.add_argument("--capture-config", type=Path)
        command.add_argument("--web-store-config", type=Path)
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


# The commands whose writes run once per request id; ``--request-id`` looks one up.
REQUEST_ID_COMMANDS = (
    "unmerge",
    "reword",
    "remember",
    "decide",
    "fit",
    "project",
    "reword-lesson",
    "retire-lesson",
    "settle-lesson",
    "lesson-rules",
    "lesson-against",
    "identity",
    "clean",
    "audit",
    "image",
    "entities",
    "card",
    "build-cards",
    "build-lessons",
    "name-notes",
    "link-concepts",
    "merge-lessons",
    "brief",
)


def _add_note_arguments(name: str, command: argparse.ArgumentParser) -> None:
    """The note a command points at, and what it does with it."""
    if name in ("source", "history", "unmerge", "reword"):
        command.add_argument("--note", required=True)
    if name in ("unmerge", "reword"):
        command.add_argument("--reason", required=True)
    if name in REQUEST_ID_COMMANDS:
        command.add_argument(
            "--request-id",
            help=f"look up the outcome of a {name} whose answer was lost; it is never sent again",
        )
    if name in (
        "remember",
        "decide",
        "audit",
        "build-cards",
        "build-lessons",
        "clean",
        "name-notes",
        "link-concepts",
        "merge-lessons",
        "brief",
        "image",
    ):
        command.add_argument(
            "--finish",
            action="store_true",
            help="with --request-id: finish a request the service accepted and has not stored",
        )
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
    command.add_argument(
        "--finish",
        action="store_true",
        help="look up every file sent before, finish the accepted ones and send the rest",
    )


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
    command.add_argument(
        "--finish",
        action="store_true",
        help="with --apply: look up every part sent before, finish the accepted ones and send "
        "the rest",
    )
    command.add_argument(
        "--journal-dir",
        type=Path,
        help="where this machine keeps its submission journal (default: the user state folder)",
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
    if args.materialize:
        return None  # a stored briefing is fetched from the service, never previewed
    request = brief_request(args)
    if args.apply:  # without --judge-config it goes to the memory service's judge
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
    _, preview = _local_preview(args)
    if preview is not None:
        return preview
    if through_service(args):
        # A typed command reaches the memory only through the service; it opens no store.
        return run_remote(args)
    if args.command == "subject-report":
        # Counted from the session's own subject log; no store is opened.
        return run_subject_report(args)
    if args.command == "brief-ask":
        # Resolved and composed on the service; the session's files stay here.
        return run_brief_ask(args, client_for(args))
    if args.command not in ("serve", "serve-reranker"):
        # Only the service opens the stores; a command with no road to it is refused here.
        raise SetupError(f"{args.command} has no road to the memory here; nothing was opened")
    setup, archive = load_config(args.config), archive_settings(args.archive_config)
    policy = load_search_services(args.search_config)
    service = load_service(args.service_config)
    if args.command == "serve-reranker":
        return _serve_reranker(args, setup, archive, service, policy)
    memory = load_memory(args.memory_config)
    with ExitStack() as resources:
        graph = connect_graph(setup, archive, memory)
        resources.callback(graph.close)
        # The receipts' unique constraint must exist before any typed write is accepted.
        graph.ensure_schema()
        mongo = connect(keyring_uri(setup, archive), archive, setup.services.archive)
        resources.callback(mongo.close)
        original = MongoArchive(mongo[archive.database], archive)
        windows = WindowStore(original, source_policy(args.source_config))
        display = SourceDisplay(windows, ClaudeSpeechReader(speech_policy(args.speech_config)))
        sources = SourceLookup(original, memory.max_items, memory.max_source_bytes, display)
        token = keyring_secret(setup, archive, policy.encoder_keyring_entry, policy.token_field)
        encoder = CPUEncoder(
            LocalJSON(setup.services.encoder, policy, token, policy.timeout_seconds)
        )
        lessons = selected_lessons(args, setup, archive, graph, encoder, sources)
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
            clean_services(args, setup, archive),
            naming_builder(
                args, (setup, archive), (graph, encoder, sources), args.naming_model_file
            ),
            concept_linker_for(args, setup, archive, args.concept_links_model_file),
            EntityLinkWriter(
                local_model(
                    setup,
                    archive,
                    extraction_config(getattr(args, "extraction_config", None)),
                    args.entity_links_model_file,
                    "entity-links",
                ),
                entity_link_policy(getattr(args, "entity_config", None)),
                speech_policy(getattr(args, "speech_config", None)),
            )
            if not (args.entity_links_model_file is None and runs_locally("entity-links"))
            else None,
            lesson_merger(args, setup, archive, args.lesson_merge_model_file),
            briefing_builder(args, (graph, sources), args.briefing_judge_config, None),
            card_grower(args, args.growth_judge_config),
            checked_policies(
                TranscriptPolicies(
                    capture_policy(args.capture_config),
                    speech_policy(args.speech_config),
                    notes_policy(args.notes_config),
                    extraction_config(args.extraction_config),
                    source_policy(args.source_config),
                    web_store_policy(args.web_store_config),
                ),
                archive,
            ),
            _merger(args, graph),
        )
        tokens = _tokens(setup, archive, service)
        speech = speech_policy(args.speech_config)
        app = create_memory_app(engine, service, tokens, _condition_check(args), speech)
        uvicorn.run(app, host=service.bind.host, port=service.bind.port, access_log=False)
        return {"status": "success", "service": "memory-stopped"}


def _tokens(
    setup: SetupConfig, archive: ArchiveSettings, service: ServiceSettings
) -> dict[str, str]:
    if not service.access:
        raise SetupError("service access needs explicit instance/keyring selectors")
    return {
        entry.instance: keyring_secret(setup, archive, entry.entry, entry.field)
        for entry in service.access
    }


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


def _merger(args: argparse.Namespace, graph: GraphStore) -> RepeatMerger | None:
    policy = merge_policy(args.merge_config)
    if not policy.enabled:
        return None
    if args.merge_model_file is None and runs_locally("merge"):
        raise SetupError("enabled repeat merge requires --merge-model-file")
    setup, archive = load_config(args.config), archive_settings(args.archive_config)
    config = extraction_config(args.extraction_config)
    provider = local_model(setup, archive, config, args.merge_model_file, "merge")
    return RepeatMerger(graph, policy, MergeJudge(provider, policy))
