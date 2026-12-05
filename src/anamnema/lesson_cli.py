"""Explicit lesson generation selection and source-independent historical inspection."""

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from pydantic import TypeAdapter, ValidationError

from anamnema.concepts import load_vocabulary
from anamnema.extraction_config import extraction_config
from anamnema.graph_store import GraphStore
from anamnema.ingest_config import ArchiveSettings
from anamnema.lesson_builder import LessonBuilder
from anamnema.lesson_graph import LessonGraph
from anamnema.lesson_merge import Merger, MergeServices, lesson_merge_policy, merge_born
from anamnema.lesson_merge_cli import source_rows
from anamnema.lesson_models import LessonRoute
from anamnema.lesson_operations import LessonRequest, lesson_operation
from anamnema.lesson_policy import lesson_policy
from anamnema.lesson_read import LessonReader
from anamnema.lesson_reword import retire_lesson, reword_routes, settle_lesson
from anamnema.lesson_roads import LessonRoads
from anamnema.lesson_writer import LessonWriter
from anamnema.llama_provider import LlamaProvider
from anamnema.local_model import local_model
from anamnema.memory_sources import SourceLookup
from anamnema.search_services import CPUEncoder
from anamnema.setup_config import SetupConfig, SetupError

ROUTES = TypeAdapter(tuple[LessonRoute, ...])
LESSON_COMMANDS = (
    "lesson",
    "build-lessons",
    "lesson-against",
    "reword-lesson",
    "retire-lesson",
    "settle-lesson",
    "lesson-rules",
)


def add_lesson_arguments(name: str, parser: argparse.ArgumentParser) -> None:
    """Separate current/historical reads from initial aggregation and explicit rebuilds."""
    if name == "lesson-rules":
        parser.add_argument("--lesson", required=True)
        parser.add_argument(
            "--rules-file",
            type=Path,
            required=True,
            help="JSON list of match rules: route, tools, programs, args_any, folder_has, "
            "file_suffix, background, proven_by; [] removes them",
        )
    elif name == "reword-lesson":
        parser.add_argument("--lesson", required=True)
        parser.add_argument(
            "--routes-file",
            type=Path,
            required=True,
            help="JSON list of {condition, correction, notes, exception}",
        )
        parser.add_argument("--reason", required=True, help="why the routes change")
    elif name == "retire-lesson":
        parser.add_argument("--lesson", required=True)
        parser.add_argument(
            "--reason", required=True, help="what made it wrong: the rule changed, a task done"
        )
    elif name == "settle-lesson":
        parser.add_argument("--lesson", required=True)
        parser.add_argument("--statement", help="the lesson reworded in the same new version")
        parser.add_argument("--reason", required=True, help="the owner's words that settle it")
    elif name == "lesson":
        parser.add_argument("--lesson", required=True)
        parser.add_argument("--historical", action="store_true")
        parser.add_argument("--cwd", help="activity scope for lesson admission")
    elif name == "lesson-against":
        for flag in ("lesson", "note", "condition", "reason"):
            parser.add_argument(f"--{flag}", required=True)
    else:
        parser.add_argument("--rejudge", action="store_true")
        choice = parser.add_mutually_exclusive_group(required=True)
        choice.add_argument("--note", dest="lesson_notes", action="append")
        choice.add_argument("--lesson", help="rebuild an existing lesson")


def _birth_merge(
    args: argparse.Namespace,
    provider: LlamaProvider,
    reach: tuple[GraphStore, CPUEncoder, SourceLookup],
) -> Callable[[str, dict[str, int]], dict[str, Any]]:
    """The merge of the lessons a build just made with their twins (KinTools task #201).

    The judge is the lesson model already loaded for the build; ``--lesson-merge-config`` sets
    its policy as it does for ``merge-lessons``.
    """
    graph, encoder, sources = reach
    merging = lesson_merge_policy(getattr(args, "lesson_merge_config", None))
    merger = Merger(provider, merging, load_vocabulary())

    def birth(instance: str, born: dict[str, int]) -> dict[str, Any]:
        rows = source_rows(sources, graph, instance, merging.source_rows, merging.row_characters)
        return merge_born(MergeServices(graph, encoder, merger, rows), instance, born)

    return birth


def selected_lessons(
    args: argparse.Namespace,
    setup: SetupConfig,
    archive: ArchiveSettings,
    graph: GraphStore,
    encoder: CPUEncoder,
    sources: SourceLookup,
) -> LessonBuilder | None:
    """A model file is explicit; no automatic private runner or service selection."""
    model = getattr(args, "lesson_model_file", None)
    if model is None:
        return None
    provider = local_model(setup, archive, extraction_config(args.extraction_config), model)
    speech = sources.display.reader.policy if sources.display else None
    policy = lesson_policy(args.lessons_config)
    writer = LessonWriter(provider, policy, speech)
    birth = (
        _birth_merge(args, provider, (graph, encoder, sources)) if policy.merge_at_birth else None
    )
    return LessonBuilder(LessonGraph(graph), writer, encoder, sources, birth)


def run_lessons(
    args: argparse.Namespace, builder: LessonBuilder | None, graph: GraphStore
) -> dict[str, Any]:
    """Route CLI mutations through the same typed operation as authenticated HTTP."""
    request = LessonRequest(
        operation="rebuild" if args.lesson else "build",
        lesson=args.lesson,
        notes=tuple(args.lesson_notes or ()),
        rejudge=args.rejudge,
    )
    graph.ensure_schema()
    return lesson_operation(LessonGraph(graph), builder, args.instance, request)


def place_notes(
    builder: LessonBuilder | None, graph: GraphStore, instance: str, notes: tuple[str, ...]
) -> dict[str, Any]:
    """Place hand-written advice notes in lessons at once (KinTools ``remember`` chain). A step
    that cannot run says so and leaves the notes to the finishing chain; it never undoes the
    note that was stored."""
    if builder is None:
        return {"notes": len(notes), "placed": False, "reason": "no lesson model given"}
    request = LessonRequest(operation="build", notes=notes)
    try:
        result = lesson_operation(LessonGraph(graph), builder, instance, request)
    except SetupError as exc:
        return {"notes": len(notes), "placed": False, "reason": str(exc)}
    return {
        "notes": len(notes),
        "placed": True,
        "lessons": len(result.get("lessons") or []),
        "unresolved": len(result.get("unresolved") or []),
    }


def run_reword(args: argparse.Namespace, graph: GraphStore, encoder: CPUEncoder) -> dict[str, Any]:
    """Reword one owned lesson's routes from a checked JSON file, as a new version."""
    try:
        raw = args.routes_file.read_text(encoding="utf-8")
        routes = ROUTES.validate_json(raw)
    except (OSError, UnicodeError, ValidationError) as exc:
        raise SetupError(f"routes file is invalid ({type(exc).__name__})") from exc
    graph.ensure_schema()
    return reword_routes(
        LessonGraph(graph), encoder, args.instance, args.lesson, routes, args.reason
    )


def run_retire(args: argparse.Namespace, graph: GraphStore, encoder: CPUEncoder) -> dict[str, Any]:
    """Retire one owned wrong lesson: never delivered again, its notes kept (task #197)."""
    graph.ensure_schema()
    return retire_lesson(LessonGraph(graph), encoder, args.instance, args.lesson, args.reason)


def run_settle(args: argparse.Namespace, graph: GraphStore, encoder: CPUEncoder) -> dict[str, Any]:
    """Settle one owned lesson's conflict by hand, optionally reworded (task #197)."""
    graph.ensure_schema()
    return settle_lesson(
        LessonGraph(graph), encoder, args.instance, args.lesson, args.reason, args.statement
    )


def run_rules(args: argparse.Namespace, graph: GraphStore) -> dict[str, Any]:
    """Set an owned lesson's match rules from a JSON file (KinTools M4 rules, by hand)."""
    try:
        raw = json.loads(args.rules_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SetupError(f"rules file is invalid ({type(exc).__name__})") from exc
    if not isinstance(raw, list):
        raise SetupError("rules file must hold a JSON list")
    graph.ensure_schema()
    rules = [cast(dict[str, Any], r) for r in cast(list[object], raw) if isinstance(r, dict)]
    if len(rules) != len(cast(list[object], raw)):
        raise SetupError("every match rule must be a JSON object")
    kept = LessonRoads(graph).set_rules(args.instance, args.lesson, rules)
    return {"lesson": args.lesson, "rules": kept}


def run_against(
    args: argparse.Namespace, graph: GraphStore, sources: SourceLookup
) -> dict[str, Any]:
    """Record one learner's bounded nomination and return its source-backed vote."""
    return lesson_operation(
        LessonGraph(graph),
        None,
        args.instance,
        LessonRequest(
            operation="against",
            lesson=args.lesson,
            note=args.note,
            condition=args.condition,
            reason=args.reason,
        ),
        lesson_policy(args.lessons_config),
        sources,
    )


def run_lessons_stopped(args: argparse.Namespace, graph: GraphStore) -> dict[str, Any]:
    """Every owned lesson with a counterexample, its vote, and which ones stopped coming
    (KinTools ``lessons-stopped``, 7b8d1c9, alignment feature 11). A lesson whose rebuild is
    pending is read as stored, so its vote is still shown."""
    rows = graph.read(
        f"MATCH (l:{graph.settings.lesson_label} {{instance:$instance}}) "
        "WHERE size(coalesce(l.against, [])) > 0 RETURN l.lesson_id AS id ORDER BY id",
        instance=args.instance,
    )
    reader = LessonReader(LessonGraph(graph), lesson_policy(args.lessons_config))
    lessons = [reader.read(args.instance, str(row["id"]), historical=True) for row in rows]
    shown = [
        {"id": lesson["lesson_id"], "statement": lesson.get("statement"), **lesson["vote"]}
        for lesson in lessons
    ]
    return {
        "voted": len(shown),
        "stopped": sum(bool(r["stopped"]) for r in shown),
        "lessons": shown,
    }
