"""Explicit lesson generation selection and source-independent historical inspection."""

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from anamnema.concepts import load_vocabulary
from anamnema.extraction_config import extraction_config
from anamnema.graph_store import GraphStore
from anamnema.ingest_config import ArchiveSettings
from anamnema.lesson_builder import LessonBuilder
from anamnema.lesson_graph import LessonGraph
from anamnema.lesson_merge import Merger, lesson_merge_policy, merge_born
from anamnema.lesson_merge_cli import merge_services
from anamnema.lesson_models import LessonRoute
from anamnema.lesson_policy import LessonPolicy, lesson_policy
from anamnema.lesson_read import LessonReader
from anamnema.lesson_writer import LessonWriter
from anamnema.local_model import local_model
from anamnema.memory_sources import SourceLookup
from anamnema.model_choice import runs_locally
from anamnema.model_provider import Provider
from anamnema.search_services import CPUEncoder
from anamnema.setup_config import SetupConfig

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
    provider: Provider,
    reach: tuple[GraphStore, CPUEncoder, SourceLookup],
) -> Callable[[str, dict[str, int]], dict[str, Any]]:
    """The merge of the lessons a build just made with their twins.

    The judge is the lesson model already loaded for the build; ``--lesson-merge-config`` sets
    its policy as it does for ``merge-lessons``.
    """
    merging = lesson_merge_policy(getattr(args, "lesson_merge_config", None))
    merger = Merger(provider, merging, load_vocabulary())

    def birth(instance: str, born: dict[str, int]) -> dict[str, Any]:
        return merge_born(merge_services(reach, merger, instance), instance, born)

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
    if model is None and runs_locally("lessons"):
        return None
    provider = local_model(
        setup,
        archive,
        extraction_config(getattr(args, "extraction_config", None)),
        model,
        "lessons",
    )
    speech = sources.display.reader.policy if sources.display else None
    policy = lesson_policy(args.lessons_config)
    writer = LessonWriter(provider, policy, speech)
    birth = (
        _birth_merge(args, provider, (graph, encoder, sources)) if policy.merge_at_birth else None
    )
    return LessonBuilder(LessonGraph(graph), writer, encoder, sources, birth)


def lessons_stopped(graph: GraphStore, instance: str, policy: LessonPolicy) -> dict[str, Any]:
    """Every owned lesson with a counterexample, its vote, and which ones stopped coming . A lesson
    whose rebuild is pending is read as stored, so its vote is still shown."""
    rows = graph.read(
        f"MATCH (l:{graph.settings.lesson_label} {{instance:$instance}}) "
        "WHERE size(coalesce(l.against, [])) > 0 RETURN l.lesson_id AS id ORDER BY id",
        instance=instance,
    )
    reader = LessonReader(LessonGraph(graph), policy)
    lessons = [reader.read(instance, str(row["id"]), historical=True) for row in rows]
    shown = [
        {"id": lesson["lesson_id"], "statement": lesson.get("statement"), **lesson["vote"]}
        for lesson in lessons
    ]
    return {
        "voted": len(shown),
        "stopped": sum(bool(r["stopped"]) for r in shown),
        "lessons": shown,
    }
