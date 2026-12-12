"""``anamnema merge-lessons``: join lessons that are one lesson.

The judge is the assistant's own lesson model (``--lesson-model-file``); each
note comes with up to ``source_rows`` of its own source rows, the cited ones first. ``--dry-run``
judges and checks the same way and changes nothing.
"""

import argparse
from pathlib import Path
from typing import Any, cast

from anamnema.concepts import load_vocabulary
from anamnema.extraction_config import extraction_config
from anamnema.graph_store import GraphStore
from anamnema.ingest_config import ArchiveSettings
from anamnema.lesson_merge import Merger, MergeServices, lesson_merge_policy
from anamnema.local_model import local_model
from anamnema.memory_sources import SourceLookup
from anamnema.model_choice import runs_locally
from anamnema.search_services import CPUEncoder
from anamnema.setup_config import SetupConfig, SetupError


def add_merge_lessons_arguments(parser: argparse.ArgumentParser) -> None:
    """``anamnema merge-lessons [--limit N] [--group ID ID ...] [--dry-run]``."""
    parser.add_argument("--limit", type=int, help="judge at most this many groups")
    parser.add_argument(
        "--group",
        action="append",
        nargs="+",
        default=[],
        help="lesson ids judged as one group, instead of grouping by closeness (repeatable)",
    )
    parser.add_argument("--dry-run", action="store_true", help="judge and check, change nothing")
    parser.add_argument("--lesson-merge-config", type=Path)
    parser.add_argument("--lesson-model-file", type=Path)
    parser.add_argument("--extraction-config", type=Path)


def source_rows(
    sources: SourceLookup, store: GraphStore, instance: str, count: int, characters: int
) -> Any:
    """How a note's source rows are shown to the judge: the cited ones first, at most
    ``count``, each cut to ``characters``; a note whose source cannot be opened shows none."""

    def rows(note: str) -> list[str]:
        if count == 0:
            return []
        try:
            opened = sources.open_note(store, instance, note)
        except SetupError:
            return []
        listed = opened.get("rows")
        found = sorted(
            (cast(dict[str, Any], row) for row in listed if isinstance(row, dict))
            if isinstance(listed, list)
            else [],
            key=lambda row: not row.get("cited"),
        )
        return [
            f"{row.get('speaker')}: {' '.join(str(row.get('text') or '').split())}"[:characters]
            for row in found[:count]
        ]

    return rows


def merge_services(
    reach: tuple[GraphStore, CPUEncoder, SourceLookup],
    merger: Merger,
    instance: str,
) -> MergeServices:
    """What a lesson merge works with: the store, the encoder, the judge and the source rows."""
    store, encoder, sources = reach
    policy = merger.policy
    rows = source_rows(sources, store, instance, policy.source_rows, policy.row_characters)
    return MergeServices(store, encoder, merger, rows)


def lesson_merger(
    args: argparse.Namespace, setup: SetupConfig, archive: ArchiveSettings, model: Path | None
) -> Merger | None:
    """The lesson merge judge on ``model``, or None when lesson merging runs on the installed
    local model and no model file was given."""
    if model is None and runs_locally("lesson-merge"):
        return None
    provider = local_model(
        setup,
        archive,
        extraction_config(getattr(args, "extraction_config", None)),
        model,
        "lesson-merge",
    )
    policy = lesson_merge_policy(getattr(args, "lesson_merge_config", None))
    return Merger(provider, policy, load_vocabulary())
