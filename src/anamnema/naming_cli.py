"""Explicit naming command over the common graph, source and model workflow."""

import argparse
import hashlib
from pathlib import Path
from typing import Any

from anamnema.extraction_config import extraction_config
from anamnema.graph_store import GraphStore
from anamnema.ingest_config import ArchiveSettings
from anamnema.local_model import local_model
from anamnema.memory_sources import SourceLookup
from anamnema.model_choice import runs_locally
from anamnema.naming_builder import NamingBuilder
from anamnema.naming_policy import naming_policy
from anamnema.naming_writer import NamingWriter
from anamnema.search_services import CPUEncoder
from anamnema.setup_config import SetupConfig, SetupError


def add_naming_arguments(parser: argparse.ArgumentParser) -> None:
    """No implicit all-store model run: select explicit notes or a bounded pending batch."""
    selected = parser.add_mutually_exclusive_group(required=True)
    selected.add_argument("--note", action="append", help="owned note id; repeat as needed")
    selected.add_argument("--pending", action="store_true", help="one bounded pending batch")
    parser.add_argument(
        "--sample", type=int, help="with --pending: a random draw of this many pending notes"
    )
    parser.add_argument("--seed", type=int, default=0, help="seed of the --sample draw")
    parser.add_argument("--model-file", type=Path, help="explicit local model file")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--dry-run", action="store_true")


def run_naming(
    args: argparse.Namespace,
    setup: SetupConfig,
    archive: ArchiveSettings,
    graph: GraphStore,
    encoder: CPUEncoder,
    sources: SourceLookup,
) -> dict[str, Any]:
    """Only apply reaches here; use the exact same guarded builder as local batch jobs."""
    if args.model_file is None and runs_locally("naming"):
        raise SetupError("naming apply requires --model-file")
    policy = naming_policy(args.naming_config)
    provider = local_model(
        setup,
        archive,
        extraction_config(getattr(args, "extraction_config", None)),
        args.model_file,
        "naming",
    )
    builder = NamingBuilder(graph, NamingWriter(provider, policy), encoder, sources)
    graph.ensure_schema()
    seeded = builder.graph.seed(args.instance)
    selected = tuple(args.note or _pending(builder, args, policy.batch))
    return {**builder.build(args.instance, selected), "seeded": seeded}


def sample_ids(ids: list[str], size: int, seed: int) -> list[str]:
    """A seeded draw, so the same seed draws the same notes again.

    Each id is ranked by the SHA-256 of the seed and the id, and the first ``size`` are taken: the
    same seed draws the same notes on any Python version, and no random generator is involved.
    The draw picks which notes to look at, never anything secret."""
    ranked = sorted(ids, key=lambda note: hashlib.sha256(f"{seed}:{note}".encode()).hexdigest())
    return sorted(ranked[:size])


def _pending(builder: NamingBuilder, args: argparse.Namespace, batch: int) -> list[str]:
    """One bounded pending batch, or a seeded random draw from every pending note."""
    if args.sample is None:
        return [note["id"] for note in builder.graph.pending(args.instance, batch)]
    if args.sample <= 0:
        raise SetupError("--sample must be positive")
    every = builder.graph.pending(args.instance, builder.graph.store.settings.max_items)
    return sample_ids([note["id"] for note in every], args.sample, args.seed)[:batch]
