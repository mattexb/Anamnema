"""Explicit naming command over the common graph, source and model workflow."""

import argparse
import hashlib
from pathlib import Path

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
from anamnema.setup_config import SetupConfig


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


def naming_builder(
    args: argparse.Namespace,
    config: tuple[SetupConfig, ArchiveSettings],
    reach: tuple[GraphStore, CPUEncoder, SourceLookup],
    model: Path | None,
) -> NamingBuilder | None:
    """The naming builder on ``model``, or None when naming runs on the installed local model
    and no model file was given."""
    if model is None and runs_locally("naming"):
        return None
    setup, archive = config
    graph, encoder, sources = reach
    policy = naming_policy(getattr(args, "naming_config", None))
    provider = local_model(
        setup,
        archive,
        extraction_config(getattr(args, "extraction_config", None)),
        model,
        "naming",
    )
    return NamingBuilder(graph, NamingWriter(provider, policy), encoder, sources)


def sample_ids(ids: list[str], size: int, seed: int) -> list[str]:
    """A seeded draw, so the same seed draws the same notes again.

    Each id is ranked by the SHA-256 of the seed and the id, and the first ``size`` are taken: the
    same seed draws the same notes on any Python version, and no random generator is involved.
    The draw picks which notes to look at, never anything secret."""
    ranked = sorted(ids, key=lambda note: hashlib.sha256(f"{seed}:{note}".encode()).hexdigest())
    return sorted(ranked[:size])


def pending_ids(builder: NamingBuilder, instance: str, draw: tuple[int | None, int]) -> list[str]:
    """One bounded pending batch, or a seeded random draw (``draw``: sample size and seed) from
    every pending note; the request model keeps the sample positive."""
    sample, seed = draw
    batch = builder.writer.policy.batch
    if sample is None:
        return [note["id"] for note in builder.graph.pending(instance, batch)]
    every = builder.graph.pending(instance, builder.graph.store.settings.max_items)
    return sample_ids([note["id"] for note in every], sample, seed)[:batch]
