"""Card and entity commands: argument combinations that must be refused before any write."""

import argparse
import uuid
from typing import Any

import pytest

from anamnema.card_cli import add_card_arguments, run_cards
from anamnema.graph_store import MemoryDenied
from anamnema.ingest_config import archive_settings
from anamnema.setup_config import SetupError, load_config


def arguments(command: str, *words: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_card_arguments(command, parser)
    parser.add_argument("--instance", default="cli-" + uuid.uuid4().hex)
    parser.add_argument("--cards-config", default=None)
    found = parser.parse_args(list(words))
    found.command = command
    return found


def run(graph: Any, command: str, *words: str) -> dict[str, Any]:
    return run_cards(arguments(command, *words), load_config(), archive_settings(), graph)


def test_open_questions_of_an_empty_assistant_are_listed(graph: Any) -> None:
    answer = run(graph, "entities", "--questions", "--limit", "5")
    assert isinstance(answer, dict)
    assert not any(answer.values())


def test_a_mutation_needs_a_reason_and_a_creation_needs_a_type(graph: Any) -> None:
    with pytest.raises(SetupError, match="requires --reason"):
        run(graph, "entities", "--create", "Office NAS", "--type", "machine")
    with pytest.raises(SetupError, match="requires --type"):
        run(graph, "entities", "--create", "Office NAS", "--reason", "Fixture")


def test_fields_that_do_not_belong_to_the_operation_are_refused(graph: Any) -> None:
    with pytest.raises(SetupError, match="incompatible fields"):
        run(graph, "entities", "--confirm", "Office NAS", "--reason", "Fixture", "--pin")


def test_settling_and_unlinking_name_the_entity_and_are_denied_for_unknown_ones(
    graph: Any,
) -> None:
    with pytest.raises(MemoryDenied):
        run(
            graph,
            "entities",
            "--settle",
            "note-one",
            "camaggi",
            "Office NAS",
            "--reason",
            "Fixture",
        )
    with pytest.raises(MemoryDenied):
        run(
            graph,
            "entities",
            "--unlink",
            "note-one",
            "--entity",
            "Office NAS",
            "--reason",
            "Fixture",
        )


def test_a_card_page_must_be_positive(graph: Any) -> None:
    with pytest.raises(SetupError, match="page must be positive"):
        run(graph, "card", "--entity", "Office NAS", "--page", "0")


def test_showing_an_entity_reads_without_preparing_the_schema(graph: Any) -> None:
    instance = "cli-" + uuid.uuid4().hex
    args = ("--instance", instance)
    run(
        graph,
        "entities",
        "--create",
        "Office NAS",
        "--type",
        "machine",
        "--reason",
        "Fixture",
        *args,
    )
    shown = run(graph, "entities", "--show", "Office NAS", *args)
    assert shown["entity"]["name"] == "Office NAS"
    assert shown["history"]
