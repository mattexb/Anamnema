"""Graph store refusals: a failed write, a wrong index width, bad batches, a closed Bolt port."""

import json
import socket
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest
from neo4j import ManagedTransaction
from test_graph import check, note

from anamnema.graph_corrections import correct
from anamnema.graph_store import GraphStore, MemoryConflict, connect_graph
from anamnema.ingest_config import archive_settings
from anamnema.memory_config import load_memory
from anamnema.memory_models import Outcome
from anamnema.setup_config import SetupConfig, SetupError, load_config


def test_a_write_the_driver_cannot_finish_is_a_resumable_setup_error(graph: Any) -> None:
    def broken(tx: ManagedTransaction) -> None:
        raise OSError("synthetic network loss")

    with pytest.raises(SetupError, match=r"graph write failed \(OSError\); safe to resume"):
        graph.write(broken)


def test_an_index_of_another_width_is_a_conflict_not_a_migration(graph: Any) -> None:
    wider = GraphStore(graph.driver, graph.settings.model_copy(update={"dimensions": 8}))
    with pytest.raises(MemoryConflict, match="different dimensions"):
        wider.ensure_schema()


def test_a_batch_without_an_owner_or_over_the_bound_is_refused(graph: Any) -> None:
    owner = "bounds-" + uuid.uuid4().hex
    ownerless_note = note(owner)
    with pytest.raises(SetupError, match="empty instance or graph batch exceeds"):
        graph.put("", (ownerless_note,))
    small = GraphStore(graph.driver, graph.settings.model_copy(update={"max_items": 1}))
    first_note = note(owner, "one")
    second_note = note(owner, "two")
    with pytest.raises(SetupError, match="empty instance or graph batch exceeds"):
        small.put(owner, (first_note, second_note))


def test_note_text_over_the_graph_limit_is_refused(graph: Any) -> None:
    owner = "long-" + uuid.uuid4().hex
    short = GraphStore(graph.driver, graph.settings.model_copy(update={"max_note_characters": 10}))
    long_note = note(owner)
    with pytest.raises(SetupError, match="note text exceeds configured graph limit"):
        short.put(owner, (long_note,))


def test_a_deleted_note_id_cannot_come_back_with_other_words(graph: Any) -> None:
    owner = "deleted-" + uuid.uuid4().hex
    graph.put(owner, (note(owner),))
    assert correct(graph, owner, check(outcome=Outcome.WRONG, delete=True))
    reworded_note = note(owner, text="Retention is thirty days.")
    with pytest.raises(MemoryConflict, match="deleted note id has different insertion content"):
        graph.put(owner, (reworded_note,))


def test_a_bolt_port_nobody_listens_on_is_a_setup_error(tmp_path: Path) -> None:
    keyring = tmp_path / "fixture-keyring"
    keyring.write_text(
        f"#!{sys.executable}\nimport sys\nsys.stdout.write('fixture')\n", encoding="utf-8"
    )
    keyring.chmod(0o700)
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    values = load_config().model_dump(mode="json")
    values["services"]["graph"]["port"] = port
    values["keyring"]["executable"] = str(keyring)
    setup = SetupConfig.model_validate_json(json.dumps(values))
    memory = load_memory().model_copy(update={"timeout_seconds": 2})
    unreachable_settings = archive_settings()
    with pytest.raises(SetupError, match="graph connection failed"):
        connect_graph(setup, unreachable_settings, memory)
