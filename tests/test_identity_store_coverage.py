"""Identity entries: refused additions and drops, and a revision for an entity never updated."""

import uuid
from pathlib import Path
from typing import Any

import pytest
from test_identity import _args, run_identity

from anamnema.card_graph import CardGraph
from anamnema.card_policy import card_policy
from anamnema.graph_store import MemoryDenied, query
from anamnema.identity_boot import read_boot
from anamnema.identity_store import IdentityStore
from anamnema.setup_config import SetupError


def _owner(graph: Any) -> str:
    owner = "identity-" + uuid.uuid4().hex
    CardGraph(graph, card_policy()).create(owner, "Assistant", "person", "fixture")
    return owner


def test_an_entry_needs_text_within_the_note_bound(graph: Any) -> None:
    owner = _owner(graph)
    store = IdentityStore(graph)
    for text in ("", "   \n"):
        with pytest.raises(SetupError, match="needs its text, within the note bound"):
            store.add(owner, "Assistant", text)
    with pytest.raises(SetupError, match="needs its text, within the note bound"):
        store.add(owner, "Assistant", "x" * (graph.settings.max_note_characters + 1))
    assert store.critical(owner)["rows"] == []


def test_a_drop_needs_a_reason_and_a_live_entry(graph: Any) -> None:
    owner = _owner(graph)
    store = IdentityStore(graph)
    entry = store.add(owner, "Assistant", "I check first.")
    with pytest.raises(SetupError, match="needs a reason"):
        store.drop(owner, entry, "  ")
    with pytest.raises(MemoryDenied, match="no live identity entry"):
        store.drop(owner, "not-an-entry", "wrong id")
    store.drop(owner, entry, "no longer true")
    with pytest.raises(MemoryDenied, match="no live identity entry"):
        store.drop(owner, entry, "dropped twice")
    assert store.critical(owner)["rows"] == []


def test_the_command_names_what_it_needs_for_an_add_and_a_drop(graph: Any, tmp_path: Path) -> None:
    owner = _owner(graph)
    path = tmp_path / "critical.jsonl"
    for given in ({"entity": "Assistant"}, {"text": "I check first."}):
        args = _args(path, "add", instance=owner, **given)
        with pytest.raises(SetupError, match="identity add needs --entity and --text"):
            run_identity(args, graph)
    for given in ({"entry": "abc"}, {"reason": "why"}):
        drop_args = _args(path, "drop", instance=owner, **given)
        with pytest.raises(SetupError, match="identity drop needs --id and --reason"):
            run_identity(drop_args, graph)
    assert not path.exists()


def test_the_revision_of_an_entity_that_was_never_updated_is_its_entrys_own(
    graph: Any, tmp_path: Path
) -> None:
    owner = _owner(graph)
    store = IdentityStore(graph)
    entry = store.add(owner, "Assistant", "I check first.")
    graph.write(
        lambda tx: query(
            tx,
            f"MATCH (e:{graph.settings.entity_label} {{id: $key}}) REMOVE e.updated_at",
            key=CardGraph.key(owner, "Assistant"),
        )
    )
    critical = store.critical(owner)
    assert [row["uuid"] for row in critical["rows"]] == [entry]
    assert critical["revision"]
    path = tmp_path / "critical.jsonl"
    written = run_identity(_args(path, "export", instance=owner), graph)
    assert written["boot_file"]["written"]
    assert [r["uuid"] for r in read_boot(path)[1]] == [entry]
