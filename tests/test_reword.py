"""A note reworded (KinTools task #191): new words, same facts, the old words kept, no check."""

import json
from typing import Any

import pytest
from neo4j import ManagedTransaction
from test_memory_workflow import memory_workflow as memory_workflow

from anamnema.graph_corrections import history
from anamnema.graph_reword import reword
from anamnema.graph_store import query
from anamnema.memory_engine import MemoryEngine
from anamnema.memory_models import RewordRequest
from anamnema.setup_config import SetupError

NEW = "Aura keeps the boiling point of water at sea level in mind: 100 C."
REASON = "memory voice: one voice, the assistant named"


def unpack(workflow: tuple[object, ...]) -> tuple[str, MemoryEngine]:
    """The fixture's assistant instance and engine, typed."""
    instance, _, engine = workflow[:3]
    assert isinstance(instance, str)
    assert isinstance(engine, MemoryEngine)
    return instance, engine


def first_note(engine: MemoryEngine, instance: str) -> str:
    rows = engine.store.read(
        f"MATCH (n:{engine.store.settings.note_label} {{instance:$owner}}) RETURN n.note_id AS id",
        owner=instance,
    )
    return str(rows[0]["id"])


def request(note: str, text: str = NEW) -> RewordRequest:
    return RewordRequest(note=note, text=text, reason=REASON, by="aura")


def test_a_reword_changes_the_words_keeps_the_old_and_records_no_check(
    memory_workflow: tuple[object, ...],
) -> None:
    instance, engine = unpack(memory_workflow)
    note = first_note(engine, instance)
    before = engine.store.note(instance, note)
    result = engine.reword(instance, request(note, text=f"  {NEW}\n"))
    assert result == {"note": note, "reworded": True, "text": NEW, "was": before["text"]}
    after = engine.store.note(instance, note)
    assert after["text"] == NEW
    entries: list[dict[str, Any]] = [json.loads(entry) for entry in after["text_history"]]
    assert [(e["text"], e["by"], e["reason"]) for e in entries] == [
        (before["text"], "aura", REASON)
    ]
    for kept in ("status", "trust_positive", "trust_negative", "subject", "source_ids"):
        assert after.get(kept) == before.get(kept)
    assert history(engine.store, instance, note) == []
    unchanged = request(note)
    with pytest.raises(SetupError, match="already reads that way"):
        engine.reword(instance, unchanged)


def test_a_web_note_or_another_assistants_note_is_not_reworded(
    memory_workflow: tuple[object, ...],
) -> None:
    instance, engine = unpack(memory_workflow)
    note = first_note(engine, instance)
    other, asked = instance + "-other", request(note)
    with pytest.raises(Exception, match="absent or belongs to another assistant"):
        engine.reword(other, asked)
    label = engine.store.settings.note_label

    def make_web(tx: ManagedTransaction) -> list[dict[str, Any]]:
        return query(
            tx,
            f"MATCH (n:{label} {{instance:$owner, note_id:$note}}) SET n.kind='web'",
            owner=instance,
            note=note,
        )

    engine.store.write(make_web)
    with pytest.raises(SetupError, match="web note"):
        engine.reword(instance, asked)


def test_a_note_changed_meanwhile_or_too_long_is_not_reworded(
    memory_workflow: tuple[object, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    instance, engine = unpack(memory_workflow)
    note = first_note(engine, instance)
    stored = engine.store.note(instance, note)
    real_note = engine.store.note

    def read_earlier(owner: str, identity: str) -> dict[str, Any]:
        # The note as read before another writer changed it.
        found = real_note(owner, identity)
        return {**found, "text": "words another writer has since replaced"}

    monkeypatch.setattr(engine.store, "note", read_earlier)
    asked = request(note)
    with pytest.raises(SetupError, match="changed while it was reworded"):
        engine.reword(instance, asked)
    monkeypatch.undo()
    assert engine.store.note(instance, note)["text"] == stored["text"]
    limit = engine.store.settings.max_note_characters
    rewritten = engine.encoder.embed_note("long")
    too_long, before = request(note, text="x" * (limit + 1)), stored["text"]
    with pytest.raises(SetupError, match="exceeds configured graph limit"):
        reword(engine.store, instance, too_long, before, rewritten)
