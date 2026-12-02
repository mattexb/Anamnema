"""A note reworded (KinTools task #191): new words, same facts, the old words kept, no check."""

import json

import pytest
from test_memory_workflow import memory_workflow as memory_workflow

from anamnema.graph_corrections import history
from anamnema.graph_reword import reword
from anamnema.graph_store import query
from anamnema.memory_models import RewordRequest
from anamnema.setup_config import SetupError

NEW = "Aura keeps the boiling point of water at sea level in mind: 100 C."
REASON = "memory voice: one voice, the assistant named"


def first_note(engine, instance):
    rows = engine.store.read(
        f"MATCH (n:{engine.store.settings.note_label} {{instance:$owner}}) RETURN n.note_id AS id",
        owner=instance,
    )
    return str(rows[0]["id"])


def request(note, **changes):
    return RewordRequest(**{"note": note, "text": NEW, "reason": REASON, "by": "aura", **changes})


def test_a_reword_changes_the_words_keeps_the_old_and_records_no_check(memory_workflow):
    instance, _, engine, *_ = memory_workflow
    note = first_note(engine, instance)
    before = engine.store.note(instance, note)
    result = engine.reword(instance, request(note, text=f"  {NEW}\n"))
    assert result == {"note": note, "reworded": True, "text": NEW, "was": before["text"]}
    after = engine.store.note(instance, note)
    assert after["text"] == NEW
    entries = [json.loads(entry) for entry in after["text_history"]]
    assert [(e["text"], e["by"], e["reason"]) for e in entries] == [
        (before["text"], "aura", REASON)
    ]
    for kept in ("status", "trust_positive", "trust_negative", "subject", "source_ids"):
        assert after.get(kept) == before.get(kept)
    assert history(engine.store, instance, note) == []
    with pytest.raises(SetupError, match="already reads that way"):
        engine.reword(instance, request(note))


def test_a_web_note_or_another_assistants_note_is_not_reworded(memory_workflow):
    instance, _, engine, *_ = memory_workflow
    note = first_note(engine, instance)
    with pytest.raises(Exception, match="absent or belongs to another assistant"):
        engine.reword(instance + "-other", request(note))
    label = engine.store.settings.note_label
    engine.store.write(
        lambda tx: query(
            tx,
            f"MATCH (n:{label} {{instance:$owner, note_id:$note}}) SET n.kind='web'",
            owner=instance,
            note=note,
        )
    )
    with pytest.raises(SetupError, match="web note"):
        engine.reword(instance, request(note))


def test_a_note_changed_meanwhile_or_too_long_is_not_reworded(memory_workflow, monkeypatch):
    instance, _, engine, *_ = memory_workflow
    note = first_note(engine, instance)
    stored = engine.store.note(instance, note)
    real_note = engine.store.note

    def read_earlier(owner, identity):
        # The note as read before another writer changed it.
        found = real_note(owner, identity)
        return {**found, "text": "words another writer has since replaced"}

    monkeypatch.setattr(engine.store, "note", read_earlier)
    with pytest.raises(SetupError, match="changed while it was reworded"):
        engine.reword(instance, request(note))
    monkeypatch.undo()
    assert engine.store.note(instance, note)["text"] == stored["text"]
    limit = engine.store.settings.max_note_characters
    rewritten = engine.encoder.embed_note("long")
    with pytest.raises(SetupError, match="exceeds configured graph limit"):
        reword(
            engine.store, instance, request(note, text="x" * (limit + 1)), stored["text"], rewritten
        )
