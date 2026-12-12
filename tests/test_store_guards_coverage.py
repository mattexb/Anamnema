"""Guards of the store-facing modules: concept reviews, retrieval, card moves, rules, windows."""

import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from archive_seed import import_snapshot
from pydantic import ValidationError
from pymongo.errors import OperationFailure
from test_card_graph import cards as cards
from test_graph import note

from anamnema.archive_models import Record, Snapshot, digest
from anamnema.archive_mongo import MongoArchive
from anamnema.card_moves import CardMoves
from anamnema.concept_store import ConceptStore
from anamnema.ingest_config import archive_settings
from anamnema.lesson_roads import MAX_RULES, LessonRoads
from anamnema.memory_models import MemoryInputError
from anamnema.processing import prepare
from anamnema.retrieval import Retriever
from anamnema.retrieval_config import load_retrieval
from anamnema.setup_config import SetupError
from anamnema.source_policy import source_policy
from anamnema.window_store import WindowReference, WindowStore

NEAR = (1.0, 0.0, 0.0, 0.0)


def test_a_review_names_a_known_decision_a_reason_and_a_fix_it_can_make(graph: Any) -> None:
    owner = "concepts-" + uuid.uuid4().hex
    store = ConceptStore(graph)
    store.fired(owner, [], "Bash: nothing reached")
    assert store.proposed(owner) == []
    with pytest.raises(SetupError, match="unknown review decision 'ignore'"):
        store.review(owner, "helm-release", "ignore", {}, "why", {"helm-release"})
    for reason in ("", "   "):
        with pytest.raises(SetupError, match="needs a reason"):
            store.review(owner, "helm-release", "drop", {}, reason, {"helm-release"})
    for changes in ({}, {"definition": "x", "name": "other"}, {"into": "write-code"}):
        with pytest.raises(SetupError, match="fix changes only"):
            store.review(owner, "helm-release", "fix", changes, "why", {"helm-release"})


def test_retrieval_limits_must_fit_the_store_and_a_question_must_be_a_question(graph: Any) -> None:
    settings = load_retrieval().model_copy(update={"rerank_enabled": False})
    too_wide = settings.model_copy(update={"text_candidates": graph.settings.max_items + 1})
    with pytest.raises(SetupError, match="exceed graph request bounds"):
        Retriever(graph, too_wide)
    retriever = Retriever(graph, settings)
    for question, page in (("   ", 1), ("x" * (settings.max_question_characters + 1), 1), ("a", 0)):
        with pytest.raises(MemoryInputError, match="violates retrieval limits"):
            retriever.recall("aura", question, NEAR, page=page)


def test_enabled_reranking_without_a_reranker_is_a_setup_error(graph: Any) -> None:
    owner = "rerank-" + uuid.uuid4().hex
    graph.put(owner, (note(owner),))
    retriever = Retriever(graph, load_retrieval().model_copy(update={"rerank_enabled": True}))
    with pytest.raises(SetupError, match="no reranker was configured"):
        retriever.recall(owner, "fourteen", NEAR)


def test_a_note_the_cleanup_marked_as_a_repeat_is_never_brought_again(graph: Any) -> None:
    owner = "repeat-" + uuid.uuid4().hex
    graph.put(
        owner,
        (
            note(owner, "note-first"),
            note(owner, "note-second", text="Retention is fourteen days, said twice."),
        ),
    )
    retriever = Retriever(graph, load_retrieval().model_copy(update={"rerank_enabled": False}))
    both = retriever.recall(owner, "fourteen", NEAR)
    assert {row["id"] for row in both["notes"]} == {"note-first", "note-second"}
    graph.write(
        lambda tx: tx.run(
            f"MATCH (n:{graph.settings.note_label} {{instance: $i, note_id: 'note-second'}}) "
            "SET n.repeat_of = 'note-first'",
            i=owner,
        ).consume()
    )
    left = retriever.recall(owner, "fourteen", NEAR)
    assert [row["id"] for row in left["notes"]] == ["note-first"]


def test_a_card_move_statement_prefix_stays_within_the_note_bound(cards: Any) -> None:
    owner, graph = cards
    too_long = "x" * (graph.store.settings.max_note_characters + 1)
    card_moves = CardMoves(graph)
    with pytest.raises(MemoryInputError, match="statement prefix exceeds configured bound"):
        card_moves.move(owner, "example", too_long, "Keep it visible", True)


def test_a_lesson_carries_a_bounded_number_of_match_rules(graph: Any) -> None:
    rule = {"route": 0, "tools": ["Bash"], "programs": ["pytest"], "background": False}
    lesson_roads = LessonRoads(graph)
    with pytest.raises(SetupError, match=f"at most {MAX_RULES} match rules"):
        lesson_roads.set_rules("aura", "lesson", [rule] * (MAX_RULES + 1))


def _archive(disposable_mongo: Any) -> MongoArchive:
    return MongoArchive(disposable_mongo[1]["windows_" + uuid.uuid4().hex], archive_settings())


def _window(archive: MongoArchive, tmp_path: Path) -> Any:
    stamp = "2026-01-01T10:00:00Z"
    source: Any = {"type": "user", "timestamp": stamp, "message": "Retention is fourteen days."}
    record = Record("aura", "claude", "session-one", "conversation", stamp, 1, source)
    closing_source: Any = {"after": record.identity, "at": stamp}
    closing = Record("aura", "claude", "session-one", "closing", stamp, 1, closing_source)
    snapshot = Snapshot(tmp_path / "synthetic.jsonl", "synthetic", (record, closing), 0, 0, True)
    import_snapshot(snapshot, archive)
    return prepare(snapshot).windows[0]


class Flaky:
    """The real database, except that named collection calls fail with a secret-bearing error."""

    def __init__(self, real: Any, failing: set[str]) -> None:
        self.real, self.failing = real, failing

    def __getitem__(self, name: str) -> Any:
        return Collection(self.real[name], self.failing)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.real, name)


class Collection:
    def __init__(self, real: Any, failing: set[str]) -> None:
        self.real, self.failing = real, failing

    def __getattr__(self, name: str) -> Any:
        if name in self.failing:

            def refuse(*args: Any, **kwargs: Any) -> Any:
                raise OperationFailure("synthetic-secret-never-print")

            return refuse
        return getattr(self.real, name)


def test_a_window_reference_cannot_repeat_a_source_record() -> None:
    first = digest("first")
    boundary = digest("boundary")
    dumps = json.dumps(
        {
            "_id": digest([boundary, [first, first]]),
            "schema_version": 1,
            "instance": "aura",
            "session": "session-one",
            "substrate": "claude",
            "boundary": boundary,
            "records": [first, first],
        }
    )
    with pytest.raises(ValidationError, match="window repeats a source identity"):
        WindowReference.model_validate_json(dumps)


def test_a_driver_outage_while_saving_or_loading_a_window_is_redacted(
    disposable_mongo: Any, tmp_path: Path
) -> None:
    archive = _archive(disposable_mongo)
    window = _window(archive, tmp_path)
    real = archive.database
    store = WindowStore(archive, source_policy())
    archive.database = Flaky(real, {"update_one"})
    with pytest.raises(SetupError, match=r"write failed \(OperationFailure\)") as seen:
        store.save(window)
    assert "synthetic-secret" not in str(seen.value)
    archive.database = real
    store.save(window)
    key = str(window.report()["key"])
    archive.database = Flaky(real, {"find_one"})
    with pytest.raises(SetupError, match=r"lookup failed \(OperationFailure\)"):
        store.load("aura", "session-one", "claude", key)
