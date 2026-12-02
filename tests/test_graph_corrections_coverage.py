"""Correction refusals decided before or inside the graph transaction."""

import threading
import time
import uuid

import pytest
from test_graph import check, note

from anamnema.archive_models import digest
from anamnema.graph_corrections import correct
from anamnema.graph_store import MemoryConflict, MemoryDenied, query
from anamnema.memory_models import Correction, Outcome, Rewrite
from anamnema.setup_config import SetupError


@pytest.fixture
def instance():
    return f"fixture-{uuid.uuid4().hex}"


def vectors() -> Rewrite:
    return Rewrite(
        query_vector=(0.0, 1.0, 0.0, 0.0),
        passage_vector=(0.0, 1.0, 0.0, 0.0),
        embedded_with="synthetic-encoder",
    )


def test_a_correction_needs_an_instance(graph):
    ownerless_check = check()
    with pytest.raises(SetupError, match="requires an assistant instance"):
        correct(graph, "", ownerless_check)


def test_only_a_partly_correction_takes_replacement_embeddings(graph, instance):
    plain_check = check()
    replacement_vectors = vectors()
    with pytest.raises(SetupError, match="only a partly correction"):
        correct(graph, instance, plain_check, replacement_vectors)


def test_a_corrected_text_over_the_graph_limit_is_refused(graph, instance):
    long = "x" * (graph.settings.max_note_characters + 1)
    partly = check(outcome=Outcome.PARTLY, rewrite=long)
    oversized_vectors = vectors()
    with pytest.raises(SetupError, match="exceeds configured graph limit"):
        correct(graph, instance, partly, oversized_vectors)


def test_a_replacement_must_be_another_note_of_the_same_assistant(graph, instance):
    graph.put(instance, (note(instance),))
    for replacement in ("absent-note", "note-one"):
        outdated_check = check(
            f"outdated-{replacement}", outcome=Outcome.OUTDATED, superseded_by=replacement
        )
        with pytest.raises(MemoryDenied, match="replacement must be another note"):
            correct(graph, instance, outdated_check)
    graph.put(instance, (note(instance, "note-two"),))
    assert correct(
        graph, instance, check("outdated-ok", outcome=Outcome.OUTDATED, superseded_by="note-two")
    )


def test_a_check_committed_while_the_note_lock_was_awaited_is_compared_by_content(graph, instance):
    graph.put(instance, (note(instance),))
    settings = graph.settings
    locked = threading.Event()
    outcome: list[BaseException] = []
    request: Correction = check("racing-check")

    def concurrent() -> None:
        locked.wait()
        try:
            correct(graph, instance, request)
        except MemoryConflict as exc:
            outcome.append(exc)

    worker = threading.Thread(target=concurrent)
    worker.start()

    def hold(tx) -> None:
        query(
            tx,
            f"MATCH (n:{settings.note_label} {{id:$key}}) SET n.correction_lock = true",
            key=digest([instance, "note-one"]),
        )
        locked.set()
        time.sleep(1.5)
        query(
            tx,
            f"CREATE (c:{settings.check_label} {{id:$id, fingerprint:'another content'}})",
            id=digest([instance, "racing-check"]),
        )

    graph.write(hold)
    worker.join(timeout=30)
    assert not worker.is_alive()
    assert len(outcome) == 1
    assert "different content" in str(outcome[0])
