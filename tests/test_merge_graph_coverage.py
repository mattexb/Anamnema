"""Merge graph: bounds, foreign notes, absent roots and stored occurrences that were tampered."""

import uuid
from typing import Any

import pytest
from test_graph import note

from anamnema.archive_models import digest
from anamnema.graph_store import MemoryDenied, query
from anamnema.merge_graph import MergeGraph
from anamnema.setup_config import SetupError


@pytest.fixture
def owner():
    return "merge-coverage-" + uuid.uuid4().hex


def row(alias: Any, under: str = "root") -> dict[str, Any]:
    return {
        "note": alias,
        "under": under,
        "verdict": "same_claim",
        "score": 0.9,
        "model": "fixture",
    }


def merged(graph, owner):
    graph.put(owner, (note(owner, "root"),))
    merges = MergeGraph(graph)
    assert merges.append(owner, [row(note(owner, "alias", source_ids=("repeat-source",)))]) == 1
    return merges


def tamper(graph, owner: str, **changes: Any) -> None:
    """Change what the occurrence stores, keeping its own fingerprint honest about it."""
    label = graph.settings.occurrence_label
    stored = graph.read(
        f"MATCH (o:{label} {{instance:$instance,alias:'alias'}}) RETURN o {{.*}} AS stored",
        instance=owner,
    )[0]["stored"]
    content = {k: v for k, v in stored.items() if k not in ("at", "fingerprint")}
    content.update(changes)
    content.setdefault("said_at", None)
    graph.write(
        lambda tx: query(
            tx,
            f"MATCH (o:{label} {{instance:$instance,alias:'alias'}}) "
            "SET o += $changes, o.fingerprint = $fingerprint",
            instance=owner,
            changes=changes,
            fingerprint=digest(content),
        )
    )


def test_a_batch_larger_than_the_limit_is_refused_before_any_write(graph, owner):
    graph.put(owner, (note(owner, "root"),))
    batch = [row(note(owner, "alias"))] * (graph.settings.max_items + 1)
    merge_graph = MergeGraph(graph)
    with pytest.raises(SetupError, match="exceeds configured limit"):
        merge_graph.append(owner, batch)
    assert MergeGraph(graph).occurrences(owner, "root") == []


def test_an_occurrence_of_another_assistants_note_is_refused(graph, owner):
    graph.put(owner, (note(owner, "root"),))
    foreign = note(owner + "-other", "alias")
    merge_graph = MergeGraph(graph)
    foreign_row = row(foreign)
    with pytest.raises(MemoryDenied, match="belongs to another assistant"):
        merge_graph.append(owner, [foreign_row])


def test_a_repeat_under_a_note_that_does_not_exist_is_refused(graph, owner):
    merge_graph = MergeGraph(graph)
    orphan_row = row(note(owner, "alias"), under="never-stored")
    with pytest.raises(MemoryDenied, match="absent, inactive or wrong-open"):
        merge_graph.append(owner, [orphan_row])


@pytest.mark.parametrize("reason", ["", "   "])
def test_an_unmerge_needs_a_reason(graph, owner, reason):
    merge_graph = MergeGraph(graph)
    with pytest.raises(SetupError, match="bounded reason"):
        merge_graph.unmerge(owner, "alias", reason)


def test_an_unmerge_that_is_too_long_is_refused(graph, owner):
    too_long = "x" * (graph.settings.max_note_characters + 1)
    merge_graph = MergeGraph(graph)
    with pytest.raises(SetupError, match="bounded reason"):
        merge_graph.unmerge(owner, "alias", too_long)


def test_an_occurrence_whose_fingerprint_no_longer_matches_is_not_repaired(graph, owner):
    merges = merged(graph, owner)
    graph.write(
        lambda tx: query(
            tx,
            f"MATCH (o:{graph.settings.occurrence_label} {{instance:$instance,alias:'alias'}}) "
            "SET o.score = 0.1",
            instance=owner,
        )
    )
    with pytest.raises(SetupError, match="fingerprint differs"):
        merges.unmerge(owner, "alias", "Wrong merge")
    assert len(merges.occurrences(owner, "root")) == 1


def test_a_corrupt_stored_proposal_is_not_repaired(graph, owner):
    merges = merged(graph, owner)
    tamper(graph, owner, proposal="{this is not a note")
    with pytest.raises(SetupError, match="proposal is corrupt"):
        merges.unmerge(owner, "alias", "Wrong merge")
    assert len(merges.occurrences(owner, "root")) == 1


def test_a_stored_proposal_of_another_note_is_not_restored(graph, owner):
    merges = merged(graph, owner)
    tamper(graph, owner, proposal=note(owner, "someone-else").model_dump_json())
    with pytest.raises(MemoryDenied, match="ownership/alias differs"):
        merges.unmerge(owner, "alias", "Wrong merge")
    assert len(merges.occurrences(owner, "root")) == 1
