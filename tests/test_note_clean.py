"""The cleanup pass over stored notes (the source project note_clean port, alignment feature 11)."""

import argparse
import uuid
from typing import Any

import pytest

from anamnema.clean_cli import run_clean
from anamnema.graph_store import query
from anamnema.memory_models import MemoryNote
from anamnema.merge_judge import MergeJudge, Verdict
from anamnema.merge_policy import merge_policy
from anamnema.note_clean import grown, plan, run
from anamnema.note_clean_graph import CleanGraph, clean_policy
from anamnema.retrieval_config import load_retrieval

SAME = (1.0, 0.0, 0.0, 0.0)
OTHER = (0.0, 0.0, 1.0, 0.0)
LONG = "The NAS backup job runs every night at two and keeps thirty copies of each share now."


class Judge(MergeJudge):
    """A judge that answers every pair the same way, or fails."""

    identity = "fixture-judge"

    def __init__(self, verdict: Verdict | None) -> None:
        self.verdict, self.calls = verdict, 0

    def stored_verdicts(
        self, pairs: list[tuple[dict[str, Any], dict[str, Any]]]
    ) -> dict[int, Verdict]:
        self.calls += 1
        if self.verdict is None:
            raise RuntimeError("model down")
        return {index: self.verdict for index in range(len(pairs))}


def _note(instance: str, identity: str, said: str, vector: tuple[float, ...], text: str) -> Any:
    return MemoryNote(
        id=identity,
        instance=instance,
        text=text,
        kind="fact",
        source_ids=(f"source-{identity}",),
        session="session-one",
        substrate="claude",
        window=f"window-{identity}",
        run="run-one",
        said_at=said,
        query_vector=vector,
        passage_vector=vector,
        embedded_with="synthetic-encoder",
    )


def _handwritten(graph: Any, instance: str, note: str) -> None:
    graph.write(
        lambda tx: query(
            tx,
            f"MATCH (n:{graph.settings.note_label} {{instance:$i, note_id:$n}}) "
            "SET n.capture_origin = 'manual'",
            i=instance,
            n=note,
        )
    )


@pytest.fixture
def stored(graph: Any) -> tuple[str, CleanGraph]:
    instance = "clean-" + uuid.uuid4().hex[:12]
    graph.put(
        instance,
        (
            _note(instance, "old", "2026-11-01T10:00:00+00:00", SAME, "The rack is in room four."),
            _note(instance, "new", "2026-11-20T10:00:00+00:00", SAME, "Room four holds the rack."),
            _note(instance, "far", "2026-11-21T10:00:00+00:00", OTHER, "Lunch is at noon."),
        ),
    )
    return instance, CleanGraph(graph, instance)


def _selectors(*ids: str) -> Any:
    from anamnema.briefing_select import BriefSelector

    return tuple(BriefSelector(kind="note", value=i) for i in ids)


def test_a_repeat_is_marked_left_out_and_undone(stored: Any) -> None:
    instance, graph = stored
    merge = merge_policy().model_copy(update={"enabled": True})
    notes = graph.subject_notes(_selectors("old", "new", "far"), 10)
    planned = plan(notes, graph, merge, clean_policy())
    assert [(p.new, p.old) for p in planned.pairs] == [("new", "old")]
    assert planned.calls == 1
    assert planned.notes == 3
    outcome = run(planned, graph, Judge(Verdict.CLAIM), merge)
    assert [r["id"] for r in outcome.merged] == ["new"]
    assert outcome.merged[0]["of"] == "old"
    assert graph.store.note(instance, "new")["repeat_of"] == "old"
    assert [r["id"] for r in graph.repeats()] == ["new"]
    assert graph.subject_notes(_selectors("old", "new"), 10)[0]["id"] == "old"
    again = plan(graph.subject_notes(_selectors("old", "new"), 10), graph, merge, clean_policy())
    assert not again.pairs  # a repeat no longer takes part
    assert graph.clear_repeat("new", "two rooms, the source says") == "old"
    assert "repeat_of" not in graph.store.note(instance, "new")
    replanned = plan(notes, graph, merge, clean_policy())
    assert not replanned.pairs
    assert replanned.already_judged == 1


def test_a_handwritten_note_is_listed_unless_a_long_copy(stored: Any, graph: Any) -> None:
    instance, clean = stored
    _handwritten(graph, instance, "new")
    merge = merge_policy().model_copy(update={"enabled": True})
    notes = clean.subject_notes(_selectors("old", "new"), 10)
    outcome = run(plan(notes, clean, merge, clean_policy()), clean, Judge(Verdict.EVENT), merge)
    assert not outcome.merged
    assert [r["id"] for r in outcome.flagged] == ["new"]
    assert "repeat_of" not in graph.note(instance, "new")
    graph.put(
        instance,
        (
            _note(instance, "copy-a", "2026-11-02T10:00:00+00:00", (0.0, 1.0, 0.0, 0.0), LONG),
            _note(instance, "copy-b", "2026-11-03T10:00:00+00:00", (0.0, 1.0, 0.0, 0.0), LONG),
        ),
    )
    _handwritten(graph, instance, "copy-b")
    notes = clean.subject_notes(_selectors("copy-a", "copy-b"), 10)
    copied = plan(notes, clean, merge, clean_policy())
    outcome = run(copied, clean, Judge(Verdict.CLAIM), merge)
    assert [r["id"] for r in outcome.merged] == ["copy-b"]


def test_a_failed_call_defers_and_marks_nothing(stored: Any) -> None:
    instance, graph = stored
    merge = merge_policy().model_copy(update={"enabled": True})
    notes = graph.subject_notes(_selectors("old", "new"), 10)
    planned = plan(notes, graph, merge, clean_policy())
    outcome = run(planned, graph, Judge(None), merge)
    assert outcome.deferred == 1
    assert not outcome.merged
    assert outcome.judged == 0
    assert plan(notes, graph, merge, clean_policy()).pairs  # a deferral is no verdict


def test_the_grown_groups_count_from_the_last_pass(stored: Any) -> None:
    _, graph = stored
    assert grown({"a": 5, "b": 2, "c": 7}, {"a": 4, "c": 1}, 2) == ["c", "b"]
    assert grown({"a": 3}, {"a": 3}, 3) == []
    assert graph.last_sizes() == {}
    graph.record_pass({"subjects": []}, {"a": 5})
    assert graph.last_sizes() == {"a": 5}


def test_the_command_plans_lists_and_undoes(stored: Any) -> None:
    instance, graph = stored
    common = {"instance": instance, "apply": False, "list": False, "undo": None, "reason": None}
    args = argparse.Namespace(
        **common,
        subject=["note:old", "note:new"],
        clean_config=None,
        merge_config=None,
        merge_model_file=None,
        extraction_config=None,
    )
    planned = run_clean(args, graph.store, load_retrieval().characters_per_token)
    assert planned["pairs_to_judge"] == 1
    assert not planned["applied"]
    assert "Nothing was changed" in planned["line"]
    listed = run_clean(argparse.Namespace(**{**common, "list": True}), graph.store, 4)
    assert listed == {"marked": 0, "repeats": []}
    namespace = argparse.Namespace(**{**common, "undo": "new"})
    with pytest.raises(Exception, match="reason"):
        run_clean(namespace, graph.store, 4)
    undo = {**common, "undo": "new", "reason": "fixture"}
    undo_namespace = argparse.Namespace(**undo)
    with pytest.raises(Exception, match="not marked"):
        run_clean(undo_namespace, graph.store, 4)
