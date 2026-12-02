"""The cleanup pass with a neighbour that is gone, an unanswered pair and a copy judged changed."""

from typing import Any

from test_graph import note
from test_note_clean import LONG, SAME, Judge, _note, _selectors
from test_note_clean import stored as stored

from anamnema.graph_store import query
from anamnema.memory_models import Piece
from anamnema.merge_judge import Verdict
from anamnema.merge_policy import merge_policy
from anamnema.note_clean import plan, run
from anamnema.note_clean_graph import clean_policy

MERGE = merge_policy().model_copy(update={"enabled": True})


class Silent(Judge):
    """A judge whose call succeeds but answers for no pair."""

    def stored_verdicts(self, pairs: list[Any]) -> dict[int, Verdict]:
        self.calls += 1
        return {}


def test_a_neighbour_that_no_longer_exists_makes_no_pair(graph: Any, stored: Any) -> None:
    instance, clean = stored
    orphan = note(instance, "orphan", pieces=(Piece(offset=10, vector=SAME),))
    graph.put(instance, (orphan,))
    graph.write(
        lambda tx: query(
            tx,
            f"MATCH (n:{graph.settings.note_label} {{note_id:'orphan', instance:$instance}}) "
            "DETACH DELETE n",
            instance=instance,
        )
    )
    notes = clean.subject_notes(_selectors("old", "new"), 10)
    planned = plan(notes, clean, MERGE, clean_policy())
    assert [(p.new, p.old) for p in planned.pairs] == [("new", "old")]


def test_a_pair_the_judge_leaves_unanswered_is_deferred_not_marked(stored: Any) -> None:
    instance, clean = stored
    judge: Any = Silent(Verdict.CLAIM)
    planned = plan(clean.subject_notes(_selectors("old", "new"), 10), clean, MERGE, clean_policy())
    outcome = run(planned, clean, judge, MERGE)
    assert judge.calls == 1
    assert outcome.deferred == 1
    assert outcome.judged == 0
    assert not outcome.merged
    assert clean.repeats() == []
    assert "repeat_of" not in clean.store.note(instance, "new")


def test_a_word_for_word_copy_judged_changed_is_listed_for_a_check(graph: Any, stored: Any) -> None:
    instance, clean = stored
    vector = (0.0, 1.0, 0.0, 0.0)
    graph.put(
        instance,
        (
            _note(instance, "copy-a", "2026-11-02T10:00:00+00:00", vector, LONG),
            _note(instance, "copy-b", "2026-11-03T10:00:00+00:00", vector, LONG),
        ),
    )
    planned = plan(
        clean.subject_notes(_selectors("copy-a", "copy-b"), 10), clean, MERGE, clean_policy()
    )
    judge: Any = Judge(Verdict.CHANGED)
    outcome = run(planned, clean, judge, MERGE)
    assert outcome.changed == 1
    assert not outcome.merged
    assert [row["id"] for row in outcome.flagged] == ["copy-b"]
    assert "repeat_of" not in clean.store.note(instance, "copy-b")


def test_a_pair_judged_changed_in_other_words_is_neither_marked_nor_listed(stored: Any) -> None:
    instance, clean = stored
    planned = plan(clean.subject_notes(_selectors("old", "new"), 10), clean, MERGE, clean_policy())
    judge: Any = Judge(Verdict.CHANGED)
    outcome = run(planned, clean, judge, MERGE)
    assert outcome.changed == 1
    assert not outcome.merged
    assert not outcome.flagged
    assert "repeat_of" not in clean.store.note(instance, "new")
