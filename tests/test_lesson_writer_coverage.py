"""Lesson answers that break the writer's bounds, labels, evidence or conflict rules."""

import json
from typing import Any

import pytest
from extraction_fixtures import completion
from test_lesson_writer import notes, output
from test_lesson_writer import writer as writer

from anamnema.setup_config import SetupError


def ask(writer: Any, body: dict[str, Any], note_list: list[dict[str, Any]] | None = None) -> Any:
    generator, model = writer
    model.chat_replies.append(completion(json.dumps(body)))
    return generator.judge("owner", note_list if note_list is not None else notes(), [])


def test_no_notes_too_many_notes_or_too_many_candidates_never_reach_the_model(writer: Any) -> None:
    generator, model = writer
    many = [{**notes()[0], "note": f"note-{i}"} for i in range(generator.policy.batch + 1)]
    crowded = [{"lesson_id": f"l{i}"} for i in range(generator.policy.candidates + 1)]
    with pytest.raises(SetupError, match="exceeds configured batch/candidate bound"):
        generator.judge("owner", [], [])
    with pytest.raises(SetupError, match="exceeds configured batch/candidate bound"):
        generator.judge("owner", many, [])
    crowd_notes = notes()
    with pytest.raises(SetupError, match="exceeds configured batch/candidate bound"):
        generator.judge("owner", crowd_notes, crowded)
    assert model.calls == []


def test_more_lessons_than_the_policy_allows_are_refused(writer: Any) -> None:
    generator, _ = writer
    generator.policy = generator.policy.model_copy(update={"max_lessons": 1})
    body = output()
    body["lessons"]["L2"] = {**body["lessons"]["L1"], "mechanism": "Another mechanism"}
    body["notes"]["n1"].append({**body["notes"]["n1"][0], "lesson": "L2"})
    with pytest.raises(SetupError, match="exceeds configured lesson count"):
        ask(writer, body)


def judged(writer: Any, body: dict[str, Any]) -> Any:
    generator, model = writer
    model.chat_replies.append(completion(json.dumps(body)))
    return generator.judged("owner", notes(), [], [])


def test_a_lesson_label_that_is_neither_new_nor_existing_is_refused(writer: Any) -> None:
    body = output()
    body["lessons"]["lesson-one"] = body["lessons"].pop("L1")
    body["notes"]["n1"][0]["lesson"] = "lesson-one"
    result = judged(writer, body)
    assert result.lessons == []
    assert result.retry == ["real-note"]
    assert "lesson-one: unknown lesson label" in result.problems


def test_a_lesson_none_of_the_notes_support_is_refused(writer: Any) -> None:
    body = output()
    body["notes"]["n1"] = []
    result = judged(writer, body)
    assert result.lessons == []
    assert result.unresolved == ["real-note"]
    assert any("no supplied source-backed episodes" in p for p in result.problems)


def test_a_conflict_needs_its_explanation_and_a_reviewed_lesson_has_none(writer: Any) -> None:
    conflicting = output()
    conflicting["lessons"]["L1"]["status"] = "conflict"
    explained = output()
    explained["lessons"]["L1"]["conflict"] = "Two notes disagree about retention."
    for body in (conflicting, explained):
        result = judged(writer, body)
        assert result.lessons == []
        assert result.retry == ["real-note"]
        assert any("conflict status and explanation disagree" in p for p in result.problems)


def test_a_note_without_an_id_cannot_become_evidence(writer: Any) -> None:
    nameless = [{**notes()[0], "note": ""}]
    sample_output = output()
    with pytest.raises(SetupError, match="invalid structured answer"):
        ask(writer, sample_output, nameless)
