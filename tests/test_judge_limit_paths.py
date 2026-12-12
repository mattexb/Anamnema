"""The edge paths of the paged judge work: kept-evidence validation, a stored lesson's notes as
its read gives them, a writer prompt over its budget, a step's error line with no error, a
lookup that answers no JSON, a partial link with no failed call, and the plan and candidate
edges of the lesson builder."""

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import ValidationError
from test_capture_events import event_queue as event_queue
from test_capture_lesson_step import BUILT, LINKED, _with_lessons, done_with, failed_with
from test_capture_step_recovery import quick, unanswered
from test_lesson_pages import NOTES, draft, lesson, write, writer
from test_native_judge import judge as judge

from anamnema.capture_queue import CaptureQueue
from anamnema.capture_worker import StepUnresolved, _settled, chain_lessons
from anamnema.claude_provider import ClaudeProvider
from anamnema.lesson_builder import LessonBuilder
from anamnema.lesson_models import LessonEpisode, LessonRoute, validate_support
from anamnema.lesson_writer import _stored_notes
from anamnema.native_judge import JudgePromptError, first_rejection
from anamnema.snapshot_worker import CommandResult

__all__ = ["event_queue", "judge"]

EPISODE = LessonEpisode(note="new", evidence="ruling", event="e1", event_reason="", records=("r1",))


@pytest.mark.parametrize(
    "kept,notes,message",
    [
        (("old", "old"), ("old",), "repeats a note"),
        (("new",), ("new",), "names a new episode"),
        (("old",), ("new",), "must be cited"),
    ],
)
def test_kept_evidence_must_be_distinct_old_and_cited(
    kept: tuple[str, ...], notes: tuple[str, ...], message: str
) -> None:
    route = LessonRoute(condition="c", correction="k", notes=notes, exception=False)
    with pytest.raises(ValueError, match=message):
        validate_support((EPISODE,), (route,), kept)


def test_a_stored_lessons_notes_skip_what_is_not_an_episode() -> None:
    episodes = [json.dumps({"note": "a"}), {"note": "b"}, json.dumps([1]), {"note": ""}, {"x": 1}]
    assert _stored_notes({"episodes": episodes}) == {"a", "b"}
    assert _stored_notes(None) == set()


def test_a_writer_prompt_over_its_budget_is_refused_before_the_model() -> None:
    small = writer(100)
    with pytest.raises(JudgePromptError, match="over the budget of 100"):
        small.judged("owner", NOTES, [lesson(0)], [], None)


def test_the_claude_provider_reports_its_judges_input_limit(judge: Any) -> None:
    provider = ClaudeProvider(judge.config, judge.policy)
    assert provider.max_input_bytes == judge.policy.max_input_bytes


def test_a_validation_error_with_no_errors_is_unknown() -> None:
    assert first_rejection(ValidationError.from_exception_data("empty", [])) == "unknown"


def test_a_step_error_line_without_an_error_is_other(
    event_queue: CaptureQueue, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = _with_lessons(event_queue, tmp_path)
    lines = json.dumps({"error": "x", "details": {"kind": "SetupError"}}) + "\n" + "[1]\n{}\n"

    def step(command: list[str], *_: object) -> CommandResult:
        return done_with(LINKED) if command[3] == "link-concepts" else failed_with(3, lines)

    monkeypatch.setattr("anamnema.capture_worker.run_command", step)
    report = chain_lessons(("n1",), queue.deployment, queue.policy, time.monotonic() + 30)
    assert report["reason"] == {"exit": 3, "kind": "SetupError"}


def test_a_lookup_that_answers_no_json_is_asked_again(
    event_queue: CaptureQueue, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = quick(_with_lessons(event_queue, tmp_path))
    answers = [
        unanswered(),
        CommandResult(0, b"not json"),
        done_with({"state": "stored", "result": BUILT}),
    ]

    def step(command: list[str], *_: object) -> CommandResult:
        return done_with(LINKED) if command[3] == "link-concepts" else answers.pop(0)

    monkeypatch.setattr("anamnema.capture_worker.run_command", step)
    report = chain_lessons(("n1",), queue.deployment, queue.policy, time.monotonic() + 30)
    assert report["build"] == "done" and answers == []


def test_an_unanswered_step_at_its_deadline_is_unresolved_without_a_lookup(
    event_queue: CaptureQueue, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = _with_lessons(event_queue, tmp_path)
    sent: list[list[str]] = []

    def step(command: list[str], *_: object) -> CommandResult:
        sent.append(command)
        return unanswered()

    monkeypatch.setattr("anamnema.capture_worker.run_command", step)
    with pytest.raises(StepUnresolved):
        _settled(
            ["python", "-m", "anamnema", "build-lessons"],
            queue.deployment,
            queue.policy,
            "s",
            time.monotonic(),
        )
    assert len(sent) == 1


def test_a_partial_link_with_no_failed_call_names_no_reason(
    event_queue: CaptureQueue, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = _with_lessons(event_queue, tmp_path)
    partial = {**LINKED, "status": "partial"}

    def step(command: list[str], *_: object) -> CommandResult:
        output = BUILT if command[3] == "build-lessons" else partial
        return done_with(output)

    monkeypatch.setattr("anamnema.capture_worker.run_command", step)
    report = chain_lessons(("n1",), queue.deployment, queue.policy, time.monotonic() + 30)
    assert (report["link"], report["link_failed_calls"]) == ("partial", 0)
    assert "link_reason" not in report


def bare(**parts: Any) -> LessonBuilder:
    """A builder with only the parts a plan or a candidate read touches."""
    built = LessonBuilder.__new__(LessonBuilder)
    for name, value in parts.items():
        setattr(built, name, value)
    return built


def test_a_plan_for_notes_with_no_eligible_evidence_is_one_empty_page() -> None:
    built = bare(graph=SimpleNamespace(pending=lambda _, ids: ids))
    built._inputs = lambda *_: ([], [])  # type: ignore[method-assign]
    assert built.plan("owner", ("n1",)) == [[]]


def test_candidates_add_each_activity_lesson_once_after_the_nearest() -> None:
    built = bare(
        writer=SimpleNamespace(policy=SimpleNamespace(candidates=2)),
        encoder=SimpleNamespace(encode=lambda *_, **__: [(1.0,)]),
        search=SimpleNamespace(candidates=lambda *_: ["L1"]),
        graph=SimpleNamespace(get=lambda _, key: {"lesson_id": key}),
    )
    built._on_activity = lambda *_: (["L1", "L2"], 1)  # type: ignore[method-assign]
    found = built._candidates("owner", [{"text": "a note"}])
    assert [item["lesson_id"] for item in found] == ["L1", "L2"]


def test_a_draft_whose_planned_lesson_moved_is_refused() -> None:
    built = bare(graph=SimpleNamespace(pending=lambda _, ids: ids, get=lambda *_: {"revision": 3}))
    built._inputs = lambda *_: ([{"note": "n1", "token": "t"}], [])  # type: ignore[method-assign]
    built.writer = cast(Any, SimpleNamespace(identity="fixture"))
    with pytest.raises(Exception, match="changed since the build was planned"):
        built.draft_build("owner", ("n1",), page=[("L1", 2)])


def test_the_nearest_pages_join_of_an_existing_lesson_is_not_a_new_lesson() -> None:
    merged = LessonBuilder.merge_pages([draft([write("C", 3, "a")]), draft([], unresolved=["a"])])
    assert merged["new"] == [] and [w["lesson"]["id"] for w in merged["judgement"]["lessons"]] == [
        "C"
    ]
