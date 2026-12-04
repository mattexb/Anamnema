"""Lessons before an action: the policy file, a lesson reached twice, and one changed mid-read."""

from pathlib import Path
from typing import Any

import pytest
from test_action_lessons import Encoder, Holding
from test_action_roads import GATE, RULE, save
from test_lesson_graph import document, tokens
from test_lesson_graph import lessons as lessons
from test_lesson_reword import Encoder as RewordEncoder

from anamnema.action_lessons import ActionLessons, action_policy
from anamnema.lesson_graph import LessonPending
from anamnema.lesson_policy import lesson_policy
from anamnema.lesson_reword import retire_lesson
from anamnema.lesson_roads import LessonRoads
from anamnema.setup_config import SetupError

NEAR = (1.0, 0.0, 0.0, 0.0)

ACTION = "Bash\ncommand: uv run pytest retention"


def test_an_action_policy_that_is_missing_or_wrong_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SetupError, match=r"invalid action lesson policy \(FileNotFoundError\)"):
        action_policy(tmp_path / "absent.json")
    wrong = tmp_path / "wrong.json"
    wrong.write_text("{}", encoding="utf-8")
    with pytest.raises(SetupError, match=r"invalid action lesson policy \(ValidationError\)"):
        action_policy(wrong)


def _changing(finder: ActionLessons, identity: str) -> None:
    """Make one lesson look rebuilt by a correction at the moment it is read."""
    read = finder.reader.read

    def reading(instance: str, lesson: str, **kwargs: Any) -> dict[str, Any]:
        if lesson == identity:
            raise LessonPending("lesson changed while evidence was read; rebuild pending")
        return read(instance, lesson, **kwargs)

    finder.reader.read = reading


def test_a_lesson_corrected_while_read_is_left_out_of_every_road(lessons: Any) -> None:
    owner, graph = lessons
    save(owner, graph, "lesson-steady", ("code-quality-gate",))
    save(owner, graph, "lesson-moving", ("code-quality-gate",))
    LessonRoads(graph.store).set_rules(owner, "lesson-moving", [{**RULE, "proven_by": ["c001"]}])
    finder = ActionLessons(graph.store, Encoder(), lesson_policy())
    before = finder.fitting(owner, ACTION, None, "Bash", GATE)
    assert {item["id"] for item in before["lessons"]} == {"lesson-steady", "lesson-moving"}
    assert [item["id"] for item in before["always"]] == ["lesson-moving"]
    _changing(finder, "lesson-moving")
    after = finder.fitting(owner, ACTION, None, "Bash", GATE)
    assert [item["id"] for item in after["lessons"]] == ["lesson-steady"]
    assert after["always"] == []


def test_a_lesson_near_the_action_and_on_its_concept_comes_once(lessons: Any) -> None:
    owner, graph = lessons
    save(owner, graph, "lesson-gate", ("code-quality-gate",))
    finder = ActionLessons(graph.store, Encoder(), lesson_policy())
    found = finder.fitting(owner, ACTION, None, "Bash", GATE)
    assert [item["id"] for item in found["lessons"]] == ["lesson-gate"]
    assert found["lessons"][0]["similarity"] >= action_policy().min_similarity
    assert "via" not in found["lessons"][0]
    assert found["advised"] == []


def test_a_lesson_not_yet_admitted_stays_off_the_concept_road_with_or_without_a_check(
    lessons: Any,
) -> None:
    owner, graph = lessons
    proposed = document(id="lesson-new", statement="lesson-new statement", embedding=NEAR)
    proposed = proposed.model_copy(update={"concepts": ("code-quality-gate",)})
    graph.write(owner, proposed, 0, tokens(owner, graph))
    finder = ActionLessons(graph.store, Encoder(), lesson_policy())
    assert finder.fitting(owner, ACTION, None, "Bash", GATE)["lessons"] == []
    checked = ActionLessons(graph.store, Encoder(), lesson_policy(), check=Holding({}))
    assert checked.fitting(owner, ACTION, None, "Bash", GATE)["lessons"] == []


def test_the_condition_check_also_narrows_the_concept_road(lessons: Any) -> None:
    owner, graph = lessons
    save(owner, graph, "lesson-gate", ("code-quality-gate",))
    check = Holding({"lesson-gate": [0]})
    finder = ActionLessons(graph.store, Encoder(), lesson_policy(), check=check)
    found = finder.fitting(owner, ACTION, None, "Bash", GATE)["lessons"]
    assert [item["id"] for item in found] == ["lesson-gate"]


def test_a_retired_lesson_never_comes_by_any_road(lessons: Any) -> None:
    # the source project 0.14.0, a task (Matteo, 2026-12-04): the rule road skipped admission, so a
    # wrong lesson with a proven rule still came before every matching action.
    owner, graph = lessons
    save(owner, graph, "lesson-wrong", ("code-quality-gate",))
    LessonRoads(graph.store).set_rules(owner, "lesson-wrong", [{**RULE, "proven_by": ["c001"]}])
    finder = ActionLessons(graph.store, Encoder(), lesson_policy())
    before = finder.fitting(owner, ACTION, None, "Bash", GATE)
    assert [item["id"] for item in before["always"]] == ["lesson-wrong"]
    retire_lesson(graph, RewordEncoder(), owner, "lesson-wrong", "the owner changed the rule")
    after = finder.fitting(owner, ACTION, None, "Bash", GATE)
    assert after["lessons"] == [] and after["always"] == []


def test_a_lesson_in_conflict_waits_even_when_its_rule_fits(lessons: Any) -> None:
    owner, graph = lessons
    disputed = document(
        id="lesson-disputed",
        statement="lesson-disputed statement",
        embedding=NEAR,
        status="conflict",
        conflict="two notes ask for opposite actions",
    )
    disputed = disputed.model_copy(
        update={"episodes": (disputed.episodes[0].model_copy(update={"evidence": "ruling"}),)}
    )
    graph.write(owner, disputed, 0, tokens(owner, graph))
    LessonRoads(graph.store).set_rules(owner, "lesson-disputed", [{**RULE, "proven_by": ["c001"]}])
    found = ActionLessons(graph.store, Encoder(), lesson_policy()).fitting(
        owner, ACTION, None, "Bash", GATE
    )
    assert found["always"] == [] and found["lessons"] == []
