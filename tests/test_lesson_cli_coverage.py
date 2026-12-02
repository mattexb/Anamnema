"""The lesson rules command: a file it cannot read, rules of the wrong shape, rules it stores."""

import argparse
import json
from pathlib import Path
from typing import Any

import pytest
from test_action_roads import RULE, save
from test_lesson_graph import lessons as lessons

from anamnema.lesson_cli import run_rules
from anamnema.lesson_roads import LessonRoads
from anamnema.setup_config import SetupError


def command(owner: str, rules_file: Path, lesson: str = "lesson-bg") -> argparse.Namespace:
    return argparse.Namespace(instance=owner, lesson=lesson, rules_file=rules_file)


def rules_file(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "rules.json"
    path.write_text(text, encoding="utf-8")
    return path


def test_a_rules_file_that_is_missing_or_not_json_is_refused(lessons: Any, tmp_path: Path) -> None:
    owner, graph = lessons
    absent_rules_command = command(owner, tmp_path / "absent.json")
    with pytest.raises(SetupError, match=r"rules file is invalid \(FileNotFoundError\)"):
        run_rules(absent_rules_command, graph.store)
    invalid_json_command = command(owner, rules_file(tmp_path, "{not json"))
    with pytest.raises(SetupError, match=r"rules file is invalid \(JSONDecodeError\)"):
        run_rules(invalid_json_command, graph.store)


def test_rules_must_be_a_list_of_objects(lessons: Any, tmp_path: Path) -> None:
    owner, graph = lessons
    non_list_command = command(owner, rules_file(tmp_path, json.dumps(RULE)))
    with pytest.raises(SetupError, match="must hold a JSON list"):
        run_rules(non_list_command, graph.store)
    non_object_command = command(owner, rules_file(tmp_path, json.dumps([RULE, "pytest"])))
    with pytest.raises(SetupError, match="must be a JSON object"):
        run_rules(non_object_command, graph.store)


def test_rules_are_stored_on_the_owned_lesson_and_can_be_cleared(
    lessons: Any, tmp_path: Path
) -> None:
    owner, graph = lessons
    save(owner, graph, "lesson-bg")
    stored = run_rules(command(owner, rules_file(tmp_path, json.dumps([RULE]))), graph.store)
    assert stored == {"lesson": "lesson-bg", "rules": 1}
    assert [row["id"] for row in LessonRoads(graph.store).rule_lessons(owner)] == ["lesson-bg"]
    cleared = run_rules(command(owner, rules_file(tmp_path, "[]")), graph.store)
    assert cleared == {"lesson": "lesson-bg", "rules": 0}
    gone_lesson_command = command(owner, rules_file(tmp_path, json.dumps([RULE])), "gone")
    with pytest.raises(SetupError, match="no owned valid lesson"):
        run_rules(gone_lesson_command, graph.store)
