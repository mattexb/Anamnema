"""Ported from the source project tests/consolidate/test_lesson_rules.py (7b8d1c9, alignment feature 4).

Match rules decide by fit, by code (lesson-delivery fix M4, 2026-11-27); the graph reads and
writes are tested on Anamnema's LessonRoads.
"""

from __future__ import annotations

import json

from anamnema.action_targets import target_of
from anamnema.lesson_rules import fitting, matches, parse_rules

APP = "/srv/work/app"
TOOLS = "/srv/work/tools"
ROBOT = "/srv/work/robot"
BACKGROUND_RULE = {
    "route": 0,
    "tools": ["Bash"],
    "programs": ["./check", "run_gates.py", "pytest"],
    "background": False,
    "proven_by": ["c001"],
}


def _bash(command: str, cwd: str = APP, background: bool = False):
    return target_of("Bash", {"command": command, "run_in_background": background}, cwd)


def test_the_background_rule_fits_a_foreground_gate_and_nothing_else() -> None:
    (rule,) = parse_rules([BACKGROUND_RULE])
    assert matches(rule, "Bash", _bash(f"env -C {TOOLS} ./check --changed"))
    assert matches(rule, "Bash", _bash("python3 build/run_gates.py --only python", ROBOT))
    assert not matches(rule, "Bash", _bash(f"env -C {TOOLS} ./check", background=True))
    assert not matches(rule, "Bash", _bash("env | grep PATH"))
    assert not matches(rule, "Edit", _bash("./check", TOOLS))


def test_folder_and_file_conditions() -> None:
    robot_ssh = {"route": 1, "programs": ["ssh"], "folder_has": ["robot"], "proven_by": ["c033"]}
    (rule,) = parse_rules(json.dumps([robot_ssh]))
    assert matches(rule, "Bash", _bash("ssh -i ~/.ssh/k pi@192.0.2.10 uptime", ROBOT))
    assert not matches(rule, "Bash", _bash("ssh ops@198.51.100.20 uptime", APP))
    sqlite = {"route": 0, "tools": ["Edit"], "file_suffix": [".ts"], "proven_by": ["c020"]}
    (edit,) = parse_rules([sqlite])
    target = target_of("Edit", {"file_path": f"{ROBOT}/backend/x.ts"}, ROBOT)
    assert matches(edit, "Edit", target)


def test_a_program_is_where_the_run_starts_and_args_anywhere_after() -> None:
    # 2026-11-28: a --reason naming ./check fitted the background lesson's rule.
    (gate,) = parse_rules([{"route": 0, "programs": ["./check"], "proven_by": ["c001"]}])
    assert not matches(gate, "Bash", _bash('memtool lesson --reason "before ./check"'))
    quiet = {"route": 0, "programs": ["pytest"], "args_any": ["-q"], "proven_by": ["c2"]}
    (rule,) = parse_rules([quiet])
    assert matches(rule, "Bash", _bash("uv run pytest tests -q"))
    assert not matches(rule, "Bash", _bash("uv run pytest tests"))


def test_a_rule_with_no_condition_never_fits() -> None:
    (rule,) = parse_rules([{"route": 0, "tools": ["Bash"], "proven_by": ["c1"]}])
    assert not matches(rule, "Bash", _bash("ls"))


def test_only_proven_rules_take_the_live_path() -> None:
    unproven = {**BACKGROUND_RULE, "proven_by": []}
    lessons = [
        {"id": "lesson-bg", "match_rules": [BACKGROUND_RULE]},
        {"id": "lesson-new", "match_rules": json.dumps([unproven])},
        {"id": "lesson-none"},
    ]
    target = _bash(f"env -C {TOOLS} ./check")
    assert fitting(lessons, "Bash", target) == {"lesson-bg": [0]}
    assert fitting(lessons, "Bash", target, proven_only=False) == {
        "lesson-bg": [0],
        "lesson-new": [0],
    }


def test_unreadable_rules_are_skipped_never_an_error() -> None:
    assert parse_rules("not json") == []
    assert parse_rules({"route": 0}) == []
    assert parse_rules([{"programs": ["x"]}, "junk"]) == []


def test_a_field_that_is_not_a_list_holds_no_words() -> None:
    (rule,) = parse_rules([{"route": 0, "programs": "pytest", "args_any": ["-q"]}])
    assert rule.programs == ()
    assert rule.args_any == ("-q",)


def test_wrappers_ending_at_a_separator_or_setting_variables_are_read_through() -> None:
    assert _bash("sudo -u aura -- pytest -q").program[0] == "pytest"
    assert _bash(f"env -C {TOOLS} PYTHONPATH=src pytest -q").program[0] == "pytest"
    assert _bash(f"env -C {TOOLS} PYTHONPATH=src pytest -q").folder == TOOLS
