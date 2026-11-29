"""Match rules: a lesson comes before an action because a rule says it fits, not by strength.

Ported from the source project lesson_rules.py (7b8d1c9, alignment feature 4, 2026-11-28).

Lesson-delivery fix M4 (room public-memory, 2026-11-27). Each rule belongs to one route of a lesson
and is matched, by code and with no model, against what the action really is
(``hooks_targets.target_of``: the tool, the program and its arguments, the folder, the file, the
background flag). A rule whose lesson matches comes before every such action, whatever its
strength, outside the capped selection and the per-window limits. A rule enters that path only
once a recorded test case has hit it (``proven_by``); until then its lesson stays in the capped
selection. Rules are kept on the lesson apart from its judged fields (``match_rules``), so writing
one never makes a new lesson version.

A rule is a JSON object; every field it has must hold, and a missing field holds for anything:
  tools        tool names, e.g. ["Bash"]
  programs     words the run starts with (hooks_targets.runs), any of them; never its arguments
  args_any     further words of which at least one must stand whole there
  folder_has   substrings of which one must be in the folder the action runs in
  file_suffix  file endings, e.g. [".py"], of which the action's file must have one
  background   true or false: the call's run_in_background must be this
  proven_by    recorded test case ids that hit the rule
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, cast

from anamnema.action_targets import Target, runs


@dataclass(frozen=True)
class Rule:
    """One route's match rule."""

    route: int
    tools: tuple[str, ...] = ()
    programs: tuple[str, ...] = ()
    args_any: tuple[str, ...] = ()
    folder_has: tuple[str, ...] = ()
    file_suffix: tuple[str, ...] = ()
    background: bool | None = None
    proven_by: tuple[str, ...] = ()

    @property
    def proven(self) -> bool:
        """Whether a recorded test case has hit this rule."""
        return bool(self.proven_by)


def parse_rules(raw: object) -> list[Rule]:
    """The rules stored on a lesson (a JSON list, or its text); an unreadable entry is skipped.

    Args:
        raw: The lesson's ``match_rules`` value.

    Returns:
        The readable rules.
    """
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return []
    if not isinstance(raw, list):
        return []
    rules: list[Rule] = []
    for entry in cast(list[object], raw):
        item = cast(dict[str, Any], entry) if isinstance(entry, dict) else {}
        if not isinstance(item.get("route"), int):
            continue
        rules.append(
            Rule(
                route=int(item["route"]),
                tools=_words(item, "tools", lower=False),
                programs=_words(item, "programs"),
                args_any=_words(item, "args_any"),
                folder_has=_words(item, "folder_has", lower=False),
                file_suffix=_words(item, "file_suffix"),
                background=cast(bool, item["background"])
                if isinstance(item.get("background"), bool)
                else None,
                proven_by=_words(item, "proven_by", lower=False),
            )
        )
    return rules


def matches(rule: Rule, tool: str, target: Target) -> bool:
    """Whether every field of the rule holds for this action.

    Args:
        rule: The rule.
        tool: The tool name of the call.
        target: The action as ``target_of`` read it.

    Returns:
        True when the rule fits the action.
    """
    run = " ".join(target.program).lower()
    checks = (
        not rule.tools or tool in rule.tools,
        # The program where the run starts, never a word inside its arguments (2026-11-28).
        not rule.programs or any(runs(target.program, w) for w in rule.programs),
        not rule.args_any or any(_whole(w).search(run) for w in rule.args_any),
        not rule.folder_has or any(part in target.folder for part in rule.folder_has),
        not rule.file_suffix or target.file.lower().endswith(rule.file_suffix),
        rule.background is None or rule.background == target.background,
    )
    has_condition = any((rule.programs, rule.args_any, rule.folder_has, rule.file_suffix))
    return has_condition and all(checks)


def fitting(
    lessons: list[dict[str, Any]], tool: str, target: Target, proven_only: bool = True
) -> dict[str, list[int]]:
    """The lessons with a rule that fits this action, and the routes whose rules fit.

    Args:
        lessons: Lessons with their ``match_rules`` (``id`` and ``match_rules`` are enough).
        tool: The tool name of the call.
        target: The action as ``target_of`` read it.
        proven_only: Only rules a recorded test case has hit (the live path).

    Returns:
        Lesson id to the indexes of its fitting routes.
    """
    found: dict[str, list[int]] = {}
    for lesson in lessons:
        for rule in parse_rules(lesson.get("match_rules")):
            if proven_only and not rule.proven:
                continue
            if matches(rule, tool, target):
                found.setdefault(str(lesson["id"]), []).append(rule.route)
    return found


def _words(item: dict[str, Any], key: str, lower: bool = True) -> tuple[str, ...]:
    value: object = item.get(key) or []
    if not isinstance(value, list):
        return ()
    words = [str(v) for v in cast(list[object], value) if str(v)]
    return tuple(w.lower() if lower else w for w in words)


def _whole(word: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![\w-]){re.escape(word)}(?![\w-])")
