"""A gate or test suite started in the foreground gets a warning before it runs.

Ported from the source project gate_check.py and gate_check_settings.py (7b8d1c9, alignment feature 4,
2026-11-28); the settings are a model of Anamnema's action policy.

Lesson-delivery fix M3 (2026-11-27). The rule "gate and suite runs go to the background" is seen in
the call itself: what runs (``hooks_targets.run_context``) and the call's own ``run_in_background``
field. So it is checked at the action, every time, and never depends on a lesson being recalled.
It is a warning, never a block.

The gate words are the aliases of one concept of the vocabulary (``code-quality-gate``), so the
memory keeps one list; ``extra`` adds the gate wrappers the concept does not name. The fast checks
(lint, typecheck) and a single test file stay allowed in the foreground.
"""

from __future__ import annotations

import re
from pathlib import Path

from anamnema.action_targets import FOLDER_OPTIONS, Target, runs
from anamnema.concepts import Vocabulary
from anamnema.setup_config import Nonempty, StrictModel


class GateCheckSettings(StrictModel):
    """Which programs count as a gate, which run inline, and the warning's words."""

    enabled: bool
    concept: Nonempty
    extra: tuple[Nonempty, ...]
    inline: tuple[Nonempty, ...]
    text: Nonempty


SUITE_RUNNERS = frozenset({"pytest", "vitest"})
TEST_FILE = re.compile(
    r"(?:^|/)(?:test_[\w-]+\.py|[\w-]+_test\.py|[\w.-]+\.(?:test|spec)\.[jt]sx?)(?:::.*)?$"
)


def foreground_gate(
    target: Target, vocabulary: Vocabulary, settings: GateCheckSettings | None
) -> str | None:
    """The warning for a gate or suite run in the foreground, or None.

    Args:
        target: The action as ``target_of`` read it.
        vocabulary: The concept list whose ``settings.concept`` names the gate words.
        settings: The check's settings; None or disabled means no check.

    Returns:
        The warning with the gate words that matched, or None.
    """
    if settings is None or not settings.enabled or target.background or not target.program:
        return None
    concept = vocabulary.concepts.get(settings.concept)
    words = (*(concept.aliases if concept else ()), *settings.extra)
    run = _without_folder_options(target.program)
    hit = {w for w in words if w not in settings.inline and runs(run, w)}
    if hit & SUITE_RUNNERS and _one_test_file(target.program):
        hit -= SUITE_RUNNERS
    if not hit:
        return None
    return settings.text.format(gates=", ".join(sorted(hit)))


def _without_folder_options(program: tuple[str, ...]) -> list[str]:
    """The run without a folder option and its value (npm --prefix X test reads npm test)."""
    options = FOLDER_OPTIONS.get(Path(program[0]).name, frozenset())
    kept: list[str] = []
    skip = False
    for token in program:
        if skip:
            skip = False
        elif token in options:
            skip = True
        else:
            kept.append(token)
    return kept


def _one_test_file(program: tuple[str, ...]) -> bool:
    """Whether the run names exactly one test file and no folder: that may run inline."""
    paths = [token for token in program if "/" in token or token.endswith((".py", ".ts", ".js"))]
    files = [token for token in paths if TEST_FILE.search(token)]
    return len(files) == 1 and len(paths) == 1
