"""
The foreground-gate warning.

The gate runs are real ones the owner had to background by hand; the gate words come from the
shipped concept list and config, plus runners of the user's own (``run_gates.py``, ``./check``)
named in the setting, as an installed user would."""

from __future__ import annotations

from anamnema.action_hook import action_hook_policy
from anamnema.action_targets import target_of
from anamnema.concepts import load_vocabulary
from anamnema.gate_check import foreground_gate

APP = "/srv/work/app"
TOOLS = "/srv/work/tools"
ROBOT = "/srv/work/robot"


def _warn(config: object, command: str, cwd: str, background: bool = False) -> str | None:
    del config
    vocabulary = load_vocabulary()
    tool_input = {"command": command, "run_in_background": background}
    shipped = action_hook_policy().foreground_gate
    own = shipped.model_copy(update={"extra": (*shipped.extra, "run_gates.py", "./check")})
    return foreground_gate(target_of("Bash", tool_input, cwd), vocabulary, own)


def test_recorded_foreground_gate_runs_are_warned(config: None = None) -> None:
    for command, cwd in (
        (f"env -C {TOOLS} ./check --changed", APP),
        (f"env -C {APP} uv run pytest tests/memory -q", APP),
        ("python3 build/run_gates.py --only python,docs", ROBOT),
        ('bash -c "python3 build/run_gates.py --only tester 2>&1 | tail -20"', ROBOT),
        (f"npm --prefix {ROBOT}/frontend test", APP),
    ):
        warning = _warn(config, command, cwd)
        assert warning is not None, command
        assert "run_in_background" in warning


def test_the_same_runs_in_the_background_are_not_warned(config: None = None) -> None:
    assert _warn(config, f"env -C {TOOLS} ./check --changed", APP, background=True) is None
    assert _warn(config, "python3 build/run_gates.py --only python", ROBOT, background=True) is None


def test_lint_typecheck_and_one_test_file_run_inline(config: None = None) -> None:
    assert _warn(config, "uv run ruff check src/tools/hooks.py", TOOLS) is None
    assert _warn(config, "uv run pyright src/tools/hooks.py", TOOLS) is None
    assert _warn(config, "uv run pytest -q tests/consolidate/test_gate_check.py", TOOLS) is None
    assert _warn(config, "uv run pytest -q tests/consolidate", TOOLS) is not None


def test_plain_commands_and_a_missing_setting_bring_nothing(config: None = None) -> None:
    assert _warn(config, "git status", TOOLS) is None
    assert _warn(config, "cat check.txt", TOOLS) is None
    vocabulary = load_vocabulary()
    target = target_of("Bash", {"command": "./check"}, TOOLS)
    assert foreground_gate(target, vocabulary, None) is None


def test_a_gate_word_in_the_arguments_is_not_a_gate_run(config: None = None) -> None:
    """2026-11-28, live: a grep pattern, a --reason and a python -c string named gates."""
    for command in (
        'grep -n "pytest" SHIP.md',
        'memtool lesson --id x --reason "the run before ./check --changed"',
        "python3 -c \"print('./check pytest vitest')\"",
        "echo npm test",
    ):
        assert _warn(config, command, TOOLS) is None, command
    assert _warn(config, "uv run --extra reranker pytest -q", TOOLS) is not None
    assert _warn(config, "python3 -m pytest -q", TOOLS) is not None
    # c010 of the replay: python's own switch before the gate script.
    assert _warn(config, "uv run python -B run_gates.py --changed", ROBOT) is not None
    assert _warn(config, "python3 -B -m pytest -q", TOOLS) is not None


def test_a_disabled_check_gives_no_warning() -> None:
    """Anamnema keeps the settings in the action policy."""
    off = action_hook_policy().foreground_gate.model_copy(update={"enabled": False})
    target = target_of("Bash", {"command": "uv run pytest -q"}, TOOLS)
    assert foreground_gate(target, load_vocabulary(), off) is None
