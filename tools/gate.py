"""The gate kin-commit runs at every integration: the CONTRIBUTING.md checks, in order.

With no argument it is the full gate. With ``--changed <base>`` (git-lines.json, integration.gate)
it checks only what the branch changed against ``base``: ruff, format and pyright on the touched
Python files, and the tests of the touched modules with their coverage. A change it cannot map to
modules or a known checker runs the full gate. The full gate runs
before ``kin-commit promote`` (SHIP.md, Gates).

It stops at the first failing check and exits with its code, so a red gate leaves the line
where it was.
"""

import argparse
import json
import re
import sys
import tempfile
import tomllib
from collections.abc import Sequence
from pathlib import Path
from subprocess import CalledProcessError

from anamnema import process_start

sys.path.insert(0, str(Path(__file__).parent))
import gate_scope  # noqa: E402
import layers  # noqa: E402 - a sibling tool, found once tools/ is on the path
import public_names  # noqa: E402 - a sibling tool, found once tools/ is on the path
import style_check  # noqa: E402 - a sibling tool, found once tools/ is on the path

FULL = (
    ("ruff", "check", "src", "tests", "packages"),
    ("ruff", "format", "--check", "src", "tests", "packages"),
    ("pyright",),
    ("pytest", "--cov=anamnema", "--cov=secret_tool_store", "--cov-report=term-missing", "-q"),
)
SOURCE = "src/"
TESTS = "tests/"


def _git(*arguments: str) -> str:
    return process_start.run(
        ["git", *arguments], check=True, capture_output=True, text=True, encoding="utf-8"
    ).stdout


def fork_point(base: str) -> str:
    """Where the branch left ``base``; the tree is compared with it, uncommitted work included."""
    return _git("merge-base", base, "HEAD").strip()


def changed_files(base: str) -> list[str]:
    """Include removed, renamed and untracked paths so scope cannot disappear."""
    listed = _git("diff", "--no-renames", "--name-only", "-z", fork_point(base))
    extra = _git("ls-files", "--others", "--exclude-standard", "-z")
    return sorted(set((listed + extra).split("\0")) - {""})


def focused(
    files: Sequence[str], root: Path, base: str | None = None
) -> list[tuple[str, ...]] | None:
    """The checks for ``files``; None when a change needs the full gate."""
    seeds: set[str] = set()
    extra: list[tuple[str, ...]] = []
    baseline = "tools/layers_baseline.json"
    if baseline in files and base and (root / baseline).is_file():
        old = json.loads(_git("show", f"{fork_point(base)}:{baseline}"))
        new = json.loads((root / baseline).read_text())
        # Moves git detects one-to-one (-M, never copies): status R, old path, new path.
        listed = iter(_git("diff", "-M", "--name-status", "-z", fork_point(base)).split("\0"))
        moves: dict[str, str] = {}
        for status in listed:
            if status.startswith("R"):
                source = next(listed)
                moves[next(listed)] = source
            elif status:
                next(listed)
        refusal = gate_scope.baseline_refusal(old, new, moves)
        if refusal:
            raise ValueError(f"layers baseline {refusal}")
        print("gate: layers baseline: checked by the layers ratchet", flush=True)
        files = [path for path in files if path != baseline]
    for path in files:
        if path == "pyproject.toml" and base and (root / path).is_file():
            try:
                targets = gate_scope.script_targets(
                    _git("show", f"{fork_point(base)}:{path}"), (root / path).read_text()
                )
            except CalledProcessError, tomllib.TOMLDecodeError:
                targets = None
            if targets is not None:
                print(
                    "gate: manifest: installed launcher checks"
                    if targets
                    else "gate: manifest: metadata unchanged",
                    flush=True,
                )
                seeds.update(targets)
                if targets:
                    # Check the real installed launcher, including its import target.
                    extra += [("python", "tools/check_launcher.py"), ("anamnema", "--help")]
                continue
        if (path.endswith(".md") and not path.startswith((SOURCE, "packages/"))) or path in {
            "LICENSE",
            "NOTICE",
        }:
            continue
        if (
            not path.startswith((SOURCE, TESTS))
            or not path.endswith(".py")
            or not (root / path).is_file()
            or Path(path).name == "conftest.py"
        ):
            print(f"gate: full: cannot bound the impact of {path}", flush=True)
            return None
    python = [path for path in files if path.endswith(".py") and path.startswith((SOURCE, TESTS))]
    if not python and not seeds:
        return extra
    sources = [path for path in python if path.startswith(SOURCE)]
    wrapper = "src/anamnema/__main__.py"
    if wrapper in python:
        seeds.add("anamnema.cli")
    tests = gate_scope.affected(root, [p for p in python if p != wrapper], seeds)
    if tests is None:
        print("gate: full: shared fixture or unmapped test dependency", flush=True)
        return None
    checks: list[tuple[str, ...]] = extra + (
        [
            ("ruff", "check", *python),
            ("ruff", "format", "--check", *python),
            ("pyright", *sources) if sources else ("pyright", "--version"),
        ]
        if python
        else []
    )
    if tests:
        print(f"gate: {len(tests)} affected test files (changed modules and callers)", flush=True)
        checks.append(
            (
                "pytest",
                "--cov=anamnema",
                "--cov=secret_tool_store",
                "--cov-report=",
                "--cov-fail-under=0",
                "-q",
                *tests,
            )
        )
    if wrapper in python:
        checks.append(("coverage", "run", "--append", "-m", "anamnema", "--help"))
    return checks


def added_lines(base: str, path: str) -> set[int]:
    """The line numbers ``path`` gained or changed since the branch left ``base``."""
    diff = _git("diff", "-U0", fork_point(base), "--", path)
    if not diff and path in _git(
        "ls-files", "--others", "--exclude-standard", "-z", "--", path
    ).split("\0"):
        return set(range(1, len(Path(path).read_text().splitlines()) + 1))
    lines: set[int] = set()
    for start, count in re.findall(r"^@@ [^+]*\+(\d+)(?:,(\d+))? @@", diff, re.MULTILINE):
        first = int(start)
        lines.update(range(first, first + (1 if count == "" else int(count))))
    return lines


def uncovered_changes(base: str, sources: Sequence[str]) -> dict[str, list[int]]:
    """Each touched source file's changed lines the tests left uncovered.

    The coverage floor in pyproject.toml is a total over the full suite, and a file's old
    misses are that gate's business; here only the lines this branch wrote must run.
    """
    with tempfile.TemporaryDirectory() as folder:
        report = Path(folder) / "coverage.json"
        process_start.run(
            [
                "uv",
                "run",
                "--no-sync",
                "coverage",
                "json",
                "-q",
                "--fail-under=0",
                "-o",
                str(report),
            ],
            check=True,
        )
        files = json.loads(report.read_text(encoding="utf-8"))["files"]
    found: dict[str, list[int]] = {}
    for path in sources:
        missing = set(files.get(path, {}).get("missing_lines", []))
        lines = sorted(missing & added_lines(base, path))
        if lines:
            found[path] = lines
    return found


def abstract(base: str | None, root: Path) -> int:
    """The golden rule (2026-12-07): no private name in a public file.

    The full gate reads every tracked file; ``--changed`` the lines and commit messages the
    branch wrote.
    """
    try:
        found = public_names.pattern(public_names.load_terms(public_names.list_path()))
    except FileNotFoundError as missing:
        print(f"gate: failed at public names: {missing}", flush=True)
        return 1
    if base is None:
        texts = public_names.readable(root, _git("ls-files").splitlines())
    else:
        texts: list[tuple[str, str]] = []
        for path, text in public_names.readable(root, changed_files(base)):
            written = added_lines(base, path)
            # Lines the branch did not write are blanked, so a finding keeps its real number.
            kept = [line if n in written else "" for n, line in enumerate(text.splitlines(), 1)]
            texts.append((path, "\n".join(kept)))
        texts.append(("commit messages", _git("log", "--format=%B", f"{fork_point(base)}..HEAD")))
    hits = public_names.findings(found, texts)
    for hit in hits:
        print(f"gate: private name: {hit}", flush=True)
    if hits:
        print(f"gate: failed at public names ({len(hits)} found)", flush=True)
        return 1
    print("gate: no private name", flush=True)
    return 0


def styled(root: Path) -> int:
    """The settings page's style rules (style_check.py): no inline style, no raw value outside
    the design values, no class the stylesheet does not define."""
    found = style_check.check(root)
    for finding in found:
        print(f"gate: style: {finding}", flush=True)
    if found:
        print(f"gate: failed at the page style ({len(found)} found)", flush=True)
        return 1
    print("gate: page style kept", flush=True)
    return 0


def layered(root: Path) -> int:
    """Layers that do not earn their place (layers.py): the count per file may fall, never
    rise; an improvement is recorded with ``python tools/layers.py --write``."""
    found = layers.check(root)
    for line in found:
        print(f"gate: layers: {line}", flush=True)
    if found:
        print(f"gate: failed at layers ({len(found)} lines)", flush=True)
        return 1
    print("gate: no new layer", flush=True)
    return 0


def run(checks: Sequence[tuple[str, ...]]) -> int:
    """Run every check through the project's environment; the first failure ends the gate."""
    for check in checks:
        command = ["uv", "run", "--no-sync", *check]
        print("gate:", " ".join(command), flush=True)
        code = process_start.run(command, check=False).returncode
        if code:
            print(f"gate: failed at {check[0]} (exit {code})", flush=True)
            return code
    print("gate: passed", flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """The focused gate for ``--changed <base>``, otherwise the full one."""
    parser = argparse.ArgumentParser(prog="gate")
    parser.add_argument("--changed", metavar="BASE", help="check only what changed since BASE")
    parser.add_argument(
        "--explain", action="store_true", help="print the selected checks without running them"
    )
    arguments = parser.parse_args(argv)
    if arguments.explain:
        files = changed_files(arguments.changed) if arguments.changed else []
        checks = focused(files, Path.cwd(), arguments.changed) if arguments.changed else None
        print("gate: public names, style and layers")
        for check in FULL if checks is None else checks:
            print("gate:", " ".join(check))
        return 0
    if code := abstract(arguments.changed, Path.cwd()):
        return code
    if code := styled(Path.cwd()):
        return code
    if code := layered(Path.cwd()):
        return code
    if arguments.changed is None:
        return run(FULL)
    files = changed_files(arguments.changed)
    checks = focused(files, Path.cwd(), arguments.changed)
    if checks is None:
        print("gate: the change reaches the project files; running the full gate", flush=True)
        return run(FULL)
    print(f"gate: focused on {len(files)} changed files", flush=True)
    code = run(checks)
    sources = [path for path in files if path.startswith(SOURCE) and path.endswith(".py")]
    if code or not sources or not any(check[0] == "pytest" for check in checks):
        return code
    missed = uncovered_changes(arguments.changed, sources)
    for path, lines in missed.items():
        print(f"gate: {path}: changed lines not covered: {lines}", flush=True)
    if missed:
        print("gate: failed at coverage of the changed lines", flush=True)
        return 1
    print("gate: changed lines covered", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
