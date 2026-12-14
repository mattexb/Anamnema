"""The gate kin-commit runs at every integration: the CONTRIBUTING.md checks, scoped to a change.

``--changed <base>`` (git-lines.json, integration.gate) checks only what the branch changed
against ``base``: ruff, format and pyright on the touched Python files, and the tests the change
reaches with their coverage. The whole suite is never run, for any reason. A gate with no base, a
base git cannot resolve, an input it cannot tie to tests, or a selection that comes to every test
file is refused before any test runs, naming what it could not bound. ``--explain`` prints the
selection and its reasons and runs nothing.

Every run writes a small evidence record (base, fork point, HEAD, the candidate's content
identity, the selection with its reasons, every command and its exit) under ``build/gate/``. A
run whose inputs change while it runs fails.

It stops at the first failing check and exits with its code, so a red gate leaves the line
where it was.
"""

import argparse
import json
import os
import re
import sys
import tempfile
import time
import tomllib
from collections.abc import Sequence
from pathlib import Path
from subprocess import CalledProcessError
from typing import Any

from anamnema import process_start

sys.path.insert(0, str(Path(__file__).parent))
import gate_scope  # noqa: E402
import layers  # noqa: E402 - a sibling tool, found once tools/ is on the path
import public_names  # noqa: E402 - a sibling tool, found once tools/ is on the path
import style_check  # noqa: E402 - a sibling tool, found once tools/ is on the path

SOURCE = "src/"
TESTS = "tests/"
EVIDENCE = Path("build") / "gate"
REFUSED = 2


class Refused(Exception):
    """The gate cannot bound the change; the message names why and nothing has run."""


def _git(*arguments: str, environment: dict[str, str] | None = None) -> str:
    return process_start.run(
        ["git", *arguments],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=environment,
    ).stdout


def fork_point(base: str) -> str:
    """Where the branch left ``base``; the tree is compared with it, uncommitted work included."""
    return _git("merge-base", base, "HEAD").strip()


def trusted(base: str | None) -> str:
    """The fork point of a base git resolves to a commit HEAD shares history with."""
    if not base:
        raise Refused("no base: the gate checks a change, never the whole suite")
    try:
        _git("rev-parse", "--verify", "--quiet", f"{base}^{{commit}}")
        return fork_point(base)
    except CalledProcessError:
        raise Refused(f"base {base!r} is not a commit HEAD shares history with") from None


def changed_files(base: str) -> list[str]:
    """Include removed, renamed and untracked paths so scope cannot disappear."""
    listed = _git("diff", "--no-renames", "--name-only", "-z", fork_point(base))
    extra = _git("ls-files", "--others", "--exclude-standard", "-z")
    return sorted(set((listed + extra).split("\0")) - {""})


def identity() -> dict[str, str]:
    """The candidate's content: the working tree as git would store it (staged, unstaged,
    deleted and untracked non-ignored files alike), and the index as it stands."""
    with tempfile.TemporaryDirectory() as folder:
        scratch = {**os.environ, "GIT_INDEX_FILE": str(Path(folder) / "index")}
        _git("read-tree", "HEAD", environment=scratch)
        _git("add", "--all", "--", ".", environment=scratch)
        worktree = _git("write-tree", environment=scratch).strip()
    return {"worktree": worktree, "index": _git("write-tree").strip()}


def _baseline_scope(files: list[str], root: Path, base: str) -> list[str]:
    """Check a layers baseline change by its own rule and take it out of the files."""
    baseline = "tools/layers_baseline.json"
    if baseline not in files or not (root / baseline).is_file():
        return files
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
    return [path for path in files if path != baseline]


def focused(
    files: Sequence[str], root: Path, base: str
) -> tuple[list[tuple[str, ...]], gate_scope.Selection]:
    """The checks for ``files`` and the selection behind them; Refused when an input cannot be
    tied to tests or the selection is every test file."""
    files = _baseline_scope(list(files), root, base)
    if "pyproject.toml" in files and "uv.lock" in files:
        try:
            fork = fork_point(base)
            version_only = gate_scope.release_version_only(
                (_git("show", f"{fork}:pyproject.toml"), _git("show", f"{fork}:uv.lock")),
                ((root / "pyproject.toml").read_text(), (root / "uv.lock").read_text()),
            )
        except CalledProcessError, OSError, tomllib.TOMLDecodeError:
            version_only = False
        if version_only:
            print("gate: matching project version bump; no dependency changes", flush=True)
            files = [path for path in files if path not in {"pyproject.toml", "uv.lock"}]
    seeds: dict[str, str] = {}
    extra: list[tuple[str, ...]] = []
    unbounded: list[str] = []
    for path in files:
        if path == "pyproject.toml" and (root / path).is_file():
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
                seeds.update(dict.fromkeys(targets, path))
                if targets:
                    # Check the real installed launcher, including its import target.
                    extra += [("python", "tools/check_launcher.py"), ("anamnema", "--help")]
                continue
            unbounded.append(f"{path}: a dependency or build change reaches every module")
            continue
        if (path.endswith(".md") and not path.startswith((SOURCE, "packages/"))) or path in {
            "LICENSE",
            "NOTICE",
        }:
            continue
        if path.startswith(SOURCE) and not path.endswith(".py"):
            names = gate_scope.readers(root, path)
            if not names:
                unbounded.append(f"{path}: no source module names this file")
            seeds.update(dict.fromkeys(names, path))
            continue
        if not path.startswith((SOURCE, TESTS, "tools/")) or not path.endswith(".py"):
            unbounded.append(f"{path}: no rule ties this file to tests")
    python = [path for path in files if path.endswith(".py") and path.startswith((SOURCE, TESTS))]
    tools = [path for path in files if path.endswith(".py") and path.startswith("tools/")]
    wrapper = "src/anamnema/__main__.py"
    if wrapper in python:
        seeds["anamnema.cli"] = wrapper
    deleted = [path for path in python + tools if not (root / path).is_file()]
    lines = {
        path: None if path in deleted else added_lines(base, path, removals=True)
        for path in python + tools
        if path != wrapper
    }
    selection = gate_scope.affected(root, lines, seeds, deleted)
    unbounded += selection.unresolved
    if selection.tests and len(selection.tests) >= selection.total:
        unbounded.append(
            f"the selection is all {selection.total} test files: the whole suite, not a bound"
        )
    if unbounded:
        raise Refused("\n".join(unbounded))
    linted = [path for path in python + tools if (root / path).is_file()]
    sources = [path for path in linted if path.startswith(SOURCE)]
    checks: list[tuple[str, ...]] = extra + (
        [
            ("ruff", "check", *linted),
            ("ruff", "format", "--check", *linted),
            ("pyright", *sources) if sources else ("pyright", "--version"),
        ]
        if linted
        else []
    )
    if selection.tests:
        print(f"gate: {len(selection.tests)} affected test files", flush=True)
        checks.append(
            (
                "pytest",
                "--cov=anamnema",
                "--cov=secret_tool_store",
                "--cov-report=",
                "--cov-fail-under=0",
                "-q",
                *selection.tests,
            )
        )
    if wrapper in python:
        checks.append(("coverage", "run", "--append", "-m", "anamnema", "--help"))
    return checks, selection


def added_lines(base: str, path: str, removals: bool = False) -> set[int]:
    """The line numbers ``path`` gained or changed since the branch left ``base``; with
    ``removals``, also the two lines around each place lines were only taken out."""
    diff = _git("diff", "-U0", fork_point(base), "--", path)
    if not diff and path in _git(
        "ls-files", "--others", "--exclude-standard", "-z", "--", path
    ).split("\0"):
        return set(range(1, len(Path(path).read_text().splitlines()) + 1))
    lines: set[int] = set()
    for start, count in re.findall(r"^@@ [^+]*\+(\d+)(?:,(\d+))? @@", diff, re.MULTILINE):
        first = int(start)
        lines.update(range(first, first + (1 if count == "" else int(count))))
        if removals and count == "0":
            lines.update((first, first + 1))
    return lines


def uncovered_changes(base: str, sources: Sequence[str]) -> dict[str, list[int]]:
    """Each touched source file's changed lines the selected tests left uncovered."""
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


def abstract(base: str, root: Path) -> int:
    """The golden rule (2026-12-07): no private name in a public file, in the lines and commit
    messages the branch wrote."""
    try:
        found = public_names.pattern(public_names.load_terms(public_names.list_path()))
    except FileNotFoundError as missing:
        print(f"gate: failed at public names: {missing}", flush=True)
        return 1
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


def run(checks: Sequence[tuple[str, ...]], record: list[dict[str, Any]]) -> int:
    """Run every check through the project's environment; the first failure ends the gate."""
    for check in checks:
        command = ["uv", "run", "--no-sync", *check]
        print("gate:", " ".join(command), flush=True)
        code = process_start.run(command, check=False).returncode
        record.append({"command": command, "exit": code})
        if code:
            print(f"gate: failed at {check[0]} (exit {code})", flush=True)
            return code
    print("gate: passed", flush=True)
    return 0


def keep(evidence: dict[str, Any]) -> Path:
    """Write the run's evidence record whole, or not at all."""
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    path = EVIDENCE / f"{stamp}-{evidence['head'][:12]}.json"
    partial = path.with_suffix(".part")
    partial.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)
    print(f"gate: evidence {path}", flush=True)
    return path


def _checked(
    base: str, root: Path, checks: list[tuple[str, ...]], record: list[dict[str, Any]]
) -> int:
    """The repository checks, the selected checks and the changed lines' coverage."""
    for name, code in (
        ("public names", abstract(base, root)),
        ("style", styled(root)),
        ("layers", layered(root)),
    ):
        record.append({"command": [name], "exit": code})
        if code:
            return code
    if code := run(checks, record):
        return code
    sources = [p for p in changed_files(base) if p.startswith(SOURCE) and p.endswith(".py")]
    if not sources or not any(check[0] == "pytest" for check in checks):
        return 0
    missed = uncovered_changes(base, sources)
    for path, lines in missed.items():
        print(f"gate: {path}: changed lines not covered: {lines}", flush=True)
    record.append({"command": ["changed-line coverage"], "exit": int(bool(missed))})
    if missed:
        print("gate: failed at coverage of the changed lines", flush=True)
        return 1
    print("gate: changed lines covered", flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """The gate for ``--changed <base>``; refused without a bounded change."""
    parser = argparse.ArgumentParser(prog="gate")
    parser.add_argument("--changed", metavar="BASE", help="check only what changed since BASE")
    parser.add_argument(
        "--explain", action="store_true", help="print the selection and its reasons; run nothing"
    )
    arguments = parser.parse_args(argv)
    root = Path.cwd()
    try:
        fork = trusted(arguments.changed)
        base: str = arguments.changed
        before = identity()
        files = changed_files(base)
        checks, selection = focused(files, root, base)
    except Refused as refusal:
        for line in str(refusal).splitlines():
            print(f"gate: unbounded: {line}", flush=True)
        print("gate: refused before any test ran", flush=True)
        # The bounded invocation the repository declares (git-lines.json, integration.gate).
        declared = root / "git-lines.json"
        if declared.is_file():
            lines = json.loads(declared.read_text(encoding="utf-8"))
            print(f"gate: the bounded run is: {' '.join(lines['integration']['gate'])}")
        return REFUSED
    print(f"gate: focused on {len(files)} changed files", flush=True)
    for test, reasons in selection.tests.items():
        print(f"gate: select {test}: {', '.join(reasons)}", flush=True)
    if arguments.explain:
        print("gate: public names, style and layers")
        for check in checks:
            print("gate:", " ".join(check))
        return 0
    evidence: dict[str, Any] = {
        "base": base,
        "fork_point": fork,
        "head": _git("rev-parse", "HEAD").strip(),
        "candidate": before,
        "selection": selection.tests,
        "commands": [],
    }
    code = _checked(base, root, checks, evidence["commands"])
    if identity() != before:
        print("gate: failed: the inputs changed while the gate ran", flush=True)
        code = code or 1
    evidence["exit"] = code
    keep(evidence)
    return code


if __name__ == "__main__":
    sys.exit(main())
