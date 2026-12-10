"""The gate kin-commit runs at every integration: the CONTRIBUTING.md checks, in order.

With no argument it is the full gate. With ``--changed <base>`` (git-lines.json, integration.gate)
it checks only what the branch changed against ``base``: ruff, format and pyright on the touched
Python files, and the tests of the touched modules with their coverage. A change it cannot map to
modules (the project files, tools/, packaged data) runs the full gate. The full gate runs again
before ``kin-commit promote`` (SHIP.md, Gates).

It stops at the first failing check and exits with its code, so a red gate leaves the line
where it was.
"""

import argparse
import contextlib
import fcntl
import json
import re
import sys
import tempfile
from collections.abc import Generator, Sequence
from pathlib import Path
from typing import cast

from anamnema import process_start

sys.path.insert(0, str(Path(__file__).parent))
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
WIDENING = ("pyproject.toml", "uv.lock", "tools/", "packages/")


def _git(*arguments: str) -> str:
    return process_start.run(
        ["git", *arguments], check=True, capture_output=True, text=True, encoding="utf-8"
    ).stdout


def fork_point(base: str) -> str:
    """Where the branch left ``base``; the tree is compared with it, uncommitted work included."""
    return _git("merge-base", base, "HEAD").strip()


def changed_files(base: str) -> list[str]:
    """The files the branch changed since it left ``base``, deletions left out."""
    listed = _git("diff", "--name-only", "--diff-filter=d", fork_point(base))
    return [line for line in listed.splitlines() if line]


RECEIPTS = "anamnema-gate-receipts.json"
LOCK = "anamnema-gate.lock"
KEPT_RECEIPTS = 50


def candidate(base: str) -> dict[str, str] | None:
    """The exact tree a focused gate checks, its fork point and its mode; None unless certain.

    Certain only when the checkout is the index exactly: nothing unstaged and nothing untracked
    (an untracked helper can make a test pass and still not ship). The tree is the index's,
    staged changes included, never HEAD's.
    """
    status = _git("status", "--porcelain", "--untracked-files=all")
    if any(line.startswith("??") or line[1:2] != " " for line in status.splitlines()):
        return None
    return {"tree": _git("write-tree").strip(), "base": fork_point(base), "mode": "changed"}


def receipts_file() -> Path:
    """Git's common folder, shared by every worktree of the clone and never committed."""
    return Path(_git("rev-parse", "--path-format=absolute", "--git-common-dir").strip()) / RECEIPTS


def receipts() -> list[dict[str, str]]:
    """The recorded passing runs; an unreadable file counts as none, so the gate runs."""
    try:
        found: object = json.loads(receipts_file().read_text(encoding="utf-8"))
    except OSError, ValueError:
        return []
    if not isinstance(found, list):
        return []
    return [
        {str(key): str(value) for key, value in cast(dict[object, object], entry).items()}
        for entry in cast(list[object], found)
        if isinstance(entry, dict)
    ]


def record(entry: dict[str, str], passed: bool) -> None:
    """Drop ``entry``'s receipt, and keep a new one when it ``passed``; other keys stay.

    The newest ``KEPT_RECEIPTS`` are kept.
    """
    kept = [old for old in receipts() if old != entry]
    if passed:
        kept = [*kept[-(KEPT_RECEIPTS - 1) :], entry]
    receipts_file().write_text(json.dumps(kept, indent=1) + "\n", encoding="utf-8")


@contextlib.contextmanager
def receipt_lock() -> Generator[None]:
    """Hold the clone's gate lock: one focused gate at a time across every worktree.

    A receipt is decided, the gate run and the receipt written under one hold, so no worktree
    writes back a list it read before another withdrew a pass. Closing the file releases the
    lock, on an interrupt too.
    """
    path = receipts_file().with_name(LOCK)
    with path.open("a", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"gate: another focused gate holds {path}; waiting for it", flush=True)
            fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def focused_gate(base: str, reuse: bool) -> int:
    """The focused gate; a receipt is written only when the exact candidate passed unchanged.

    With ``reuse`` (the integration gate) the candidate must be certain: a dirty checkout, or
    one that changes while the gate runs, fails with the reason, since the caller reads only
    the exit status. A receipt matching its tree, fork point and mode stands for the run. Any
    run that does execute first drops that key's receipt, so a failed or interrupted run never
    leaves an older pass to be reused. A local run without ``reuse`` may run dirty and
    certifies nothing. All of it happens under ``receipt_lock``.
    """
    with receipt_lock():
        return decided_run(base, reuse)


def decided_run(base: str, reuse: bool) -> int:
    """``focused_gate``'s decision, run and receipt, with the clone's gate lock held."""
    before = candidate(base)
    if reuse and before is None:
        print(
            "gate: the checkout is not exactly the index; stage everything or clean it", flush=True
        )
        return 1
    if reuse and before is not None and before in receipts():
        print(
            f"gate: tree {before['tree'][:12]} already passed against {before['base'][:12]}; "
            "not run again",
            flush=True,
        )
        return 0
    if before is not None:
        record(before, passed=False)
    code = checked(base)
    unchanged = before is not None and candidate(base) == before
    if code == 0 and unchanged and before is not None:
        record(before, passed=True)
    if code == 0 and reuse and not unchanged:
        print("gate: the candidate changed while the gate ran; nothing certified", flush=True)
        return 1
    return code


def module_of(path: str) -> str:
    """``src/anamnema/a/b.py`` as ``anamnema.a.b``."""
    return path.removeprefix(SOURCE).removesuffix(".py").replace("/", ".")


def imports(text: str, module: str) -> bool:
    """Whether a test file's text imports ``module``, by its dotted name or from its package."""
    if re.search(rf"\b{re.escape(module)}\b", text):
        return True
    parent, _, leaf = module.rpartition(".")
    return bool(re.search(rf"from {re.escape(parent)} import [^\n]*\b{re.escape(leaf)}\b", text))


def focused(files: Sequence[str], root: Path) -> list[tuple[str, ...]] | None:
    """The checks for ``files``; None when a change needs the full gate."""
    if any(path.startswith(WIDENING) for path in files):
        return None
    if any(path.startswith(SOURCE) and not path.endswith(".py") for path in files):
        return None
    python = [path for path in files if path.endswith(".py") and path.startswith((SOURCE, TESTS))]
    if not python:
        return []
    sources = [path for path in python if path.startswith(SOURCE)]
    modules = [module_of(path) for path in sources]
    tests = sorted(
        {path for path in python if path.startswith(TESTS)}
        | {
            str(test.relative_to(root))
            for test in (root / TESTS).rglob("test_*.py")
            if any(imports(test.read_text(encoding="utf-8"), module) for module in modules)
        }
    )
    checks: list[tuple[str, ...]] = [
        ("ruff", "check", *python),
        ("ruff", "format", "--check", *python),
        ("pyright", *sources) if sources else ("pyright", "--version"),
    ]
    if tests:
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
    return checks


def added_lines(base: str, path: str) -> set[int]:
    """The line numbers ``path`` gained or changed since the branch left ``base``."""
    diff = _git("diff", "-U0", fork_point(base), "--", path)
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
        "--reuse",
        action="store_true",
        help="with --changed: skip the run when this exact tree already passed against BASE",
    )
    arguments = parser.parse_args(argv)
    if arguments.reuse and arguments.changed is None:
        parser.error("--reuse needs --changed: the full gate always runs")
    if arguments.changed is not None:
        return focused_gate(arguments.changed, arguments.reuse)
    if code := common_checks(None):
        return code
    return run(FULL)


def common_checks(base: str | None) -> int:
    """The names, style and layers checks every gate runs first."""
    if code := abstract(base, Path.cwd()):
        return code
    if code := styled(Path.cwd()):
        return code
    return layered(Path.cwd())


def checked(base: str) -> int:
    """The focused gate for what changed since ``base``; the full one when the change is wide."""
    if code := common_checks(base):
        return code
    files = changed_files(base)
    checks = focused(files, Path.cwd())
    if checks is None:
        print("gate: the change reaches the project files; running the full gate", flush=True)
        return run(FULL)
    print(f"gate: focused on {len(files)} changed files", flush=True)
    code = run(checks)
    sources = [path for path in files if path.startswith(SOURCE) and path.endswith(".py")]
    if code or not sources or not any(check[0] == "pytest" for check in checks):
        return code
    missed = uncovered_changes(base, sources)
    for path, lines in missed.items():
        print(f"gate: {path}: changed lines not covered: {lines}", flush=True)
    if missed:
        print("gate: failed at coverage of the changed lines", flush=True)
        return 1
    print("gate: changed lines covered", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
