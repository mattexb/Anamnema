"""Layers that do not earn their place, ratcheted: the counts may fall, never rise.

Code grows layers nobody needs: a function that only forwards a call, a small helper with one
caller, a module cut out of another for one importer. A fixed limit would force bad cuts, since
some are right (an entry point, a protocol method, a seam for tests). So they are counted per
file, and a file may lose them but never gain one without the baseline being rewritten on purpose.

Rules, per ``<file>::<rule>``:

- ``pass-through``: a function whose whole body (its docstring aside) is one call, returned or
  made, with no decorator;
- ``single-caller``: a function of at most ``SMALL_LINES`` lines whose name appears once
  elsewhere in the tree;
- ``one-importer``: a module of the tree that exactly one other module imports.

Usage::

    python tools/layers.py            check against the baseline
    python tools/layers.py --write    record the counts as the new baseline
"""

import argparse
import ast
import collections
import json
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

ROOTS = ("src", "tests", "tools", "packages")
BASELINE = Path("tools/layers_baseline.json")
# The size under which a helper with one caller is counted: a longer one usually earns its name.
SMALL_LINES = 8

Function = ast.FunctionDef | ast.AsyncFunctionDef


def python_files(root: Path) -> Iterator[Path]:
    """Every Python file under the roots, in a stable order."""
    for name in ROOTS:
        yield from sorted((root / name).rglob("*.py"))


def _body(node: Function) -> list[ast.stmt]:
    body = node.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        return body[1:]
    return body


def passes_through(node: Function) -> bool:
    """Whether the function's whole body is one call, returned or made."""
    body = _body(node)
    if node.decorator_list or len(body) != 1:
        return False
    only = body[0]
    return isinstance(only, (ast.Return, ast.Expr)) and isinstance(only.value, ast.Call)


def _module_name(path: Path, root: Path) -> str:
    parts = list(path.relative_to(root).with_suffix("").parts)
    if parts and parts[0] in ("src", "tools"):
        parts = parts[1:]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _parsed(root: Path) -> dict[Path, ast.Module]:
    trees: dict[Path, ast.Module] = {}
    for path in python_files(root):
        try:
            trees[path] = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
    return trees


def _references(
    trees: dict[Path, ast.Module], root: Path
) -> tuple[collections.Counter[str], dict[str, set[str]]]:
    """How often each name is used, and which modules import each module or name."""
    names: collections.Counter[str] = collections.Counter()
    importers: dict[str, set[str]] = collections.defaultdict(set)
    for path, tree in trees.items():
        own = _module_name(path, root)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                names[node.id] += 1
            elif isinstance(node, ast.Attribute):
                names[node.attr] += 1
            elif isinstance(node, ast.ImportFrom) and node.module:
                importers[node.module].add(own)
                for alias in node.names:
                    importers[f"{node.module}.{alias.name}"].add(own)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    importers[alias.name].add(own)
    return names, importers


def _function_counts(
    key: str, tree: ast.Module, names: collections.Counter[str]
) -> collections.Counter[str]:
    counts: collections.Counter[str] = collections.Counter()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if passes_through(node):
            counts[f"{key}::pass-through"] += 1
        lines = (node.end_lineno or node.lineno) - node.lineno + 1
        once = names[node.name] == 1 and not node.name.startswith("__")
        if once and lines <= SMALL_LINES and not node.decorator_list:
            counts[f"{key}::single-caller"] += 1
    return counts


def measure(root: Path) -> collections.Counter[str]:
    """The three counts per ``<file>::<rule>``."""
    trees = _parsed(root)
    names, importers = _references(trees, root)
    counts: collections.Counter[str] = collections.Counter()
    for path, tree in trees.items():
        counts.update(_function_counts(path.relative_to(root).as_posix(), tree, names))
    for path in trees:
        name = _module_name(path, root)
        users = {user for user in importers.get(name, set()) if user != name}
        if len(users) == 1 and path.name != "__main__.py":
            counts[f"{path.relative_to(root).as_posix()}::one-importer"] += 1
    return counts


def compare(
    current: collections.Counter[str], baseline: dict[str, int]
) -> tuple[list[str], list[str]]:
    """What got worse, and what improved without being recorded; both fail."""
    worse = [
        f"WORSE  {key}: {count}, was {baseline.get(key, 0)}"
        for key, count in sorted(current.items())
        if count > baseline.get(key, 0)
    ]
    better = [
        f"BETTER {key}: {baseline[key]} -> {current.get(key, 0)}"
        for key in sorted(baseline)
        if current.get(key, 0) < baseline[key]
    ]
    return worse, better


def check(root: Path) -> list[str]:
    """Every line the gate must stop on: a new layer, or an improvement not yet recorded (until
    it is recorded, the cleared layer could come straight back)."""
    path = root / BASELINE
    if not path.is_file():
        return [f"no baseline at {BASELINE}; run python tools/layers.py --write once"]
    worse, better = compare(measure(root), json.loads(path.read_text(encoding="utf-8")))
    return [*worse, *better]


def write(root: Path) -> int:
    """Record the current counts as the baseline; the number of layers recorded."""
    current = measure(root)
    payload = dict(sorted(current.items()))
    (root / BASELINE).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return sum(payload.values())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="record the counts as the baseline")
    root = Path.cwd()
    if parser.parse_args(argv).write:
        print(f"layers: baseline written, {write(root)} layers")
        return 0
    found = check(root)
    for line in found:
        print(line)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
