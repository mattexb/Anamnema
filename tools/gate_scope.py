"""Impact selection for the changed-file integration gate."""

import ast
import re
import tomllib
from collections import defaultdict
from collections.abc import Iterable
from importlib.util import resolve_name
from pathlib import Path
from typing import cast


def script_targets(old: str, new: str) -> set[str] | None:
    """Only a change to the existing anamnema console target is narrowly understood."""
    before, after = tomllib.loads(old), tomllib.loads(new)
    left = before.get("project", {}).pop("scripts", {})
    right = after.get("project", {}).pop("scripts", {})
    if before != after:
        return None
    if left == right:
        return set()
    if set(left) != {"anamnema"} or set(right) != {"anamnema"}:
        return None
    targets = [left["anamnema"], right["anamnema"]]
    if not all(isinstance(t, str) and re.fullmatch(r"anamnema(?:\.\w+)+:\w+", t) for t in targets):
        return None
    return {t.split(":")[0] for t in targets}


def baseline_refusal(old: object, new: object, moves: dict[str, str]) -> str | None:
    """Why the layers baseline change is refused, or None when it is allowed. Both baselines
    must be whole objects of text keys (``file::kind``) and non-negative integer counts. A count may
    only fall, except that a file git reports as moved one-to-one (``moves``: new path to old
    path) may carry its old path's count of the same finding kind, once, never higher, and only
    when the old key is gone."""
    for name, counts in (("old", old), ("new", new)):
        if not isinstance(counts, dict):
            return f"invalid: the {name} baseline is not an object"
        for key, count in cast(dict[object, object], counts).items():
            if not isinstance(key, str):
                return f"invalid: {name} key {key!r} is not text"
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                return f"invalid: {name} count {key} = {count!r}"
    before, after = cast(dict[str, int], old), cast(dict[str, int], new)
    spent: set[str] = set()
    for key, count in after.items():
        path, _, kind = key.rpartition("::")
        limit = before.get(key, 0)
        if key not in before and path in moves:
            source = f"{moves[path]}::{kind}"
            if source in after or source in spent:
                return f"increased: {key} claims {source}, which is kept or already claimed"
            spent.add(source)
            limit = before.get(source, 0)
        if count > limit:
            return f"increased: {key} = {count}, allowed {limit}"
    return None


def module(path: Path) -> str:
    parts = list(path.with_suffix("").parts[1:])
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def dependencies(path: Path, package: str) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                base = resolve_name("." * node.level + base, package)
            names.add(base)
            names.update(f"{base}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Subprocess probes and monkeypatch targets can name a module as text.
            names.update(re.findall(r"\banamnema(?:\.\w+)+", node.value))
    return names


def affected(root: Path, changed: Iterable[str], seeds: set[str]) -> list[str] | None:
    paths = [p.relative_to(root) for top in ("src", "tests") for p in (root / top).rglob("*.py")]
    modules = {module(p): p for p in paths}
    callers: dict[str, set[str]] = defaultdict(set)
    for name, path in modules.items():
        package = name if path.name == "__init__.py" else name.rpartition(".")[0]
        for imported in dependencies(root / path, package):
            while imported:
                if imported in modules:
                    callers[imported].add(name)
                imported = imported.rpartition(".")[0]
    tests = {
        name for name, p in modules.items() if p.parts[0] == "tests" and p.name.startswith("test_")
    }
    hits: set[str] = set()
    for seed in seeds | {module(Path(p)) for p in changed if p.endswith(".py")}:
        selected = {seed}
        todo = [seed]
        while todo:
            new = callers[todo.pop()] - selected
            todo.extend(new)
            selected.update(new)
        if any(modules[name].name == "conftest.py" for name in selected if name in modules):
            # Pytest injects fixtures by name, independently of Python imports.
            return None
        reached = selected & tests
        if not reached:
            return None
        hits.update(reached)
    return sorted(str(modules[name]) for name in hits)
