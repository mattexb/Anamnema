"""Impact selection for the changed-file integration gate."""

import ast
import re
import tomllib
from collections import defaultdict
from collections.abc import Iterable
from importlib.util import resolve_name
from pathlib import Path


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
