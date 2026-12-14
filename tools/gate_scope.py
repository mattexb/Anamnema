"""Impact selection for the changed-file integration gate.

A change reaches test files at the level of top-level definitions.

Every scanned module is read into its top-level definitions (functions, classes, assigned names,
imported names) and what each one uses. A change marks the definitions whose lines it touched;
the mark follows every use, across modules, to the test files. A command table narrows it: a
use written inside a dictionary entry keyed by a command (``"flag": run_flag``) or inside a
statement that adds that command's parser (``add_flag(commands.add_parser("flag"))``) only
reaches the test files that name the command. A use the reading cannot see narrowed (any other
module-level statement, a whole-module import) stays wide; nothing is ever narrowed on a guess.
"""

import ast
import re
import tomllib
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from importlib.util import resolve_name
from pathlib import Path
from typing import cast


def release_version_only(old: tuple[str, str], new: tuple[str, str]) -> bool:
    """Only matching project and local package version changes need no runtime tests."""
    pairs = []
    for manifest, lock in (old, new):
        project, resolved = tomllib.loads(manifest), tomllib.loads(lock)
        metadata = project.get("project", {})
        entries = [
            item
            for item in resolved.get("package", [])
            if item.get("name") == "anamnema" and item.get("source") == {"editable": "."}
        ]
        if metadata.get("name") != "anamnema" or len(entries) != 1:
            return False
        version = metadata.pop("version", None)
        if (
            not isinstance(version, str)
            or not version
            or entries[0].pop("version", None) != version
        ):
            return False
        pairs.append((project, resolved))
    return pairs[0] == pairs[1]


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


WHOLE = "*"
ALWAYS = ""
"""The condition token for a use that applies to every command."""

Ref = tuple[str, str]


def module(path: Path) -> str:
    parts = list(path.with_suffix("").parts[1:])
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


@dataclass
class Module:
    """One file: its definitions' line spans, its other top-level statements' spans, each use
    (definition, target, command or ALWAYS), the words of its string constants, and which of
    its names are only imported."""

    name: str
    path: Path
    spans: dict[str, tuple[int, int]]
    body: list[tuple[int, int]]
    uses: list[tuple[str, Ref, str]]
    words: set[str]
    imports: set[str]


def _bound(statement: ast.stmt) -> list[str]:
    """The top-level names a statement binds."""
    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [statement.name]
    if isinstance(statement, ast.Import):
        return [alias.asname or alias.name.split(".")[0] for alias in statement.names]
    if isinstance(statement, ast.ImportFrom):
        return [alias.asname or alias.name for alias in statement.names if alias.name != "*"]
    targets = (
        statement.targets
        if isinstance(statement, ast.Assign)
        else [statement.target]
        if isinstance(statement, ast.AnnAssign)
        else []
    )
    return [
        node.id for target in targets for node in ast.walk(target) if isinstance(node, ast.Name)
    ]


class _Reader:
    """Resolves the names one module uses to the definitions they reach."""

    def __init__(self, name: str, package: str, known: set[str]) -> None:
        self.name, self.package, self.known = name, package, known
        self.aliases: dict[str, Ref] = {}
        self.local: set[str] = set()

    def bind(self, statement: ast.stmt) -> Iterator[Ref]:
        """Record what an import statement binds; yield each module it runs."""
        if isinstance(statement, ast.Import):
            for alias in statement.names:
                yield (alias.name, WHOLE)
                if alias.asname:
                    self.aliases[alias.asname] = (alias.name, WHOLE)
                else:
                    head = alias.name.split(".")[0]
                    self.aliases[head] = (head, WHOLE)
        elif isinstance(statement, ast.ImportFrom):
            base = statement.module or ""
            if statement.level:
                base = resolve_name("." * statement.level + base, self.package)
            for alias in statement.names:
                if alias.name == "*":
                    yield (base, WHOLE)
                    continue
                full = f"{base}.{alias.name}"
                target = (full, WHOLE) if full in self.known else (base, alias.name)
                self.aliases[alias.asname or alias.name] = target
                yield (base, WHOLE)  # the module itself runs at this import too

    def resolve(self, target: Ref, rest: Iterable[str]) -> Ref:
        """Follow ``a.b.c`` from a module down to the definition it names."""
        current, symbol = target
        if symbol != WHOLE:
            return target
        for part in rest:
            if f"{current}.{part}" in self.known:
                current = f"{current}.{part}"
                continue
            return (current, part)
        return (current, WHOLE)

    def refs(self, node: ast.AST, command: str = ALWAYS) -> Iterator[tuple[Ref, str]]:
        """Every definition ``node`` uses, each with the command it is used under."""
        if isinstance(node, ast.Dict) and node.keys and all(_text(key) for key in node.keys):
            for key, value in zip(node.keys, node.values, strict=True):
                yield from self.refs(value, _text(key) or command)
            return
        if isinstance(node, ast.stmt) and not hasattr(node, "body"):
            command = _parser_command(node) or command
        if isinstance(node, ast.Attribute):
            chain = _chain(node)
            if chain and chain[0] in self.aliases:
                yield self.resolve(self.aliases[chain[0]], chain[1:]), command
                return
        elif isinstance(node, ast.Name):
            if node.id in self.aliases:
                yield self.aliases[node.id], command
            elif node.id in self.local:
                yield (self.name, node.id), command
            return
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Subprocess probes and monkeypatch targets can name a module as text, and a test
            # can load a tool by its file name (``"public_names.py"``).
            for dotted in re.findall(r"\banamnema(?:\.\w+)+", node.value):
                parts = dotted.split(".")
                yield self.resolve((parts[0], WHOLE), parts[1:]), command
            for name in re.findall(r"\b(\w+)\.py\b", node.value):
                if name in self.known:
                    yield (name, WHOLE), command
            return
        for child in ast.iter_child_nodes(node):
            yield from self.refs(child, command)


def _text(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _chain(node: ast.Attribute) -> list[str] | None:
    parts: list[str] = []
    current: ast.AST = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name):
        return None
    return [current.id, *reversed(parts)]


def _parser_command(statement: ast.stmt) -> str | None:
    """The command a simple statement adds a parser for (``x.add_parser("name")``), if any."""
    for node in ast.walk(statement):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_parser"
            and node.args
        ):
            return _text(node.args[0])
    return None


def read(root: Path, path: Path, known: set[str]) -> Module:
    """One module's definitions, uses and words."""
    name = module(path)
    package = name if path.name == "__init__.py" else name.rpartition(".")[0]
    tree = ast.parse((root / path).read_bytes(), filename=str(path))
    reader = _Reader(name, package, known)
    found = Module(name, path, {}, [], [], set(), set())
    for statement in tree.body:
        decorators = getattr(statement, "decorator_list", [])
        first = min([statement.lineno, *(node.lineno for node in decorators)])
        span = (first, statement.end_lineno or statement.lineno)
        names = _bound(statement)
        reader.local.update(names)
        for bound in names:
            found.spans[bound] = span
        is_docstring = isinstance(statement, ast.Expr) and _text(statement.value) is not None
        if not names and not is_docstring:
            found.body.append(span)
    for statement in tree.body:
        names = _bound(statement) or [WHOLE]
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            found.imports.update(names)
            imported = list(reader.bind(statement))
            owners = names or [WHOLE]
            found.uses += [(o, target, ALWAYS) for target in imported for o in owners]
            found.uses += [(n, reader.aliases[n], ALWAYS) for n in names if n in reader.aliases]
            continue
        guard = statement.test if isinstance(statement, ast.If) else None
        if (
            isinstance(guard, ast.Compare)
            and isinstance(guard.left, ast.Name)
            and guard.left.id == "__name__"
            and any(_text(c) == "__main__" for c in guard.comparators)
        ):
            continue  # runs only as a script; a test running it names the module as text
        value = getattr(statement, "value", None)
        part = statement if value is None or isinstance(statement, ast.Expr) else value
        for target, command in reader.refs(part):
            found.uses += [(owner, target, command) for owner in names]
    for node in ast.walk(tree):
        text = _text(node)
        if text:
            found.words.add(text)
            found.words.update(text.split())
    return found


def touched(found: Module, lines: set[int] | None) -> list[str]:
    """The definitions a change touched (None: every one); WHOLE when it reaches code that runs
    at import."""
    if lines is None:
        return [*found.spans, *([WHOLE] if found.body or not found.spans else [])]
    touched = [name for name, (a, b) in found.spans.items() if any(a <= n <= b for n in lines)]
    if any(a <= n <= b for a, b in found.body for n in lines):
        touched.append(WHOLE)
    return touched


def reach(
    modules: dict[str, Module], seeds: dict[Ref, set[str]]
) -> dict[Ref, tuple[set[str], set[str]]]:
    """Each definition a seed reaches: the commands it is reached under (ALWAYS for all) and the
    seeds' reasons. A WHOLE seed marks every definition of its module."""
    users: dict[Ref, list[tuple[Ref, str]]] = defaultdict(list)
    for found in modules.values():
        for owner, target, command in found.uses:
            users[target].append(((found.name, owner), command))
    marked: dict[Ref, tuple[set[str], set[str]]] = {}
    todo: list[tuple[Ref, set[str], set[str]]] = []
    for (name, symbol), reasons in seeds.items():
        every = [*modules[name].spans, WHOLE] if symbol == WHOLE and name in modules else [symbol]
        todo += [((name, s), {ALWAYS}, set(reasons)) for s in every]
    while todo:
        ref, commands, reasons = todo.pop()
        old = marked.setdefault(ref, (set(), set()))
        if commands <= old[0] and reasons <= old[1]:
            continue
        old[0].update(commands)
        old[1].update(reasons)
        if ref[1] == WHOLE and ref[0] in modules:
            # Module-level code ran at import: every definition of the module is in question.
            todo += [((ref[0], s), set(old[0]), set(old[1])) for s in modules[ref[0]].spans]
        # An imported name changes the module only through the code that uses it, which is
        # followed by its own uses; it reaches a whole-module user only as a re-export.
        imported = ref[0] in modules and ref[1] in modules[ref[0]].imports
        targets = [ref] if ref[1] == WHOLE or imported else [ref, (ref[0], WHOLE)]
        for target in targets:
            for (name, owner), command in users.get(target, []):
                # Code that runs at import reaches every module importing it, as import-time code.
                at_import = ref[1] == WHOLE and owner in modules[name].imports
                user = (name, WHOLE) if at_import else (name, owner)
                todo.append((user, {command} if command != ALWAYS else set(old[0]), set(old[1])))
    return marked


SCANNED = ("src", "tests", "tools")


@dataclass
class Selection:
    """The test files a change reaches, each with the changed inputs that reach it, the inputs
    no test can be tied to, and how many test files the project has in all."""

    tests: dict[str, list[str]] = field(default_factory=dict[str, list[str]])
    unresolved: list[str] = field(default_factory=list[str])
    total: int = 0

    def add(self, test: str, reason: str) -> None:
        reasons = self.tests.setdefault(test, [])
        if reason not in reasons:
            reasons.append(reason)


def readers(root: Path, path: str) -> set[str]:
    """The source modules that name a packaged file (a template, a config, a guide) by its
    file name; that is the file's known scope. Empty when nothing names it."""
    name = Path(path).name
    found: set[str] = set()
    for source in (root / "src").rglob("*.py"):
        if name in source.read_text(encoding="utf-8", errors="replace"):
            found.add(module(source.relative_to(root)))
    return found


def affected(
    root: Path,
    changed: dict[str, set[int] | None],
    seeds: dict[str, str],
    deleted: Iterable[str] = (),
) -> Selection:
    """The test files the changed definitions reach, each with the inputs that reach it.

    ``changed`` maps each changed Python file to the lines it changed (None: the whole file);
    ``seeds`` maps a whole module to the input that named it. An input that marks a definition
    no test file reaches is unresolved, unless it is a deleted module nothing uses any more. A
    marked conftest.py brings every test under its folder, because pytest injects fixtures by
    name; so does a changed one.
    """
    paths = [p.relative_to(root) for top in SCANNED for p in (root / top).rglob("*.py")]
    known = {module(p) for p in paths}
    modules = {m.name: m for m in (read(root, p, known) for p in paths)}
    marks: dict[Ref, set[str]] = defaultdict(set)
    for name, reason in seeds.items():
        found = modules.get(name)
        for symbol in [WHOLE] if found is None else touched(found, None):
            marks[(name, symbol)].add(reason)
    for path, lines in changed.items():
        name = module(Path(path))
        found = modules.get(name)
        for symbol in [WHOLE] if found is None else touched(found, lines):
            marks[(name, symbol)].add(path)
    marked = reach(modules, marks)
    tests = {
        n
        for n, m in modules.items()
        if m.path.parts[0] == "tests" and m.path.name.startswith("test_")
    }
    folders = [(Path(p).parent, {p}) for p in changed if Path(p).name == "conftest.py"]
    hits: dict[str, set[str]] = defaultdict(set)
    for (name, symbol), (commands, reasons) in marked.items():
        found = modules.get(name)
        if found is None or symbol in found.imports:
            continue  # an import alone runs no test code; its users are marked themselves
        if found.path.name == "conftest.py":
            folders.append((found.path.parent, reasons))
        elif name in tests and (ALWAYS in commands or commands & found.words):
            hits[name] |= reasons
    for path in changed:
        name = module(Path(path))
        if name in tests:
            hits[name].add(path)  # a changed test runs itself
    for folder, reasons in folders:
        for test in tests:
            if modules[test].path.is_relative_to(folder):
                hits[test] |= reasons
    selection = Selection(total=len(tests))
    for name in sorted(hits, key=lambda n: str(modules[n].path)):
        for reason in sorted(hits[name]):
            selection.add(str(modules[name].path), reason)
    reached = {reason for reasons in hits.values() for reason in reasons}
    gone = set(deleted)
    used = {r for (name, _), (_, reasons) in marked.items() for r in reasons if name in modules}
    for reason in sorted({r for rs in marks.values() for r in rs} - reached):
        if reason in gone and reason not in used:
            continue  # deleted, and nothing uses it any more
        selection.unresolved.append(f"{reason}: no test reaches what it changed")
    return selection
