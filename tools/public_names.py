"""Every public file must be abstract: no maintainer's private name reaches this repository.

The names (people, assistants, machines, hosts, projects, companies) live in a private list on
the maintainer's machine, never in the repository, since the list would publish them. The path is
``ANAMNEMA_PRIVATE_NAMES`` or ``~/.config/anamnema/private-names.txt``: one term per line,
``#`` starts a comment, a term matches as a whole word in any case. With no list the gate fails:
a tree that cannot be checked is not passed. An empty file opts out, for a contributor who has
nothing private to keep out.

The full gate reads every tracked text file; ``--changed`` reads the lines the branch wrote and
its commit messages, so a new name is stopped while the cleaning of old ones is its own work.
"""

import os
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

LIST_VARIABLE = "ANAMNEMA_PRIVATE_NAMES"
DEFAULT_LIST = Path("~/.config/anamnema/private-names.txt")


def list_path() -> Path:
    """Where the private list is read from."""
    return Path(os.environ.get(LIST_VARIABLE) or DEFAULT_LIST).expanduser()


def load_terms(path: Path) -> list[str]:
    """The list's terms; a missing list is an error the gate reports."""
    if not path.is_file():
        raise FileNotFoundError(
            f"no private-names list at {path}: set {LIST_VARIABLE} (an empty file opts out)"
        )
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]


def pattern(terms: Sequence[str]) -> re.Pattern[str] | None:
    """One case-blind pattern of every term as a whole word; None for an empty list."""
    if not terms:
        return None
    ordered = sorted(terms, key=len, reverse=True)
    words = "|".join(re.escape(term) for term in ordered)
    return re.compile(rf"(?<![\w-])(?:{words})(?![\w-])", re.IGNORECASE)


def findings(found: re.Pattern[str] | None, texts: Iterable[tuple[str, str]]) -> list[str]:
    """``where: term`` for each line of each named text that holds a private term."""
    if found is None:
        return []
    hits: list[str] = []
    for where, text in texts:
        for number, line in enumerate(text.splitlines(), 1):
            for match in found.finditer(line):
                hits.append(f"{where}:{number}: {match.group(0)}")
    return hits


def readable(root: Path, paths: Sequence[str]) -> list[tuple[str, str]]:
    """The text of each path that is a UTF-8 text file; binaries and gone files left out."""
    texts: list[tuple[str, str]] = []
    for path in paths:
        try:
            texts.append((path, (root / path).read_text(encoding="utf-8")))
        except OSError, UnicodeDecodeError:
            continue
    return texts
