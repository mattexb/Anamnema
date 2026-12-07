"""Exact facets of a note: the names in its text and the project its records were written in.

Ported from the source project (7b8d1c9, alignment feature 7, 2026-11-28): ``facets.py``. Exact
facets come from explicit identifiers and reliable metadata, by
code, never by a model. The vocabulary is open: a facet is whatever the patterns find, so an
unseen machine or tool gets its group the first time it is named. ``aliases`` only merges two
spellings of one name; it never decides what counts. Before this nothing filled a note's
facets, so ``search --facet`` found nothing and a question naming a host found it only by
meaning or words.

- ``project``: the folder the cited records ran in (their ``cwd``), its last part.
- ``ip``: an IPv4 address, without a port.
- ``issue``: ``#123`` within the note's project, so #49 of two repositories stay apart.
- ``name``: an identifier with an underscore (a code symbol), or with a hyphen and a digit
  (``srv-db-001``, ``node-ws3``), or a tool name with one of the configured prefixes.
- ``acronym``: a word of capitals and digits, three or more long, starting with a capital.

the source project counts its own ``kin-`` tool names as names; Anamnema reads the prefixes from its
policy (``config/facets.json`` ``tool_prefixes``), empty by default.
"""

import re
from collections.abc import Mapping, Sequence
from importlib.resources import files
from pathlib import Path

from pydantic import ValidationError

from anamnema.memory_models import Facet
from anamnema.setup_config import SetupError, StrictModel

# Four octets of 0-255 with no digit right before or after: an address ending a sentence keeps
# its full stop out, a typo with a fifth part still gives its first four, and 300.1.2.3, a
# version such as 1.2.3 and zero-padded parts give none.
OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
IP = re.compile(rf"(?<!\d){OCTET}(?:\.{OCTET}){{3}}(?!\d)")
ISSUE = re.compile(r"(?<![\w&])#(\d{1,6})\b")
NAME = re.compile(r"(?<![\w/.-])[A-Za-z][A-Za-z0-9]*(?:[-_][A-Za-z0-9]+)+(?![\w-])")
ACRONYM = re.compile(r"(?<![\w-])[A-Z][A-Z0-9]{2,}(?![\w-])")
DIGIT = re.compile(r"\d")


class FacetPolicy(StrictModel):
    """Spellings merged into one name, the prefixes that make a word a tool name, and projects.

    A note's project is the first folder under one of ``project_roots``, else the last part of
    its folder; ``renamed_projects`` gives an old project its present name, and a decision of a
    project in ``unlabelled_projects`` names no project. With no
    roots, a project is the folder's last part, as before.
    """

    aliases: dict[str, str] = {}
    tool_prefixes: tuple[str, ...] = ()
    project_roots: tuple[str, ...] = ()
    renamed_projects: dict[str, str] = {}
    unlabelled_projects: tuple[str, ...] = ()

    def named(self, project: str | None) -> str | None:
        """A project's present name; None stays None."""
        return self.renamed_projects.get(project, project) if project else project

    def project(self, path: str) -> str | None:
        """The project of one folder: the first folder under a root, else its last part."""
        clean = path.replace("\\", "/").rstrip("/")
        if not clean.strip("/"):
            return None
        for root in self.project_roots:
            prefix = root.replace("\\", "/").rstrip("/") + "/"
            if clean + "/" == prefix:
                return None
            if clean.startswith(prefix):
                return self.named(clean[len(prefix) :].split("/", 1)[0])
        return self.named(clean.rsplit("/", 1)[-1])


def facet_policy(path: Path | None = None) -> FacetPolicy:
    """The packaged facet policy, or an explicit replacement."""
    try:
        raw = (
            path.read_text(encoding="utf-8")
            if path
            else files("anamnema").joinpath("config/facets.json").read_text(encoding="utf-8")
        )
        return FacetPolicy.model_validate_json(raw)
    except (OSError, UnicodeError, ValidationError) as exc:
        raise SetupError(f"invalid facet policy ({type(exc).__name__})") from exc


def _name_counts(token: str, prefixes: tuple[str, ...]) -> bool:
    if "_" in token or token.lower().startswith(prefixes):
        return True
    return bool(DIGIT.search(token))


def facets_of(text: str, project: str | None, policy: FacetPolicy) -> tuple[Facet, ...]:
    """The note's facets, sorted, each once."""

    def named(value: str) -> str:
        value = value.lower()
        return policy.aliases.get(value, value)

    prefixes = tuple(p.lower() for p in policy.tool_prefixes)
    found: set[tuple[str, str]] = set()
    if project:
        found.add(("project", named(project)))
    found.update(("ip", ip) for ip in IP.findall(text))
    if project:
        found.update(("issue", f"{named(project)}#{n}") for n in ISSUE.findall(text))
    found.update(("name", named(t)) for t in NAME.findall(text) if _name_counts(t, prefixes))
    found.update(("acronym", named(t)) for t in ACRONYM.findall(text))
    return tuple(Facet(kind=kind, value=value) for kind, value in sorted(found))


def project_of(paths: list[str], policy: FacetPolicy | None = None) -> str | None:
    """The project the records ran in, the most common among their folders' projects."""
    reading = policy or FacetPolicy()
    names = [name for path in paths if path and (name := reading.project(path))]
    if not names:
        return None
    return max(sorted(set(names)), key=names.count)


def record_project(
    sources: Sequence[Mapping[str, object]], policy: FacetPolicy | None = None
) -> str | None:
    """The project of these native records, from their ``cwd``."""
    return project_of([str(s.get("cwd") or "") for s in sources], policy)
