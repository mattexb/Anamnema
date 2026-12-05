"""Which system packages this installation added, read from apt's own transaction history.

Each `apt-get install` the installer runs carries a marker made for that one command, an
apt option apt itself ignores: `-o Anamnema::Operation=anamnema-<random id>`. The marker is
saved with its request (the prerequisites, MongoDB or Neo4j) before the command runs, and apt
writes the full command line, the user who asked and the packages it installed, dependencies
included, to its history log under its own lock. A transaction belongs to the installation
only when its command line carries a saved marker, is an `apt-get install` by this user and
asked for exactly that marker's request. A marker whose command never ran matches nothing, and
no other transaction, before or after, can carry it. (Checked on Debian 13: apt accepts the
option and logs it verbatim in the transaction's `Commandline`.)

Rotated logs (`history.log.N.gz`) are read too. A log removed by rotation takes its record with
it: those packages then stay installed, never the reverse.
"""

import gzip
import os
import pwd
import re
import secrets
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Literal, Protocol

from pydantic import ValidationError

from anamnema.private_files import PrivateFiles
from anamnema.setup_config import Nonempty, SetupError, StrictModel

ROTATED = re.compile(r"history\.log\.\d+\.gz")
MARKER = "Anamnema::Operation"


class Intent(StrictModel):
    request: Nonempty
    marker: Nonempty


class Intents(StrictModel):
    version: Literal[1]
    intents: tuple[Intent, ...]


class Readable(Protocol):
    def read(self, size: int = -1, /) -> bytes: ...


def _requested(command: str) -> frozenset[str] | None:
    """The package names an `apt-get install` command line asked for, or None for any other."""
    words = command.split()
    if len(words) < 2 or Path(words[0]).name != "apt-get" or words[1] != "install":
        return None
    names: set[str] = set()
    skip = False
    for word in words[2:]:
        if skip:
            skip = False
        elif word == "-o":
            skip = True
        elif not word.startswith("-"):
            names.add(word.split("=", 1)[0].split(":", 1)[0])
    return frozenset(names)


def _installed(line: str) -> set[str]:
    """`Install: a:amd64 (1.0), b:amd64 (2.0, automatic)` -> {"a", "b"}."""
    names: set[str] = set()
    for item in re.split(r"\),\s*", line):
        name = item.strip().split(" ", 1)[0].split(":", 1)[0]
        if name:
            names.add(name)
    return names


class AptHistory:
    """The packages the installer's own apt transactions installed."""

    def __init__(
        self,
        directory: Path,
        state: Path,
        requests: Mapping[str, tuple[str, ...]],
        max_bytes: int,
    ) -> None:
        if not directory.is_absolute():
            raise SetupError("apt history folder must be absolute")
        self.directory, self.state, self.max_bytes = directory, state, max_bytes
        self.requests = {
            name: frozenset(package.split("=", 1)[0] for package in packages)
            for name, packages in requests.items()
        }
        self.user = pwd.getpwuid(os.getuid()).pw_name
        self.files = PrivateFiles(0o700, 0o600, ".apt-intents-")
        self.record = state / "apt-intents.json"

    def intend(self, request: str) -> list[str]:
        """Save a new marker for this request before its command runs; the apt options that
        carry it into that command's history entry."""
        if request not in self.requests:
            raise SetupError(f"unknown apt request {request}")
        marker = f"anamnema-{secrets.token_hex(16)}"
        intents = (*self._intents(), Intent(request=request, marker=marker))
        self.files.directory(self.state)
        self.files.save(
            self.record, Intents(version=1, intents=intents).model_dump_json().encode("utf-8")
        )
        return ["-o", f"{MARKER}={marker}"]

    def added(self) -> tuple[str, ...]:
        owned = {f"{MARKER}={i.marker}": self.requests.get(i.request) for i in self._intents()}
        found: set[str] = set()
        for entry in self._entries():
            command = entry.get("Commandline", "")
            by = entry.get("Requested-By", "").split(" ", 1)[0]
            markers = [word for word in command.split() if word in owned]
            if len(markers) == 1 and by == self.user and _requested(command) == owned[markers[0]]:
                found |= _installed(entry.get("Install", ""))
        return tuple(sorted(found))

    def _intents(self) -> tuple[Intent, ...]:
        try:
            raw = self.files.read(self.record, self.max_bytes)
        except FileNotFoundError:
            return ()
        try:
            return Intents.model_validate_json(raw).intents
        except ValidationError as exc:
            raise SetupError("apt intent record is invalid") from exc

    def _entries(self) -> Iterator[dict[str, str]]:
        for text in self._logs():
            for block in text.split("\n\n"):
                entry: dict[str, str] = {}
                for line in block.splitlines():
                    key, separator, value = line.partition(": ")
                    if separator:
                        entry[key] = value
                if entry:
                    yield entry

    def _logs(self) -> Iterator[str]:
        try:
            names = sorted(os.listdir(self.directory))
        except FileNotFoundError:
            return
        for name in names:
            path = self.directory / name
            if name == "history.log":
                with path.open("rb") as source:
                    raw = self._bounded(source)
            elif ROTATED.fullmatch(name):
                with gzip.open(path, "rb") as source:
                    raw = self._bounded(source)
            else:
                continue
            yield raw.decode("utf-8", errors="replace")

    def _bounded(self, source: Readable) -> bytes:
        data = source.read(self.max_bytes + 1)
        if len(data) > self.max_bytes:
            raise SetupError("apt history log exceeds its configured read bound")
        return data
