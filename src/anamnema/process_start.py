"""The one place Anamnema starts or becomes another program.

Every child process and every ``exec`` goes through here, always with an argument list and never
through a shell. The linter's subprocess and exec rules (ruff S603, S606) report every such call
whatever its arguments, so they are not fixed site by site; this module is their single approved
site (docs/APPROVED_EXCEPTIONS.md) and the callers stay free of exceptions.
"""

import os
import subprocess
from collections.abc import Mapping, Sequence
from typing import IO, Any, NoReturn, cast


def run(argv: Sequence[str], **options: Any) -> subprocess.CompletedProcess[Any]:
    """Run ``argv`` to completion; ``options`` are ``subprocess.run``'s own."""
    return cast(subprocess.CompletedProcess[Any], subprocess.run(list(argv), **options))


def start(argv: Sequence[str], **options: Any) -> subprocess.Popen[Any]:
    """Start ``argv`` and return at once; ``options`` are ``subprocess.Popen``'s own."""
    return subprocess.Popen(list(argv), **options)


def become(argv: Sequence[str], environment: Mapping[str, str] | None = None) -> NoReturn:
    """Replace this process with ``argv``; returns only by raising ``OSError``."""
    if environment is None:
        os.execv(argv[0], list(argv))
    else:
        os.execve(argv[0], list(argv), dict(environment))


def pipes(process: subprocess.Popen[bytes]) -> tuple[IO[bytes], IO[bytes]]:
    """The input and output pipes of a child started with ``stdin`` and ``stdout`` set to
    ``subprocess.PIPE``: Popen always provides both then, so neither is ever None here."""
    return cast(IO[bytes], process.stdin), cast(IO[bytes], process.stdout)


def output_pipes(process: subprocess.Popen[bytes]) -> tuple[IO[bytes], IO[bytes]]:
    """The output and error pipes of a child started with ``stdout`` and ``stderr`` set to
    ``subprocess.PIPE``: Popen always provides both then, so neither is ever None here."""
    return cast(IO[bytes], process.stdout), cast(IO[bytes], process.stderr)
