"""An exclusive lock across processes, on the memory service's side only.

The lock is the POSIX file lock, loaded when a lock is taken, never when a module is imported:
a client, whatever system it runs on, imports the command line without it. A service on a system
without it refuses only the operations that need the lock, picture staging among them.
"""

import importlib
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from anamnema.setup_config import SetupError


@contextmanager
def exclusive(path: Path, what: str) -> Generator[None]:
    """Hold the lock on ``path`` (created when missing) for the ``with`` block.

    Raises:
        SetupError: When this system has no POSIX file lock: ``what`` is refused.
    """
    fcntl = posix_lock(what)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def posix_lock(what: str) -> Any:
    """The POSIX file lock module, loaded at the moment a lock is taken.

    Raises:
        SetupError: When this system has no POSIX file lock: ``what`` is refused.
    """
    try:
        return importlib.import_module("fcntl")
    except ImportError as exc:
        raise SetupError(f"{what} needs a POSIX file lock, which this system lacks") from exc
