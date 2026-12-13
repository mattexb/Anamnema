"""The one-time move of the finishing pass's 0.2.0 names to the current ones.

Up to 0.2.0 the finishing pass was called nightly: the installation profile named
``nightly_file`` and ``nightly_policy_file``, the recall deployment ``nightly_config``, and the
timer installer kept its receipt as ``nightly_units.json``. ``anamnema install --apply`` and
``anamnema uninstall --apply`` rename each once, after every file has been checked and before
anything else is written; a dry run reads them renamed in memory and writes nothing; every other
reader refuses an old name and says how to migrate. The lock files keep their names: an older
and a newer version must take the same lock, or two passes could run at once.
"""

import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from anamnema.private_files import sync_directory
from anamnema.setup_config import SetupError

PROFILE_NAMES = {"nightly_file": "finish_file", "nightly_policy_file": "finish_policy_file"}
RECALL_NAMES = {"nightly_config": "finish_config"}
LEGACY_RECEIPT = "nightly_units.json"
MIGRATE = "run `anamnema install --apply` once to rename them"


def renamed(data: object, names: Mapping[str, str]) -> tuple[object, tuple[str, ...]]:
    """``data`` with each old key under its new name, in place, and the old keys found.

    A key present under both names with different values is refused: neither can be chosen.
    """
    if not isinstance(data, dict):
        return data, ()
    data = cast(dict[str, object], data)
    found = tuple(old for old in names if old in data)
    for old in found:
        new = names[old]
        if new in data and data[new] != data[old]:
            raise SetupError(
                f"both {old} and {new} are set, to different values; nothing was changed"
            )
    if not found:
        return data, ()
    result: dict[str, object] = {}
    for key, value in data.items():
        result.setdefault(names.get(key, key), value)
    return result, found


def read_named(raw: bytes, names: Mapping[str, str], what: str, *, migrate: bool) -> bytes:
    """``raw`` with the old names renamed when ``migrate``; otherwise an old name is refused.

    Text that is not a JSON object is returned unchanged, for its own validation to refuse.
    """
    try:
        data = json.loads(raw)
    except ValueError:
        return raw
    result, found = renamed(data, names)
    if not found:
        return raw
    if not migrate:
        raise SetupError(f"the {what} still uses the 0.2.0 names {', '.join(found)}; {MIGRATE}")
    return json.dumps(result).encode("utf-8")


def pending(path: Path, names: Mapping[str, str], limit: int) -> tuple[str, ...]:
    """The old keys ``path`` still holds, read without writing; a conflicting pair is refused."""
    raw, _ = _read(path, limit)
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise SetupError(f"{path.name} is not JSON; its 0.2.0 names were not checked") from exc
    return renamed(data, names)[1]


def _read(path: Path, limit: int) -> tuple[bytes, int]:
    try:
        with path.open("rb") as stream:
            raw = stream.read(limit + 1)
        mode = os.stat(path).st_mode & 0o777
    except OSError as exc:
        raise SetupError(f"{path.name} cannot be read to rename its 0.2.0 names") from exc
    if len(raw) > limit:
        raise SetupError(f"{path.name} exceeds its read bound")
    return raw, mode


def rewrite(path: Path, names: Mapping[str, str], limit: int) -> tuple[str, ...]:
    """Rename the old keys in the file itself, atomically and keeping its mode; a file with no
    old key is left untouched, so a second run changes nothing."""
    raw, mode = _read(path, limit)
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise SetupError(f"{path.name} is not JSON; its 0.2.0 names were not renamed") from exc
    result, found = renamed(data, names)
    if not found:
        return ()
    # A temporary file of its own, created exclusively (O_EXCL, mode 0600) beside the target:
    # it can neither overwrite nor collide with another file, and only it is ever removed.
    try:
        descriptor, name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".rename", dir=path.parent
        )
    except OSError as exc:
        raise SetupError(f"{path.name} could not be rewritten; nothing was renamed") from exc
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write((json.dumps(result, indent=2) + "\n").encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        raise SetupError(f"{path.name} could not be rewritten; nothing was renamed") from exc
    try:
        sync_directory(path.parent)
    except OSError as exc:
        raise SetupError(
            f"{path.name} was renamed, but its folder could not be flushed, so the rename may "
            "not survive a power loss; running the command again resumes the rest of the "
            "migration, it does not confirm this file reached the disk"
        ) from exc
    return found
