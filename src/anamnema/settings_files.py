"""The user's settings folder over the packaged defaults.

The files under ``anamnema/config`` are the defaults of the installed version and are never
edited. The user's folder holds only what was changed: a JSON file there carries only the
changed keys, merged over the default of the same name (objects key by key, anything else
replaced whole); any other file, such as a prompt, replaces the default whole. An upgrade
therefore brings its new defaults and keeps every change on top.

The folder is ``$ANAMNEMA_SETTINGS`` when set, else ``$XDG_CONFIG_HOME/anamnema/settings``,
else ``~/.config/anamnema/settings``. A changed JSON file records the settings format it was
written in under ``format``; an older format is converted on read by the steps in
``MIGRATIONS``, and a newer one is refused, since this version cannot know its meaning.
Saving is atomic, and a reset moves the user's edit to a dated backup before the default
takes over again.
"""

import json
import os
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Any, cast

from anamnema.setup_error import SetupError

FORMAT_KEY = "format"
FORMAT = 1
# Per file name, the step that turns format N into format N + 1.
MIGRATIONS: dict[str, dict[int, Callable[[dict[str, Any]], dict[str, Any]]]] = {}
BACKUPS = "backups"
FILE_MODE = 0o600
DIRECTORY_MODE = 0o700


def folder() -> Path:
    """The user's settings folder; it may not exist yet."""
    explicit = os.environ.get("ANAMNEMA_SETTINGS")
    if explicit:
        return Path(explicit).expanduser()
    base = os.environ.get("XDG_CONFIG_HOME") or "~/.config"
    return Path(base).expanduser() / "anamnema" / "settings"


def packaged_text(name: str) -> str:
    """The shipped default ``config/<name>``.

    Raises:
        SetupError: When the package holds no such readable file.
    """
    try:
        return files("anamnema").joinpath(f"config/{name}").read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise SetupError(f"packaged setting {name} cannot be read ({type(exc).__name__})") from exc


def merged(default: Any, change: Any) -> Any:
    """``change`` over ``default``: objects merge key by key, anything else is replaced."""
    if isinstance(default, dict) and isinstance(change, dict):
        result = dict(cast(dict[str, Any], default))
        for key, value in cast(dict[str, Any], change).items():
            result[key] = merged(result.get(key), value)
        return result
    return change


def _is_json(name: str) -> bool:
    return name.endswith(".json")


def changes(name: str) -> dict[str, Any] | str | None:
    """The user's edit of ``name`` in the current format; None when there is none.

    Raises:
        SetupError: When the edit cannot be read, is not valid JSON, or is newer than this
            version.
    """
    path = folder() / name
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError) as exc:
        raise SetupError(f"setting {name} cannot be read ({type(exc).__name__})") from exc
    if not _is_json(name):
        return text
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise SetupError(f"setting {name} is not valid JSON") from exc
    if not isinstance(data, dict):
        raise SetupError(f"setting {name} must be a JSON object")
    return _current(name, cast(dict[str, Any], data))


def _current(name: str, data: dict[str, Any]) -> dict[str, Any]:
    version = data.pop(FORMAT_KEY, FORMAT)
    if not isinstance(version, int) or version > FORMAT:
        raise SetupError(f"setting {name} was written by a newer version of Anamnema")
    steps = MIGRATIONS.get(name, {})
    while version < FORMAT:
        step = steps.get(version)
        data = step(data) if step else data
        version += 1
    return data


def text(name: str) -> str:
    """The setting ``name`` in effect: the user's edit over the shipped default.

    Raises:
        SetupError: When either cannot be read or the edit is invalid.
    """
    default = packaged_text(name)
    change = changes(name)
    if change is None:
        return default
    if isinstance(change, str):
        return change
    return json.dumps(merged(json.loads(default), change))


def source(name: str) -> Path | None:
    """The user's file that changes ``name``; None when the shipped default is in effect."""
    path = folder() / name
    return path if path.is_file() else None


def save(name: str, content: dict[str, Any] | str) -> Path:
    """Write the user's edit of ``name`` atomically; JSON gets the current format.

    The caller validates the setting in effect before saving; this writes whole or not at all.
    """
    path = folder() / name
    path.parent.mkdir(parents=True, exist_ok=True, mode=DIRECTORY_MODE)
    data = (
        content
        if isinstance(content, str)
        else json.dumps({FORMAT_KEY: FORMAT, **content}, indent=2, ensure_ascii=False) + "\n"
    )
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    temporary_path = Path(temporary)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            os.fchmod(stream.fileno(), FILE_MODE)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def reset(name: str, key: str | None = None) -> Path | None:
    """Back to the shipped default: the whole file, or one dotted ``key`` of a JSON file.

    The user's file is first copied to ``backups/<name>.<UTC time>``, which is returned; None
    when there was nothing to reset.
    """
    path = folder() / name
    if not path.is_file():
        return None
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    backup = folder() / BACKUPS / f"{name}.{stamp}"
    backup.parent.mkdir(parents=True, exist_ok=True, mode=DIRECTORY_MODE)
    backup.write_bytes(path.read_bytes())
    backup.chmod(FILE_MODE)
    if key is None:
        path.unlink()
        return backup
    change = changes(name)
    if not isinstance(change, dict):
        raise SetupError(f"setting {name} has no keys to reset")
    _drop(change, key.split("."))
    if change:
        save(name, change)
    else:
        path.unlink()
    return backup


def _drop(data: dict[str, Any], parts: list[str]) -> None:
    head, rest = parts[0], parts[1:]
    if head not in data:
        return
    if not rest:
        del data[head]
        return
    inner = data[head]
    if isinstance(inner, dict):
        _drop(cast(dict[str, Any], inner), rest)
        if not inner:
            del data[head]
