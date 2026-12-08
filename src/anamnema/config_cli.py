"""``anamnema config``: see, change and reset the settings in effect from the terminal.

``show`` lists every shipped settings file and whether the user changed it; ``show NAME`` prints
the setting in effect and where it comes from. ``set NAME KEY VALUE`` changes one dotted key of a
JSON setting: the key must exist in the shipped default and the value must keep its JSON type, so
a typo never becomes a silent new key (VALUE is read as JSON, else taken as text). ``set NAME
--file F`` replaces a prompt with the text of F. ``reset NAME [KEY]`` goes back to the shipped
default, keeping the user's edit as a dated backup. The settings page offers the same operations.
"""

import argparse
import json
from importlib.resources import files
from pathlib import Path
from typing import Any, cast

from anamnema import settings_files
from anamnema.setup_config import SetupError


def add_config(parser: argparse.ArgumentParser) -> None:
    """``anamnema config show|set|reset``."""
    actions = parser.add_subparsers(dest="config_action", required=True)
    show = actions.add_parser("show", help="the settings in effect")
    show.add_argument("name", nargs="?", help="one settings file, such as briefing.json")
    change = actions.add_parser("set", help="change one setting")
    change.add_argument("name")
    change.add_argument("key", nargs="?", help="dotted key of a JSON setting")
    change.add_argument("value", nargs="?", help="JSON value, else text")
    change.add_argument("--file", type=Path, help="the new text of a prompt")
    reset = actions.add_parser("reset", help="back to the shipped default")
    reset.add_argument("name")
    reset.add_argument("key", nargs="?", help="only this dotted key of a JSON setting")


def shipped() -> list[str]:
    """Every settings file the package ships, by name."""
    folder = files("anamnema").joinpath("config")
    return sorted(
        entry.name for entry in folder.iterdir() if entry.name.endswith((".json", ".txt"))
    )


def run_config(args: argparse.Namespace) -> dict[str, Any]:
    """The answer of one ``config`` action.

    Raises:
        SetupError: For an unknown setting, key or a value of the wrong type.
    """
    if args.config_action == "show":
        return _show(args.name)
    if args.name not in shipped():
        raise SetupError(f"no setting {args.name}; see anamnema config show")
    if args.config_action == "reset":
        backup = settings_files.reset(args.name, args.key)
        return {"reset": args.name, "key": args.key, "backup": str(backup) if backup else None}
    return _set(args)


def _show(name: str | None) -> dict[str, Any]:
    if name is None:
        return {
            "folder": str(settings_files.folder()),
            "settings": {
                item: str(source) if (source := settings_files.source(item)) else "shipped default"
                for item in shipped()
            },
        }
    if name not in shipped():
        raise SetupError(f"no setting {name}; see anamnema config show")
    text = settings_files.text(name)
    source = settings_files.source(name)
    return {
        "name": name,
        "from": str(source) if source else "shipped default",
        "value": json.loads(text) if name.endswith(".json") else text,
    }


def _set(args: argparse.Namespace) -> dict[str, Any]:
    if not args.name.endswith(".json"):
        if args.file is None:
            raise SetupError("a prompt is set from a file: --file F")
        try:
            text = args.file.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise SetupError(f"cannot read {args.file} ({type(exc).__name__})") from exc
        return {"set": args.name, "file": str(settings_files.save(args.name, text))}
    if args.key is None or args.value is None:
        raise SetupError("a JSON setting is set by key and value: set NAME KEY VALUE")
    path = set_value(args.name, args.key, args.value)
    return {"set": args.name, "key": args.key, "file": str(path)}


def set_value(name: str, key: str, text: str) -> Path:
    """Change one dotted ``key`` of the JSON setting ``name`` to ``text`` read as JSON, else as
    text; the key must exist in the shipped default and keep its kind.

    Raises:
        SetupError: For an unknown key or a value of the wrong kind.
    """
    value = _value(text)
    default = json.loads(settings_files.packaged_text(name))
    _check(default, key.split("."), value)
    existing = settings_files.changes(name)
    edit = settings_files.merged(
        existing if isinstance(existing, dict) else {}, _nested(key.split("."), value)
    )
    return settings_files.save(name, edit)


def _value(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return text


def _check(default: Any, parts: list[str], value: Any) -> None:
    for part in parts:
        if not isinstance(default, dict) or part not in default:
            raise SetupError(f"no key {'.'.join(parts)} in this setting")
        default = cast(dict[str, Any], default)[part]
    if default is not None and value is not None and _kind(default) != _kind(value):
        raise SetupError(f"{'.'.join(parts)} takes a {_kind(default)}, not a {_kind(value)}")


def _kind(value: Any) -> str:
    if isinstance(value, bool):
        return "true/false"
    if isinstance(value, int | float):
        return "number"
    if isinstance(value, str):
        return "text"
    if isinstance(value, list):
        return "list"
    return "object"


def _nested(parts: list[str], value: Any) -> dict[str, Any]:
    result: Any = value
    for part in reversed(parts):
        result = {part: result}
    return cast(dict[str, Any], result)
