"""Pure non-destructive Claude hook reconciliation with explicit prior ownership receipts."""

import copy
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from pydantic import Field, JsonValue, model_validator

from anamnema.archive_models import canonical
from anamnema.setup_config import Nonempty, SetupError, StrictModel


class HookBinding(StrictModel):
    """One installer-owned matcher group; argv is quoted rather than interpolated into a shell."""

    event: Nonempty
    command: tuple[Nonempty, ...] = Field(min_length=1)
    timeout_seconds: float = Field(gt=0, allow_inf_nan=False)
    matcher: str | None = None

    @model_validator(mode="after")
    def readable_command(self) -> Self:
        if any(c in argument for argument in self.command for c in ("\n", "\r", "\x00")):
            raise ValueError("hook command arguments must fit single lines")
        return self

    def group(self) -> dict[str, JsonValue]:
        """Use only documented native settings keys, never an invented ownership marker."""
        group: dict[str, JsonValue] = {
            "hooks": [
                {
                    "type": "command",
                    "command": shlex.join(self.command),
                    "timeout": self.timeout_seconds,
                }
            ]
        }
        if self.matcher is not None:
            group["matcher"] = self.matcher
        return group


@dataclass(frozen=True)
class HookMerge:
    """A proposed settings document plus the exact groups the installer would own."""

    settings: dict[str, JsonValue]
    bindings: tuple[HookBinding, ...]
    changed: bool


def merge_hooks(
    settings: dict[str, JsonValue],
    previous: tuple[HookBinding, ...],
    desired: tuple[HookBinding, ...],
) -> HookMerge:
    """Remove only unchanged owned groups, retain all foreign settings, and refuse drift."""
    canonical(settings)
    if settings.get("disableAllHooks") is True and desired:
        raise SetupError("Claude hooks are explicitly disabled; no settings changed")
    _unique(previous)
    _unique(desired)
    original = copy.deepcopy(settings)
    proposed = copy.deepcopy(settings)
    native = proposed.get("hooks", {})
    if not isinstance(native, dict):
        raise SetupError("Claude hooks setting is not an object")
    for binding in previous:
        groups = _groups(native, binding.event)
        expected = binding.group()
        matches = [index for index, group in enumerate(groups) if group == expected]
        if len(matches) != 1:
            raise SetupError("an owned Claude hook changed, disappeared or was duplicated")
        del groups[matches[0]]
        if groups:
            native[binding.event] = groups
        else:
            native.pop(binding.event, None)
    for binding in desired:
        groups = _groups(native, binding.event)
        group = binding.group()
        if group in groups:
            raise SetupError("desired hook already exists outside the ownership receipt")
        native[binding.event] = [*groups, group]
    if native or "hooks" in original:
        proposed["hooks"] = native
    return HookMerge(proposed, desired, proposed != original)


def read_rule(folder: Path) -> str:
    """The native allow rule letting Claude read one absolute folder tree without a prompt."""
    if not folder.is_absolute() or ".." in folder.parts:
        raise SetupError("a folder Claude may read must be absolute without '..'")
    return f"Read(/{folder}/**)"


@dataclass(frozen=True)
class ReadMerge:
    """A proposed settings document plus the allow rules the installer added and so owns."""

    settings: dict[str, JsonValue]
    owned: tuple[str, ...]
    changed: bool


def merge_reads(
    settings: dict[str, JsonValue], previous: tuple[str, ...], desired: tuple[str, ...]
) -> ReadMerge:
    """Take out the rules the installer added before, then add each desired rule not there.

    A rule the user already had is used but never owned, so removal leaves it. An owned rule
    the user deleted is simply gone; every other permission setting stays as found.
    """
    original = copy.deepcopy(settings)
    proposed = copy.deepcopy(settings)
    permissions = proposed.get("permissions", {})
    if not isinstance(permissions, dict):
        raise SetupError("Claude permissions setting is not an object")
    allow = permissions.get("allow", [])
    if not isinstance(allow, list) or any(not isinstance(rule, str) for rule in allow):
        raise SetupError("Claude permissions.allow is not a list of rules")
    rules = list(allow)
    for rule in previous:
        if rule in rules:
            rules.remove(rule)
    owned = tuple(rule for rule in dict.fromkeys(desired) if rule not in rules)
    rules.extend(owned)
    if rules or "allow" in permissions:
        permissions["allow"] = list(rules)
    if permissions or "permissions" in original:
        proposed["permissions"] = permissions
    return ReadMerge(proposed, owned, proposed != original)


def _groups(native: dict[str, JsonValue], event: str) -> list[JsonValue]:
    groups = native.get(event, [])
    if not isinstance(groups, list) or any(not isinstance(group, dict) for group in groups):
        raise SetupError("Claude hook event does not contain a matcher-group array")
    return list(groups)


def _unique(bindings: tuple[HookBinding, ...]) -> None:
    keys = [canonical({"event": b.event, "group": b.group()}) for b in bindings]
    if len(keys) != len(set(keys)):
        raise SetupError("installer hook bindings repeat")
