"""Secrets in the desktop keyring through ``secret-tool``: values on pipes, never in argv or
error messages.

An item is addressed by three attributes, ``service`` (the namespace), ``entry`` and ``field``.
``store`` reads the value back and compares the exact bytes; ``clear`` confirms the item is gone.
``secret-tool`` exits 1 silently for an item that is not there, so any other failure, or any
message on stderr (a locked keyring, no session bus), is an error, never read as absence.
An error names the item as ``entry:field``, never its value.
"""

import hmac
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# secret-tool's exit status for a lookup that matched nothing (checked on Debian 13).
NOT_FOUND = 1


class SecretError(ValueError):
    """The keyring could not do what was asked; the message never holds a secret value."""


@dataclass(frozen=True)
class Limits:
    """Bounds on what is stored, and the label prefix the keyring manager shows."""

    max_value_bytes: int = 65536
    max_attribute_characters: int = 512
    label_prefix: str = "secret-tool-store"


@dataclass(frozen=True)
class Bus:
    """Where ``secret-tool`` finds the session bus when the environment does not say, and how
    long one call may take."""

    env: str = "DBUS_SESSION_BUS_ADDRESS"
    fallback: str = "unix:path=/run/user/{uid}/bus"
    timeout_seconds: float = 10.0


Runner = Callable[..., subprocess.CompletedProcess[str]]


class SecretStore:
    """One namespace of the keyring."""

    def __init__(
        self,
        namespace: str,
        executable: str = "secret-tool",
        limits: Limits | None = None,
        bus: Bus | None = None,
        runner: Runner = subprocess.run,
        error: type[ValueError] = SecretError,
    ) -> None:
        self.namespace, self.executable = namespace, executable
        self.limits, self.bus, self._runner = limits or Limits(), bus or Bus(), runner
        # The class every failure is raised as: SecretError, or a ValueError of the caller's own,
        # so a program keeps one error type for all its setup failures.
        self.error = error

    def attributes(self, entry: str, field: str) -> list[str]:
        """The item's attributes, each checked to be a bounded nonempty single line.

        Raises:
            SecretError: When an attribute is empty, too long or holds a control character.
        """
        for value in (self.namespace, entry, field):
            if (
                not value.strip()
                or len(value) > self.limits.max_attribute_characters
                or any(ord(c) < 32 or ord(c) == 127 for c in value)
            ):
                raise self.error("keyring attributes must be bounded nonempty single lines")
        return ["service", self.namespace, "entry", entry, "field", field]

    def _run(self, arguments: list[str], value: str | None = None) -> Any:
        environment = dict(os.environ)
        if not environment.get(self.bus.env):
            environment[self.bus.env] = self.bus.fallback.format(uid=os.getuid())
        try:
            return self._runner(
                [self.executable, *arguments],
                input=value,
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=environment,
                timeout=self.bus.timeout_seconds,
                check=False,
            )
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            raise self.error(f"keyring command failed ({type(exc).__name__})") from exc

    def lookup(self, entry: str, field: str) -> str:
        """The value; secret-tool's non-terminal output is the value itself, no newline added.

        Raises:
            SecretError: When the item is missing, the keyring is locked or the value too long.
        """
        result = self._run(["lookup", *self.attributes(entry, field)])
        if result.returncode or not result.stdout:
            raise self.error(f"{entry}:{field} is unavailable; check the keyring entry and unlock")
        if len(self._value_bytes(result.stdout)) > self.limits.max_value_bytes:
            raise self.error(f"{entry}:{field} exceeds the configured byte limit")
        return result.stdout

    def store(self, entry: str, field: str, value: str) -> None:
        """Create or replace the item, then verify the exact bytes; a failed write is never
        silently rolled back.

        Raises:
            SecretError: When the value is empty, too long or holds NUL, or the read-back differs.
        """
        attributes = self.attributes(entry, field)
        value_bytes = self._value_bytes(value)
        if not value or len(value_bytes) > self.limits.max_value_bytes or "\x00" in value:
            raise self.error(
                f"{entry}:{field}: the value is empty, holds NUL or exceeds the byte limit"
            )
        label = " ".join([self.limits.label_prefix, self.namespace, entry, field])
        if self._run(["store", "--label", label, *attributes], value).returncode:
            raise self.error(f"{entry}:{field}: keyring store failed; output withheld")
        try:
            stored = self.lookup(entry, field)
        except self.error as exc:
            message = f"{entry}:{field}: keyring may have changed; store not verified"
            raise self.error(message) from exc
        if not hmac.compare_digest(self._value_bytes(stored), value_bytes):
            raise self.error(f"{entry}:{field}: keyring may have changed; read-back differs")

    def clear(self, entry: str, field: str) -> bool:
        """Remove the item and confirm it is gone; True when one was there.

        Raises:
            SecretError: When the clear fails or the item is still found after it.
        """
        attributes = self.attributes(entry, field)
        name = f"{entry}:{field}"
        present = self._present(attributes, name)
        if present and self._run(["clear", *attributes]).returncode:
            raise self.error(f"{entry}:{field}: keyring clear failed; output withheld")
        if present and self._present(attributes, name):
            raise self.error(f"{entry}:{field} is still present after clear")
        return present

    def _value_bytes(self, value: str) -> bytes:
        try:
            return value.encode("utf-8")
        except UnicodeError as exc:
            raise self.error("keyring value is not valid UTF-8 text") from exc

    def _present(self, attributes: list[str], name: str) -> bool:
        result = self._run(["lookup", *attributes])
        if not result.returncode and result.stdout:
            return True
        if result.returncode == NOT_FOUND and not result.stderr.strip():
            return False
        raise self.error(f"{name}: keyring lookup failed; check the keyring is unlocked")
