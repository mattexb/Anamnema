"""Anamnema's keyring, on the ``secret-tool-store`` package: values on pipes, never in argv or
error messages."""

from pathlib import Path
from typing import Protocol

from pydantic import Field
from secret_tool_store import Bus, Limits, SecretStore

from anamnema import process_start
from anamnema.setup_config import Keyring, Nonempty, SetupError, StrictModel, load_policy


class KeyringRuntime(Protocol):
    """The existing shared profile supplies bus and timeout choices, not secret values."""

    @property
    def bus_env(self) -> str: ...

    @property
    def bus_fallback(self) -> str: ...

    @property
    def keyring_timeout_seconds(self) -> float: ...


class SecretPolicy(StrictModel):
    """Public value/attribute bounds and a neutral keyring-manager label."""

    max_value_bytes: int = Field(gt=0)
    max_attribute_characters: int = Field(gt=0)
    max_injections: int = Field(gt=0)
    label_prefix: Nonempty


def secret_policy(path: Path | None = None) -> SecretPolicy:
    return load_policy(
        SecretPolicy, "keyring.json", path, "keyring policy cannot be read or validated"
    )


class SecretService(SecretStore):
    """Anamnema's keyring: the ``secret-tool-store`` package, configured from the install's
    keyring settings and policy, raising Anamnema's own SetupError."""

    def __init__(self, config: Keyring, runtime: KeyringRuntime) -> None:
        self.config, self.runtime = config, runtime
        self.policy = secret_policy(config.policy)
        super().__init__(
            config.namespace,
            config.executable,
            Limits(
                self.policy.max_value_bytes,
                self.policy.max_attribute_characters,
                self.policy.label_prefix,
            ),
            Bus(runtime.bus_env, runtime.bus_fallback, runtime.keyring_timeout_seconds),
            runner=process_start.run,
            error=SetupError,
        )
