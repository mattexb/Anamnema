"""Explicit fresh native-judge deployment and a fixed tool-free security floor."""

import json
import re
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, TypeAdapter, ValidationError, model_validator

from anamnema.continuity_state import source_text
from anamnema.setup_config import Nonempty, SetupError, StrictModel, load_policy
from anamnema.worker_registry import RegistryConfig


def _is_required_value(flag: str, value: str | None, required: str) -> bool:
    """Whether a worker option carries exactly the value the security floor demands."""
    if flag not in {"--settings", "--mcp-config"}:
        return value == required
    try:
        return json.loads(value or "null") == json.loads(required)
    except ValueError:
        return False


class JudgePolicy(StrictModel):
    """A fresh print worker receives evidence through stdin, never filesystem tools."""

    max_input_bytes: int = Field(gt=0)
    max_output_bytes: int = Field(gt=0)
    read_chunk_bytes: int = Field(gt=0)
    timeout_seconds: float = Field(gt=0, allow_inf_nan=False)
    worker_arguments: tuple[str, ...]
    model_option: Literal["--model"]
    schema_option: Literal["--json-schema"]

    @model_validator(mode="after")
    def tool_free(self) -> Self:
        """Overrides cannot enable tools, project settings, hooks, MCP or session persistence."""
        pairs = {
            "--permission-mode": "dontAsk",
            "--tools": "",
            "--output-format": "json",
            "--setting-sources": "",
            "--settings": '{"disableAllHooks":true}',
            "--mcp-config": '{"mcpServers":{}}',
        }
        switches = {"--print", "--no-session-persistence", "--no-chrome", "--strict-mcp-config"}
        seen: set[str] = set()
        arguments = iter(self.worker_arguments)
        for flag in arguments:
            if flag in seen or flag not in pairs.keys() | switches:
                raise ValueError("judge arguments repeat or add an unsafe option")
            seen.add(flag)
            if flag in pairs:
                if not _is_required_value(flag, next(arguments, None), pairs[flag]):
                    raise ValueError("judge arguments weaken the tool-free security floor")
        if seen != pairs.keys() | switches:
            raise ValueError("judge arguments lack required isolation options")
        return self


# A role marker in place of a model name: ``{model:light}`` (the source project settings_models).
ROLE_MARKER = re.compile(r"^\{model:([a-z][a-z0-9_-]*)\}$")
ROLES = TypeAdapter(dict[str, Nonempty])


class JudgeConfig(StrictModel):
    """An operator chooses the executable, dedicated working directory and model explicitly.

    ``model`` is a model name, or a role marker such as ``{model:light}`` resolved through the
    ``models`` file, a JSON object of role to model name (the source project model roles, alignment feature
    15): a model its maker retires is one line to change for every judge naming that role.
    """

    executable: Path
    cwd: Path
    model: Nonempty
    models: Path | None = None
    registry: RegistryConfig | None = None
    _chosen: str = ""

    @property
    def chosen_model(self) -> str:
        """The model the judge runs: the name given, or its role's model."""
        return self._chosen or self.model

    @model_validator(mode="after")
    def resolved_role(self) -> Self:
        """A role marker resolves now, so an undefined role fails at load, never at a call."""
        found = ROLE_MARKER.match(self.model)
        if found is None:
            return self
        if self.models is None or not self.models.is_absolute():
            raise ValueError("a model role needs an absolute models file")
        try:
            roles = ROLES.validate_json(self.models.read_bytes())
        except (OSError, ValidationError) as exc:
            raise ValueError(f"models file cannot be read ({type(exc).__name__})") from exc
        if found.group(1) not in roles:
            raise ValueError(f"model role {found.group(1)!r} is not defined in the models file")
        self._chosen = roles[found.group(1)]
        return self

    @model_validator(mode="after")
    def explicit_paths(self) -> Self:
        """No shell expansion, relative executable or implicit project working directory."""
        if not self.executable.is_absolute() or not self.cwd.is_absolute():
            raise ValueError("judge paths must be absolute")
        if not self.executable.is_file() or not self.cwd.is_dir():
            raise ValueError("judge executable or working directory is unavailable")
        if any(c in str(p) for p in (self.executable, self.cwd) for c in ("\n", "\r")):
            raise ValueError("judge paths must fit single lines")
        return self


def judge_policy(path: Path | None = None) -> JudgePolicy:
    """Read public limits without consulting native settings, credentials or services."""
    return load_policy(JudgePolicy, "judge.json", path, "judge policy cannot be read or validated")


def judge_deployment(path: Path, limit: int, error: str) -> JudgeConfig:
    """The judge deployment at ``path``, read as a bounded regular file of at most ``limit``
    bytes; a read or validation failure is a ``SetupError`` with ``error``."""
    try:
        return JudgeConfig.model_validate_json(source_text(path, limit))
    except SetupError:
        raise
    except (OSError, ValueError) as exc:
        raise SetupError(error) from exc
