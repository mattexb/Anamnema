"""The model a notes job runs on: the installed local one, or an API model the user chose."""

import argparse
from collections.abc import Callable
from pathlib import Path

from anamnema.archive_access import keyring_secret
from anamnema.claude_provider import ClaudeProvider
from anamnema.extraction_config import ExtractionConfig
from anamnema.ingest_config import ArchiveSettings, archive_settings
from anamnema.judge_config import JudgeConfig, judge_deployment, judge_policy
from anamnema.llama_provider import LlamaProvider
from anamnema.model_choice import ClaudeModel, provider_for
from anamnema.model_provider import Provider
from anamnema.setup_config import SetupConfig, SetupError, load_config


def local_model(
    setup: SetupConfig,
    archive: ArchiveSettings,
    execution: ExtractionConfig,
    model_file: Path | None,
    job: str,
) -> Provider:
    """The model ``job`` runs on (``models.json``). The local route is CPU/Vulkan llama.cpp,
    whose files and resident model identity must agree; an API model's key is in the keyring.
    """

    def local() -> LlamaProvider:
        if model_file is None:
            raise SetupError(f"job {job} runs on the local model: give its model file")
        if setup.backend not in {"vulkan", "cpu"}:
            raise SetupError("semantic generation supports local CPU/Vulkan llama.cpp only")
        token = None
        if execution.model_keyring_entry and execution.model_keyring_field:
            token = keyring_secret(
                setup, archive, execution.model_keyring_entry, execution.model_keyring_field
            )
        return LlamaProvider(setup.services.notes, execution, model_file, token)

    return provider_for(
        job,
        local,
        lambda entry, field: keyring_secret(setup, archive, entry, field),
        claude=claude_route,
    )


def claude_route(model: ClaudeModel) -> ClaudeProvider:
    """The Claude judge a writing job runs on: its deployment, with the model the job chose.

    Raises:
        SetupError: When the deployment cannot be read or validated.
    """
    if model.deployment is None:
        raise SetupError("a writing job on Claude needs a judge deployment")
    policy = judge_policy()
    deployment = judge_deployment(
        model.deployment, policy.max_input_bytes, "Claude judge deployment cannot be read"
    )
    if model.model is not None:
        deployment = JudgeConfig.model_validate({**deployment.model_dump(), "model": model.model})
    return ClaudeProvider(deployment, policy)


def keyring_lookup(args: argparse.Namespace) -> Callable[[str, str], str]:
    """A key lookup for an API model, through the setup and keyring of the command's install;
    nothing is read until a job runs on an API model."""

    def lookup(entry: str, field: str) -> str:
        setup = load_config(getattr(args, "config", None))
        return keyring_secret(
            setup, archive_settings(getattr(args, "archive_config", None)), entry, field
        )

    return lookup
