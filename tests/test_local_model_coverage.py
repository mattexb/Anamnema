"""The local model: only CPU or Vulkan generation, with an optional keyring credential."""

import argparse
import sys
from pathlib import Path

import pytest

from anamnema import local_model as local_model_module
from anamnema import settings_files
from anamnema.extraction_config import extraction_config
from anamnema.ingest_config import archive_settings
from anamnema.local_model import keyring_lookup, local_model
from anamnema.model_choice import ApiProvider
from anamnema.setup_config import Endpoint, SetupError, load_config

CREDENTIAL = "synthetic-" + "credential"


def setup_for(service, tmp_path, backend):
    keyring = tmp_path / "fixture-keyring"
    keyring.write_text(
        f"#!{sys.executable}\nimport sys\nsys.stdout.write({CREDENTIAL!r})\n", encoding="utf-8"
    )
    keyring.chmod(0o700)
    setup = load_config()
    services = setup.services.model_copy(
        update={"notes": Endpoint(host="127.0.0.1", port=service.port)}
    )
    return setup.model_copy(
        update={
            "backend": backend,
            "services": services,
            "keyring": setup.keyring.model_copy(update={"executable": str(keyring)}),
        }
    )


@pytest.mark.parametrize("backend", ["cuda", "api"])
def test_a_backend_that_is_not_local_is_refused_before_any_request(
    model_service, tmp_path, backend
):
    setup = setup_for(model_service, tmp_path, backend)
    archive_config = archive_settings()
    remote_extraction = extraction_config()
    with pytest.raises(SetupError, match="local CPU/Vulkan llama.cpp only"):
        local_model(setup, archive_config, remote_extraction, model_service.model_file, "notes")
    assert model_service.requests == []


@pytest.mark.parametrize("backend", ["cpu", "vulkan"])
def test_a_named_keyring_entry_becomes_the_bearer_of_the_model_requests(
    model_service, tmp_path, backend
):
    setup = setup_for(model_service, tmp_path, backend)
    execution = extraction_config().model_copy(
        update={"model_keyring_entry": "notes/local", "model_keyring_field": "token"}
    )
    provider = local_model(setup, archive_settings(), execution, model_service.model_file, "notes")
    assert model_service.headers[0]["Authorization"] == "Bearer " + CREDENTIAL
    assert CREDENTIAL not in str(provider.identity)


def test_without_a_keyring_entry_the_requests_carry_no_bearer(model_service, tmp_path):
    setup = setup_for(model_service, tmp_path, "cpu")
    local_model(setup, archive_settings(), extraction_config(), model_service.model_file, "notes")
    assert "Authorization" not in model_service.headers[0]


def test_a_job_on_an_api_model_skips_the_local_route(monkeypatch):
    settings_files.save(
        "models.json",
        {
            "models": {
                "mine": {
                    "kind": "api",
                    "url": "https://models.example.test/v1",
                    "model": "example-large",
                    "keyring_entry": "example",
                    "keyring_field": "key",
                }
            },
            "jobs": {"notes": "mine"},
        },
    )
    asked = []

    def lookup(setup, archive, entry, field):
        asked.append((entry, field))
        return "secret-token"

    monkeypatch.setattr(local_model_module, "keyring_secret", lookup)
    setup = load_config().model_copy(update={"backend": "api"})
    provider = local_model(setup, archive_settings(), extraction_config(), Path("/absent"), "notes")
    assert isinstance(provider, ApiProvider)
    assert asked == [("example", "key")]
    lookup_for = keyring_lookup(argparse.Namespace())
    assert lookup_for("example", "key") == "secret-token"


def test_a_model_file_is_needed_only_on_the_local_route(monkeypatch, tmp_path):
    setup = load_config()
    with pytest.raises(SetupError, match="job cards runs on the local model"):
        local_model(setup, archive_settings(), extraction_config(), None, "cards")
    judge = {"kind": "claude", "deployment": str(tmp_path / "judge.json"), "model": "middle"}
    settings_files.save("models.json", {"models": {"c": judge}, "jobs": {"cards": "c"}})
    monkeypatch.setattr(local_model_module, "claude_route", lambda model: ("claude", model.model))
    built = local_model(setup, archive_settings(), extraction_config(), None, "cards")
    assert built == ("claude", "middle")
