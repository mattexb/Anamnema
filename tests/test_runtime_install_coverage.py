"""Runtime installer: mismatched client selectors, asset and tunnel handling, and verification."""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from search_fixtures import SearchHTTP
from test_resource_download import resource as resource
from test_resource_download import response
from test_runtime_install import installer as installer
from test_ssh_tunnel import tunnel

from anamnema import runtime_install
from anamnema.extraction_config import extraction_config
from anamnema.llama_build import LlamaBuild
from anamnema.model_runtime import ModelRuntime
from anamnema.resource_download import PinnedResource
from anamnema.runtime_install import ModelAsset, RuntimeInstallation, RuntimeInstaller
from anamnema.service_config import ServiceEndpoint, load_service
from anamnema.setup_config import Endpoint, SetupError


def reloaded(config: RuntimeInstallation, **changes: Any) -> RuntimeInstallation:
    return RuntimeInstallation.model_validate_json(
        json.dumps({**config.model_dump(mode="json"), **changes})
    )


def llama_build(tmp_path: Path) -> LlamaBuild:
    return LlamaBuild(
        root=tmp_path / "llama",
        shell=Path("/usr/bin/bash"),
        revision="a" * 40,
        jobs=2,
        timeout_seconds=5.0,
        max_artifact_bytes=1000,
        max_artifacts=2,
        hash_block_bytes=64,
        max_receipt_bytes=1000,
    )


def test_a_relative_root_or_a_slow_poll_is_refused(installer: RuntimeInstaller) -> None:
    config = installer.config
    with pytest.raises(ValidationError, match="coordinates or readiness bounds"):
        reloaded(config, model_root="models")
    with pytest.raises(ValidationError, match="coordinates or readiness bounds"):
        reloaded(config, poll_seconds=config.readiness_seconds + 1)


def test_assets_must_be_distinct_and_inside_the_model_root(
    installer: RuntimeInstaller, resource: PinnedResource, tmp_path: Path
) -> None:
    config = installer.config
    inside = ModelAsset(directory=config.model_root, resource=resource).model_dump(mode="json")
    outside = ModelAsset(directory=tmp_path / "elsewhere", resource=resource).model_dump(
        mode="json"
    )
    with pytest.raises(ValidationError, match="inside the model root"):
        reloaded(config, assets=[outside])
    with pytest.raises(ValidationError, match="inside the model root"):
        reloaded(config, assets=[inside, inside])


def test_a_source_build_must_produce_the_configured_server_binary(
    installer: RuntimeInstaller, tmp_path: Path
) -> None:
    build = llama_build(tmp_path).model_dump(mode="json")
    with pytest.raises(ValidationError, match="explicitly configured build artifact"):
        reloaded(installer.config, build=build)


def test_a_client_that_selects_another_model_service_or_instance_is_refused(
    installer: RuntimeInstaller, tmp_path: Path
) -> None:
    config = installer.config
    alias = config.runtime.encoder.model_copy(update={"alias": "another-encoder"})
    model_copy = config.model_copy(
        update={"runtime": config.runtime.model_copy(update={"encoder": alias})}
    )
    with pytest.raises(SetupError, match="alias differs"):
        RuntimeInstaller(
            model_copy,
            installer.runner,
        )
    moved = load_service().model_copy(
        update={"bind": ServiceEndpoint(host="127.0.0.1", port=1, scheme="http")}
    )
    service_file = tmp_path / "moved-service.json"
    service_file.write_text(moved.model_dump_json(), encoding="utf-8")
    runtime = config.runtime.model_copy(update={"service_file": service_file})
    wrong_service_config = config.model_copy(update={"runtime": runtime})
    with pytest.raises(SetupError, match="reranker service bind differs"):
        RuntimeInstaller(wrong_service_config, installer.runner)
    other_instance_config = config.model_copy(update={"instance": "another"})
    with pytest.raises(SetupError, match="reranker instance credential differs"):
        RuntimeInstaller(other_instance_config, installer.runner)


def execution_file(tmp_path: Path, **changes: Any) -> Path:
    path = tmp_path / ("execution-" + "-".join(sorted(changes)) + ".json")
    path.write_text(extraction_config().model_copy(update=changes).model_dump_json(), "utf-8")
    return path


def test_a_local_notes_runtime_needs_its_exact_identity_and_credential(
    installer: RuntimeInstaller, tmp_path: Path
) -> None:
    config = installer.config
    remote = execution_file(tmp_path, model_identity="operator-attested-remote")
    remote_notes_config = config.model_copy(update={"extraction_file": remote})
    with pytest.raises(SetupError, match="exact local-file identity"):
        RuntimeInstaller(remote_notes_config, installer.runner)
    other_identity_config = config.model_copy(
        update={"notes_identity_file": tmp_path / "other.gguf"}
    )
    with pytest.raises(SetupError, match="exact local-file identity"):
        RuntimeInstaller(
            other_identity_config,
            installer.runner,
        )
    other = execution_file(tmp_path, model_keyring_entry="notes/other", model_keyring_field="token")
    other_file_config = config.model_copy(update={"extraction_file": other})
    with pytest.raises(SetupError, match="notes runtime credential differs"):
        RuntimeInstaller(other_file_config, installer.runner)


def remote_config(
    installer: RuntimeInstaller, tmp_path: Path, **identity: Any
) -> RuntimeInstallation:
    """The installation with notes behind an SSH tunnel and an attested identity file."""
    config = installer.config
    ssh = tmp_path / "ssh-state"
    pinned = tunnel(tmp_path).model_copy(update={"known_hosts_file": ssh / "known_hosts"})
    runtime = ModelRuntime.model_validate_json(
        json.dumps(
            {
                **config.runtime.model_dump(mode="json"),
                "notes": None,
                "notes_tunnel": pinned.model_dump(mode="json"),
            }
        )
    )
    attestation = tmp_path / "attestation.json"
    attestation.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "verification": "operator-attested-remote",
                "transport": "ssh-loopback",
                "ssh_host_key_sha256": identity.get("host_key", pinned.expected_host_key_sha256),
                "endpoint": {"host": "127.0.0.1", "port": 18083},
                "model_path": "/models/notes.gguf",
                "sha256": "a" * 64,
                "alias": "notes",
                "build": {"version": "fixture"},
                "generation": {"n_ctx": 4096},
            }
        ),
        encoding="utf-8",
    )
    return config.model_copy(
        update={
            "runtime": runtime,
            "notes_identity_file": attestation,
            "extraction_file": execution_file(tmp_path, model_identity="operator-attested-remote"),
        }
    )


def ready(installer: RuntimeInstaller, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    effects: list[Any] = []
    monkeypatch.setattr(installer.secrets, "lookup", lambda *_: "synthetic")
    monkeypatch.setattr(installer.units, "apply", lambda units: effects.append(tuple(units)))
    monkeypatch.setattr(installer, "verify", lambda: {"verified": True})
    return effects


def test_remote_notes_need_an_attested_identity(
    installer: RuntimeInstaller, tmp_path: Path
) -> None:
    config = remote_config(installer, tmp_path)
    local = config.model_copy(update={"extraction_file": installer.config.extraction_file})
    with pytest.raises(SetupError, match="operator-attested model identity"):
        RuntimeInstaller(local, installer.runner)


def test_a_tunnel_trust_file_is_written_once_and_never_replaced(
    installer: RuntimeInstaller, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = RuntimeInstaller(remote_config(installer, tmp_path), installer.runner)
    effects = ready(remote, monkeypatch)
    trust = tmp_path / "ssh-state" / "known_hosts"
    assert remote.apply(allow_downloads=False)["units"] == 3
    assert trust.read_text(encoding="utf-8").startswith("")
    assert remote.apply(allow_downloads=False)["ready"] is True
    assert len(effects) == 2
    trust.write_text("another host entry\n", encoding="utf-8")
    with pytest.raises(SetupError, match="trust file differs; not replaced"):
        remote.apply(allow_downloads=False)
    assert trust.read_text(encoding="utf-8") == "another host entry\n"


def test_an_attestation_for_another_host_key_stops_the_install_before_any_unit(
    installer: RuntimeInstaller, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = "SHA256:" + "A" * 43
    remote = RuntimeInstaller(remote_config(installer, tmp_path, host_key=other), installer.runner)
    effects = ready(remote, monkeypatch)
    with pytest.raises(SetupError, match="attestation and tunnel host key differ"):
        remote.apply(allow_downloads=False)
    assert effects == []
    assert not (tmp_path / "ssh-state").exists()


def test_a_source_build_runs_before_anything_else_and_only_with_the_given_consent(
    installer: RuntimeInstaller, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = llama_build(tmp_path)
    runtime = installer.config.runtime.model_copy(update={"llama_server": build.binary})
    built = RuntimeInstaller(
        installer.config.model_copy(update={"runtime": runtime, "build": build}), installer.runner
    )
    ready(built, monkeypatch)
    calls: list[bool] = []
    monkeypatch.setattr(
        runtime_install,
        "build_llama",
        lambda config, runner, *, allow_download: calls.append(allow_download),
    )
    assert built.apply(allow_downloads=True)["ready"] is True
    assert built.apply(allow_downloads=False)["ready"] is True
    assert calls == [True, False]


def test_assets_are_downloaded_once_and_only_checked_without_consent(
    installer: RuntimeInstaller,
    resource: PinnedResource,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = installer.config
    asset = ModelAsset(directory=config.model_root, resource=resource)
    holding = RuntimeInstaller(config.model_copy(update={"assets": (asset,)}), installer.runner)
    ready(holding, monkeypatch)
    with pytest.raises(SetupError):
        holding.apply(allow_downloads=False)
    response(monkeypatch)
    assert holding.apply(allow_downloads=True)["downloaded"] == 1
    assert holding.apply(allow_downloads=True)["downloaded"] == 0
    assert holding.apply(allow_downloads=False)["downloaded"] == 0


def test_a_cached_asset_that_cannot_be_opened_is_reported_without_replacing_it(
    installer: RuntimeInstaller, resource: PinnedResource, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = installer.config
    asset = ModelAsset(directory=config.model_root, resource=resource)
    holding = RuntimeInstaller(config.model_copy(update={"assets": (asset,)}), installer.runner)
    ready(holding, monkeypatch)
    config.model_root.mkdir(parents=True, mode=0o700)
    (config.model_root / resource.filename).symlink_to(config.model_root / "elsewhere")
    with pytest.raises(SetupError, match="required model artifact is unavailable"):
        holding.apply(allow_downloads=False)


def test_verification_reaches_the_encoder_the_reranker_and_the_notes_service(
    installer: RuntimeInstaller, model_service: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    with SearchHTTP() as server:
        endpoint = Endpoint(host="127.0.0.1", port=server.server.server_port)
        services = installer.setup.services.model_copy(
            update={
                "encoder": endpoint,
                "reranker": endpoint,
                "notes": Endpoint(host="127.0.0.1", port=model_service.port),
            }
        )
        installer.setup = installer.setup.model_copy(update={"services": services})
        installer.search = installer.search.model_copy(update={"dimensions": 4})
        installer.config = installer.config.model_copy(
            update={"notes_identity_file": model_service.model_file}
        )
        looked_up: list[tuple[str, str]] = []

        def lookup(entry: str, field: str) -> str:
            looked_up.append((entry, field))
            return "fixture-search-token"

        monkeypatch.setattr(installer.secrets, "lookup", lookup)
        result = installer.verify()
    assert result["encoder_and_reranker_verified"] is True
    assert result["notes_identity"]
    assert len(str(result["profile"])) == 64
    assert ("notes/local", "token") in looked_up
    assert [path for path, _ in server.calls if path == "/v1/rerank"]


def test_remote_notes_are_verified_without_a_notes_credential(
    installer: RuntimeInstaller,
    tmp_path: Path,
    model_service: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    remote = RuntimeInstaller(remote_config(installer, tmp_path), installer.runner)
    attestation = json.loads(remote.config.notes_identity_file.read_text(encoding="utf-8"))
    attestation.update(
        endpoint={"host": "127.0.0.1", "port": model_service.port},
        model_path=str(model_service.model_file),
        alias="fixture-model",
        build="fixture-build",
        generation={"n_ctx": model_service.context},
    )
    remote.config.notes_identity_file.write_text(json.dumps(attestation), encoding="utf-8")
    with SearchHTTP() as server:
        endpoint = Endpoint(host="127.0.0.1", port=server.server.server_port)
        services = remote.setup.services.model_copy(
            update={
                "encoder": endpoint,
                "reranker": endpoint,
                "notes": Endpoint(host="127.0.0.1", port=model_service.port),
            }
        )
        remote.setup = remote.setup.model_copy(update={"services": services})
        remote.search = remote.search.model_copy(update={"dimensions": 4})
        looked_up: list[tuple[str, str]] = []

        def lookup(entry: str, field: str) -> str:
            looked_up.append((entry, field))
            return "fixture-search-token"

        monkeypatch.setattr(remote.secrets, "lookup", lookup)
        result = remote.verify()
    assert result["encoder_and_reranker_verified"] is True
    assert ("notes/local", "token") not in looked_up
