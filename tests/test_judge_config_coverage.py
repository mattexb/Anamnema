"""Judge, snapshot-worker and download-policy refusals, each through its public loader."""

import hashlib
import io
import json
import os
import stat
import urllib.request
from http.client import HTTPMessage
from pathlib import Path

import pytest
from pydantic import ValidationError
from test_resource_download import downloads as downloads
from test_resource_download import resource as resource

from anamnema import resource_download
from anamnema.judge_config import JudgeConfig, JudgePolicy, judge_deployment, judge_policy
from anamnema.resource_download import (
    DownloadPolicy,
    HTTPSOnlyRedirect,
    PinnedResource,
    ResourceDownloads,
    model_catalog,
)
from anamnema.setup_config import SetupError
from anamnema.snapshot_policy import (
    SnapshotProducerPolicy,
    SnapshotWorkerConfig,
    producer_policy,
    worker_config,
)


def validate_json(model, raw: dict):
    return model.model_validate_json(json.dumps(raw))


def judge_arguments(*, drop: str | None = None, replace: dict[str, str] | None = None):
    arguments = list(judge_policy().worker_arguments)
    for flag, value in (replace or {}).items():
        arguments[arguments.index(flag) + 1] = value
    if drop is not None:
        arguments.remove(drop)
    return arguments


def judge_with(arguments: list[str]) -> dict:
    return {**judge_policy().model_dump(mode="json"), "worker_arguments": arguments}


@pytest.mark.parametrize("flag", ["--settings", "--mcp-config"])
def test_judge_json_arguments_must_be_valid_json_equal_to_the_floor(flag: str):
    broken_flag_policy = judge_with(judge_arguments(replace={flag: "{broken"}))
    with pytest.raises(ValidationError, match="weaken the tool-free security floor"):
        validate_json(JudgePolicy, broken_flag_policy)
    extra_flag_policy = judge_with(judge_arguments(replace={flag: '{"extra":1}'}))
    with pytest.raises(ValidationError, match="weaken the tool-free security floor"):
        validate_json(JudgePolicy, extra_flag_policy)


def test_judge_policy_needs_every_isolation_switch():
    no_chrome_policy = judge_with(judge_arguments(drop="--no-chrome"))
    with pytest.raises(ValidationError, match="lack required isolation options"):
        validate_json(JudgePolicy, no_chrome_policy)


def test_judge_policy_load_failure_is_a_setup_error(tmp_path: Path):
    with pytest.raises(SetupError, match="judge policy cannot be read"):
        judge_policy(tmp_path / "absent.json")


@pytest.fixture
def tools(tmp_path: Path) -> tuple[Path, Path]:
    executable = tmp_path / "judge-tool"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(stat.S_IRWXU)
    folder = tmp_path / "work"
    folder.mkdir()
    return executable, folder


def test_a_judge_role_resolves_through_the_models_file(tools, tmp_path: Path):
    executable, folder = tools
    models = tmp_path / "models.json"
    models.write_text(json.dumps({"light": "small-model"}), encoding="utf-8")
    config = JudgeConfig(executable=executable, cwd=folder, model="{model:light}", models=models)
    assert config.chosen_model == "small-model"
    assert JudgeConfig(executable=executable, cwd=folder, model="plain").chosen_model == "plain"


def test_a_judge_role_needs_a_readable_valid_models_file(tools, tmp_path: Path):
    executable, folder = tools
    models = tmp_path / "models.json"
    with pytest.raises(ValidationError, match="models file cannot be read"):
        JudgeConfig(executable=executable, cwd=folder, model="{model:light}", models=models)
    models.write_text("[1]", encoding="utf-8")
    with pytest.raises(ValidationError, match="models file cannot be read"):
        JudgeConfig(executable=executable, cwd=folder, model="{model:light}", models=models)


def test_a_judge_must_name_absolute_existing_single_line_paths(tools, tmp_path: Path):
    executable, folder = tools
    relative_tool = Path("judge-tool")
    with pytest.raises(ValidationError, match="must be absolute"):
        JudgeConfig(executable=relative_tool, cwd=folder, model="m")
    with pytest.raises(ValidationError, match="unavailable"):
        JudgeConfig(executable=tmp_path / "absent", cwd=folder, model="m")
    broken = tmp_path / "two\nlines"
    broken.mkdir()
    with pytest.raises(ValidationError, match="single lines"):
        JudgeConfig(executable=executable, cwd=broken, model="m")


def snapshot_with(arguments: list[str]) -> dict:
    return {**producer_policy().model_dump(mode="json"), "worker_arguments": arguments}


def test_snapshot_worker_must_stay_non_persistent_and_use_valid_settings():
    arguments = list(producer_policy().worker_arguments)
    no_print_policy = snapshot_with([a for a in arguments if a != "--print"])
    with pytest.raises(ValidationError, match="cannot persist"):
        validate_json(SnapshotProducerPolicy, no_print_policy)
    broken = arguments.copy()
    broken[broken.index("--settings") + 1] = "{broken"
    broken_settings_policy = snapshot_with(broken)
    with pytest.raises(ValidationError, match="arguments are incomplete"):
        validate_json(SnapshotProducerPolicy, broken_settings_policy)


def test_snapshot_protocol_needs_headings():
    raw = {**producer_policy().model_dump(mode="json"), "required_headings": []}
    with pytest.raises(ValidationError, match="protocol is incomplete"):
        validate_json(SnapshotProducerPolicy, raw)


def test_snapshot_loaders_name_unreadable_files(tmp_path: Path):
    with pytest.raises(SetupError, match="invalid snapshot producer policy"):
        producer_policy(tmp_path / "absent.json")
    with pytest.raises(SetupError, match="invalid snapshot worker configuration"):
        worker_config(tmp_path / "absent.json")


def test_snapshot_worker_paths_are_explicit_existing_and_single_line(tools, tmp_path: Path):
    executable, folder = tools
    base = {"executable": executable, "cwd": folder, "input_root": tmp_path}
    assert SnapshotWorkerConfig.model_validate(base).cwd == folder
    relative_input_root = Path("relative")
    with pytest.raises(ValidationError, match="explicit and absolute"):
        SnapshotWorkerConfig.model_validate({**base, "input_root": relative_input_root})
    with pytest.raises(ValidationError, match="unavailable"):
        SnapshotWorkerConfig.model_validate({**base, "cwd": tmp_path / "absent"})
    broken = tmp_path / "two\nlines"
    broken.mkdir()
    with pytest.raises(ValidationError, match="single lines"):
        SnapshotWorkerConfig.model_validate({**base, "cwd": broken})


def test_model_catalog_names_unreadable_files(tmp_path: Path):
    with pytest.raises(SetupError, match="catalog cannot be read"):
        model_catalog(tmp_path / "absent.json")


def test_an_https_redirect_is_followed():
    request = urllib.request.Request("https://example.org/a")
    followed = HTTPSOnlyRedirect().redirect_request(
        request, io.BytesIO(), 302, "found", HTTPMessage(), "https://cdn.example.org/b"
    )
    assert followed is not None
    assert followed.full_url == "https://cdn.example.org/b"


def test_the_resource_root_must_be_absolute_without_traversal(tmp_path: Path):
    policy = DownloadPolicy(chunk_bytes=4, idle_seconds=1.0, transfer_seconds=5.0)
    relative_models_root = Path("models")
    with pytest.raises(SetupError, match="absolute without traversal"):
        ResourceDownloads(relative_models_root, policy)
    with pytest.raises(SetupError, match="absolute without traversal"):
        ResourceDownloads(tmp_path / ".." / "models", policy)


def test_an_existing_resource_of_the_right_size_but_other_bytes_is_not_replaced(
    downloads: ResourceDownloads, resource: PinnedResource
):
    downloads.files.directory(downloads.root)
    target = downloads.root / resource.filename
    downloads.files.save(target, b"X" * resource.size_bytes)
    with pytest.raises(SetupError, match="checksum differs"):
        downloads.inspect(resource)
    assert target.read_bytes() == b"X" * resource.size_bytes


def test_a_resource_that_shrinks_while_it_is_verified_is_refused(
    downloads: ResourceDownloads, resource: PinnedResource, monkeypatch: pytest.MonkeyPatch
):
    downloads.files.directory(downloads.root)
    downloads.files.save(downloads.root / resource.filename, b"synthetic weights")
    real = os.fdopen

    class Emptied(io.RawIOBase):
        def __init__(self, descriptor: int) -> None:
            self.descriptor = descriptor

        def fileno(self) -> int:
            return self.descriptor

        def read(self, size: int = -1) -> bytes:
            return b""

        def close(self) -> None:
            if not self.closed:
                os.close(self.descriptor)
            super().close()

    monkeypatch.setattr(resource_download.os, "fdopen", lambda fd, mode: Emptied(fd))
    try:
        with pytest.raises(SetupError, match="changed during verification"):
            downloads.inspect(resource)
    finally:
        monkeypatch.setattr(resource_download.os, "fdopen", real)


@pytest.mark.parametrize("expired_at", [1, 2])
def test_a_transfer_past_its_time_budget_keeps_only_private_progress(
    downloads: ResourceDownloads,
    resource: PinnedResource,
    monkeypatch: pytest.MonkeyPatch,
    expired_at: int,
):
    from anamnema import resource_transfer

    class Response(io.BytesIO):
        status = 200
        headers = HTTPMessage()

    class Opener:
        def open(self, request, timeout):
            return Response(b"synthetic weights")

    monkeypatch.setattr(
        resource_download.urllib.request, "build_opener", lambda *handlers: Opener()
    )
    # The first reading sets the deadline; the next ones decide whether it passed.
    readings = iter([0.0] + [0.0] * (expired_at - 1))

    def clock() -> float:
        return next(readings, 10_000.0)

    monkeypatch.setattr(resource_transfer.time, "monotonic", clock)
    with pytest.raises(SetupError, match="time budget"):
        downloads.fetch(resource)
    assert not (downloads.root / resource.filename).exists()
    partials = list(downloads.root.glob("*.part"))
    if expired_at == 1:
        assert partials == []
    else:
        assert len(partials) == 1
        assert partials[0].read_bytes() == b"synt"
        assert partials[0].stat().st_mode & 0o777 == 0o600
    assert hashlib.sha256(b"synthetic weights").hexdigest() == resource.sha256


def test_a_judge_deployment_that_is_not_json_says_what_it_is(tmp_path: Path) -> None:
    broken = tmp_path / "judge.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(SetupError, match="the condition judge is unreadable"):
        judge_deployment(broken, 1000, "the condition judge is unreadable")
    pipe = tmp_path / "judge.fifo"
    os.mkfifo(pipe)
    with pytest.raises(SetupError, match="regular file"):
        judge_deployment(pipe, 1000, "never this text")
