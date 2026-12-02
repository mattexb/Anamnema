"""The CPU build's own refusals: profile paths, a damaged receipt and its output directory."""

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from test_llama_build import config as config

from anamnema.database_install import Ran
from anamnema.llama_build import LlamaBuild, build_llama
from anamnema.setup_config import SetupError


def producing(config: LlamaBuild, after: Callable[[LlamaBuild], None]) -> Callable[..., Ran]:
    def runner(*_: Any) -> Ran:
        config.binary.parent.mkdir(parents=True, exist_ok=True)
        config.binary.write_bytes(b"synthetic binary")
        config.binary.chmod(0o700)
        after(config)
        return Ran(0, b"")

    return runner


def values(config: LlamaBuild, changes: dict[str, Any]) -> dict[str, Any]:
    return {**config.model_dump(mode="json"), **changes}


def test_build_paths_must_be_absolute_without_parent_steps(config: LlamaBuild) -> None:
    for changes in (
        {"root": "build"},
        {"shell": "bash"},
        {"git": "git"},
        {"cmake": "/usr/../bin/cmake"},
    ):
        build_json = json.dumps(values(config, changes))
        with pytest.raises(ValidationError, match="explicit absolute paths"):
            LlamaBuild.model_validate_json(build_json)


def test_the_recipe_needs_an_explicit_bash(config: LlamaBuild) -> None:
    build_json = json.dumps(values(config, {"shell": "/bin/sh"}))
    with pytest.raises(ValidationError, match="requires an explicit Bash executable"):
        LlamaBuild.model_validate_json(build_json)


def test_a_receipt_that_is_not_valid_is_refused(config: LlamaBuild) -> None:
    config.root.mkdir(mode=0o700)
    (config.root / "build.json").write_text("not a receipt", encoding="utf-8")
    (config.root / "build.json").chmod(0o600)
    with pytest.raises(SetupError, match="CPU build receipt is invalid"):
        build_llama(config, lambda *_: Ran(0, b""), allow_download=True)


def test_an_output_directory_that_leaves_the_owned_root_is_refused(
    config: LlamaBuild, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()

    def redirect(built: LlamaBuild) -> None:
        bin_dir = built.binary.parent
        (outside / "llama-server").write_bytes(b"synthetic binary")
        (outside / "llama-server").chmod(0o700)
        for child in bin_dir.iterdir():
            child.unlink()
        bin_dir.rmdir()
        bin_dir.symlink_to(outside)

    redirecting_build = producing(config, redirect)
    with pytest.raises(SetupError, match="leaves its owned root"):
        build_llama(config, redirecting_build, allow_download=True)


def test_a_binary_that_is_not_executable_is_refused(config: LlamaBuild) -> None:
    def unexecutable(built: LlamaBuild) -> None:
        built.binary.chmod(0o600)

    unexecutable_build = producing(config, unexecutable)
    with pytest.raises(SetupError, match="executable is unavailable"):
        build_llama(config, unexecutable_build, allow_download=True)


def test_more_artifacts_than_the_bound_are_refused(config: LlamaBuild) -> None:
    def crowd(built: LlamaBuild) -> None:
        for number in range(3):
            (built.binary.parent / f"libggml-{number}.so").write_bytes(b"x")

    small = config.model_copy(update={"max_artifacts": 2})
    crowded_build = producing(small, crowd)
    with pytest.raises(SetupError, match="artifact count exceeds configured bound"):
        build_llama(small, crowded_build, allow_download=True)


def test_an_artifact_that_is_not_a_file_of_the_output_directory_is_refused(
    config: LlamaBuild,
) -> None:
    def nested(built: LlamaBuild) -> None:
        (built.binary.parent / "subdirectory").mkdir()

    nested_build = producing(config, nested)
    with pytest.raises(SetupError, match="artifact leaves its owned output directory"):
        build_llama(config, nested_build, allow_download=True)


def test_artifacts_over_the_byte_bound_are_refused(config: LlamaBuild) -> None:
    def heavy(built: LlamaBuild) -> None:
        (built.binary.parent / "libggml.so").write_bytes(os.urandom(5000))

    heavy_build = producing(config, heavy)
    with pytest.raises(SetupError, match="artifacts exceed configured byte bound"):
        build_llama(config, heavy_build, allow_download=True)


def test_a_ready_receipt_over_the_receipt_bound_is_refused(config: LlamaBuild) -> None:
    tight = config.model_copy(update={"max_receipt_bytes": 200})
    receipt_build = producing(tight, lambda _: None)
    with pytest.raises(SetupError, match="receipt exceeds configured bound"):
        build_llama(tight, receipt_build, allow_download=True)


def test_a_build_as_root_is_refused_before_any_step(
    config: LlamaBuild, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[object] = []
    monkeypatch.setattr("anamnema.llama_build.os.getuid", lambda: 0)
    with pytest.raises(SetupError, match="not root"):
        build_llama(config, lambda *args: ran.append(args) or Ran(0, b""), allow_download=True)
    assert ran == []
