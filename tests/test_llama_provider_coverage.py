"""Llama provider: identity races, model-file hashing faults and transport refusals."""

import hashlib
import os
from pathlib import Path

import pytest

from anamnema.extraction_config import extraction_config
from anamnema.llama_provider import LlamaProvider, hash_model
from anamnema.readiness import ServiceNotReady
from anamnema.setup_config import Endpoint, SetupError


def provider(service, **settings):
    config = extraction_config().model_copy(update=settings)
    return LlamaProvider(Endpoint(host="127.0.0.1", port=service.port), config, service.model_file)


def test_a_loaded_model_that_is_another_existing_file_is_refused(model_service, tmp_path):
    other = tmp_path / "other.gguf"
    other.write_bytes(b"another model")
    model_service.overrides["/props"] = (
        200,
        {
            "model_path": str(other),
            "model_alias": "m",
            "build_info": "x",
            "default_generation_settings": {"n_ctx": 8192},
        },
    )
    with pytest.raises(SetupError, match="loaded model path differs"):
        provider(model_service)


@pytest.mark.parametrize("context", [None, 0, -5, "8192", True])
def test_a_missing_or_nonpositive_context_bound_is_refused(model_service, context):
    model_service.overrides["/props"] = (
        200,
        {
            "model_path": str(model_service.model_file),
            "model_alias": "m",
            "build_info": "x",
            "default_generation_settings": {"n_ctx": context},
        },
    )
    with pytest.raises(SetupError, match="valid context bound"):
        provider(model_service)


def test_a_model_file_replaced_while_the_provider_identifies_it_is_refused(
    model_service, monkeypatch
):
    original = model_service.response
    path = model_service.model_file

    def replaced(route, body):
        if route == "/props":
            path.write_bytes(b"swapped during identification, longer than before")
        return original(route, body)

    monkeypatch.setattr(model_service, "response", replaced)
    with pytest.raises(SetupError, match="changed during provider identification"):
        provider(model_service)


def test_a_model_file_turned_into_a_symlink_is_refused(model_service, tmp_path):
    model = provider(model_service)
    moved = tmp_path / "moved.gguf"
    model_service.model_file.rename(moved)
    model_service.model_file.symlink_to(moved)
    with pytest.raises(SetupError, match="must not become a symlink"):
        model.verify_model()


def test_a_model_file_that_vanishes_cannot_be_checked(model_service):
    model = provider(model_service)
    model_service.model_file.unlink()
    with pytest.raises(SetupError, match="cannot be checked"):
        model.verify_model()


def test_a_request_that_is_not_finite_json_is_refused_before_transport(model_service):
    model = provider(model_service)
    before = len(model_service.requests)
    nan_content = float("nan")
    with pytest.raises(SetupError, match="not valid finite JSON"):
        model.call("POST", "/tokenize", {"content": nan_content})
    assert len(model_service.requests) == before


def test_a_server_that_is_not_ready_is_a_retryable_condition(model_service):
    model = provider(model_service)
    model_service.overrides["/props"] = (503, {"error": "loading"})
    with pytest.raises(ServiceNotReady, match="HTTP 503"):
        model.call("GET", "/props")


def test_a_model_file_growing_while_hashed_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "grow.gguf"
    path.write_bytes(b"12345678")
    config = extraction_config().model_copy(update={"max_model_bytes": 8, "hash_block_bytes": 4})
    real = hashlib.sha256

    class Growing:
        def __init__(self) -> None:
            self.inner = real()
            self.grown = False

        def update(self, data: bytes) -> None:
            self.inner.update(data)
            if not self.grown:
                self.grown = True
                with path.open("ab") as handle:
                    handle.write(b"9" * 16)

        def hexdigest(self) -> str:
            return self.inner.hexdigest()

    monkeypatch.setattr("anamnema.llama_provider.hashlib.sha256", Growing)
    with pytest.raises(SetupError, match="grew beyond configured size bounds"):
        hash_model(path, config)


def test_a_model_file_rewritten_in_place_while_hashed_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "rewritten.gguf"
    path.write_bytes(b"12345678")
    real = hashlib.sha256

    class Rewriting:
        def __init__(self) -> None:
            self.inner = real()

        def update(self, data: bytes) -> None:
            self.inner.update(data)
            os.utime(path, ns=(1_000_000_000, 1_000_000_000))

        def hexdigest(self) -> str:
            return self.inner.hexdigest()

    monkeypatch.setattr("anamnema.llama_provider.hashlib.sha256", Rewriting)
    hash_config = extraction_config()
    with pytest.raises(SetupError, match="changed while hashing"):
        hash_model(path, hash_config)


def test_an_unreadable_model_file_reports_the_failure_class_only(tmp_path):
    path = tmp_path / "locked.gguf"
    path.write_bytes(b"12345678")
    path.chmod(0)
    try:
        hash_config = extraction_config()
        with pytest.raises(SetupError, match=r"cannot be read \(PermissionError\)"):
            hash_model(path, hash_config)
    finally:
        path.chmod(0o600)
    assert Path(path).read_bytes() == b"12345678"
