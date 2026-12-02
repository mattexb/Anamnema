"""Prepared inputs: policy refusals, bounds, digests and manifests that lie about their window."""

import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from test_batch_prepare import inputs as inputs
from test_batch_prepare import window as window

from anamnema.archive_models import canonical
from anamnema.batch_prepare import (
    PreparationPolicy,
    PreparedInputs,
    PreparedManifest,
    preparation_policy,
)
from anamnema.setup_config import SetupError


def test_a_policy_with_shared_names_or_open_modes_is_refused() -> None:
    raw = preparation_policy().model_dump(mode="json")
    for changed in ({"file_mode": 0o644}, {"lock_file": raw["payload_file"]}):
        dumps = json.dumps({**raw, **changed})
        with pytest.raises(ValidationError, match="private local files"):
            PreparationPolicy.model_validate_json(dumps)


def test_an_unreadable_policy_is_a_setup_error(tmp_path: Path) -> None:
    with pytest.raises(SetupError, match="policy cannot be read"):
        preparation_policy(tmp_path / "absent.json")


@pytest.mark.parametrize("root", [Path("relative"), Path("/")])
def test_the_root_is_an_explicit_absolute_non_root_directory(root: Path) -> None:
    inputs_policy = preparation_policy()
    with pytest.raises(SetupError, match="explicit absolute non-root"):
        PreparedInputs(root, inputs_policy)


def test_an_identity_must_be_a_content_digest(inputs: PreparedInputs) -> None:
    with pytest.raises(SetupError, match="must be a content digest"):
        inputs.manifest("fixture", "not-a-digest")
    with pytest.raises(SetupError, match="must be a content digest"):
        inputs.manifest("fixture", "G" * 64)


def test_a_window_over_the_compressed_or_manifest_bound_is_refused(tmp_path: Path, window) -> None:
    policy = preparation_policy()
    small_payload = PreparedInputs(
        tmp_path / "a", policy.model_copy(update={"max_compressed_bytes": 1})
    )
    with pytest.raises(SetupError, match="compressed byte bound"):
        small_payload.save(window)
    small_manifest = PreparedInputs(
        tmp_path / "b", policy.model_copy(update={"max_manifest_bytes": 10})
    )
    with pytest.raises(SetupError, match="manifest exceeds"):
        small_manifest.save(window)
    assert not (tmp_path / "a").exists()
    assert not (tmp_path / "b").exists()


def test_a_window_with_more_records_than_the_bound_is_refused(tmp_path: Path, window) -> None:
    policy = preparation_policy().model_copy(update={"max_records": 2})
    preparedinputs = PreparedInputs(tmp_path / "records", policy)
    with pytest.raises(SetupError, match="record bound exceeded"):
        preparedinputs.save(window)


def test_a_payload_rewritten_with_other_bytes_of_the_same_size_is_not_removed(
    inputs: PreparedInputs, window
) -> None:
    path = inputs.save(window)
    payload = path.parent / inputs.policy.payload_file
    payload.write_bytes(b"x" * payload.stat().st_size)
    with pytest.raises(SetupError, match="payload changed; nothing removed"):
        inputs.remove_payload("fixture", path.parent.name)
    assert payload.is_file()


def test_a_manifest_that_names_another_session_than_its_window_is_refused(
    inputs: PreparedInputs, window
) -> None:
    path = inputs.save(window)
    manifest = PreparedManifest.model_validate_json(path.read_bytes())
    forged = manifest.model_copy(update={"session": "another-session"})
    data = canonical(forged.model_dump(mode="json"))
    identity = hashlib.sha256(data).hexdigest()
    folder = path.parent.parent / identity
    inputs.files.directory(folder)
    inputs.files.save(
        folder / inputs.policy.payload_file, (path.parent / inputs.policy.payload_file).read_bytes()
    )
    inputs.files.save(folder / inputs.policy.manifest_file, data)
    with pytest.raises(SetupError, match="scope or source identities differ"):
        inputs.load("fixture", identity)
