"""The picture policy's refusals, and what a picture's bytes are."""

import json
from pathlib import Path
from typing import Any

import pytest

from anamnema.image_policy import ImagePolicy, folder, image_policy, recognise
from anamnema.setup_config import SetupError

PNG = b"\x89PNG\r\n\x1a\n" + b"a picture of the rack"


def policy_data(**changes: Any) -> dict[str, Any]:
    data = json.loads(image_policy().model_dump_json())
    return {**data, **changes}


def build(**changes: Any) -> ImagePolicy:
    return ImagePolicy.model_validate_json(json.dumps(policy_data(**changes)))


def test_a_name_that_is_not_a_plain_folder_is_refused() -> None:
    for changes in (
        {"shared_place": "Shared Place"},
        {"protected_kinds": ["../identity"]},
        {"formats": {"PNG": [[0, "89"]]}},
    ):
        with pytest.raises(ValueError, match="not a plain lower-case name"):
            build(**changes)


def test_a_relative_root_or_pending_folder_is_refused() -> None:
    for changes in ({"root": "images"}, {"pending_dir": "pending"}):
        with pytest.raises(ValueError, match="must be absolute"):
            build(**changes)


def test_a_format_needs_a_signature_with_bytes_at_a_real_offset() -> None:
    with pytest.raises(ValueError, match="needs at least one"):
        build(formats={"png": []})
    for signature in ([[-1, "89"]], [[0, ""]]):
        with pytest.raises(ValueError, match="offset or signature is empty"):
            build(formats={"png": signature})


def test_pictures_are_off_until_a_root_is_named(tmp_path: Path) -> None:
    assert image_policy().root is None
    unrooted_policy = image_policy()
    with pytest.raises(SetupError, match="no root is configured"):
        unrooted_policy.kept_root()
    named = build(root=str(tmp_path))
    assert named.kept_root() == tmp_path


def test_a_policy_file_is_read_and_a_bad_one_refused(tmp_path: Path) -> None:
    good = tmp_path / "images.json"
    good.write_text(json.dumps(policy_data(max_bytes=64)), encoding="utf-8")
    assert image_policy(good).max_bytes == 64
    with pytest.raises(SetupError, match="invalid image policy"):
        image_policy(tmp_path / "absent.json")
    good.write_text("{}", encoding="utf-8")
    with pytest.raises(SetupError, match="invalid image policy"):
        image_policy(good)


def test_bytes_are_recognised_by_their_signature_and_hashed() -> None:
    picture = recognise(PNG, image_policy())
    assert picture.ext == "png"
    assert len(picture.sha256) == 64
    assert picture.data == PNG
    riff = b"RIFF" + b"\x00\x00\x00\x00" + b"WEBP" + b"data"
    assert recognise(riff, image_policy()).ext == "webp"


def test_empty_oversize_and_unknown_bytes_are_refused() -> None:
    small = build(max_bytes=10)
    with pytest.raises(SetupError, match="no bytes"):
        recognise(b"", small)
    with pytest.raises(SetupError, match="more than 10"):
        recognise(PNG, small)
    format_policy = image_policy()
    with pytest.raises(SetupError, match="not one of png, jpg, gif, webp"):
        recognise(b"plain text, no picture", format_policy)


def test_a_folder_name_is_checked_with_what_it_names() -> None:
    assert folder("shared", "place") == "shared"
    with pytest.raises(SetupError, match="place 'Bad/Name' is not a plain"):
        folder("Bad/Name", "place")
