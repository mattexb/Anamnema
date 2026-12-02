"""The picture policy, and what a picture's bytes are, for the store and the hooks alike.

Ported from the source project (7b8d1c9, alignment feature 10, 2026-11-28): ``settings_images.py`` and
``recognise`` of ``images.py``. Kept apart from ``images`` so the turn-end hook, which never loads
the store driver, can save pasted pictures. ``root`` and ``pending_dir`` have no default: pictures
are off until the operator names their folders (``config/images.json``).
"""

import hashlib
import re
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Annotated, Self

from pydantic import Field, ValidationError, model_validator

from anamnema.setup_config import Nonempty, SetupError, StrictModel

# A place or kind is one folder name: no separators, no dots in front.
FOLDER_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def _check_signature(ext: str, signature: tuple[tuple[int, str], ...]) -> None:
    """A file type's signature must have at least one pair, and no empty offset or bytes."""
    if not signature:
        raise ValueError(f"images.formats.{ext} needs at least one [offset, hex] pair")
    for offset, magic in signature:
        if offset < 0 or not bytes.fromhex(magic):
            raise ValueError(f"images.formats.{ext}: an offset or signature is empty")


class ImagePolicy(StrictModel):
    """Where pictures are kept, which file types, and how they come back with notes."""

    root: Path | None = None
    shared_place: Nonempty
    protected_kinds: tuple[Nonempty, ...]
    formats: dict[str, tuple[tuple[int, str], ...]]
    max_bytes: Annotated[int, Field(gt=0)]
    image_label: Nonempty
    sighting_label: Nonempty
    pending_dir: Path | None = None
    find_limit: Annotated[int, Field(gt=0)]
    recall_floor: Annotated[float, Field(ge=0, le=1)]
    recall_limit: Annotated[int, Field(ge=0)]
    recall_words: tuple[Nonempty, ...]

    @model_validator(mode="after")
    def plain_names(self) -> Self:
        for name in (self.shared_place, *self.protected_kinds, *self.formats):
            if not FOLDER_NAME.match(name):
                raise ValueError(f"images: {name!r} is not a plain lower-case name")
        for path in (self.root, self.pending_dir):
            if path is not None and not path.is_absolute():
                raise ValueError("images: root and pending_dir must be absolute paths")
        for ext, signature in self.formats.items():
            _check_signature(ext, signature)
        return self

    def kept_root(self) -> Path:
        """The configured root; pictures are off without one."""
        if self.root is None:
            raise SetupError("images: no root is configured (config/images.json root)")
        return self.root


def image_policy(path: Path | None = None) -> ImagePolicy:
    """The packaged picture policy, or an explicit replacement."""
    try:
        raw = (
            path.read_text(encoding="utf-8")
            if path
            else files("anamnema").joinpath("config/images.json").read_text(encoding="utf-8")
        )
        return ImagePolicy.model_validate_json(raw)
    except (OSError, UnicodeError, ValidationError) as exc:
        raise SetupError(f"invalid image policy ({type(exc).__name__})") from exc


@dataclass(frozen=True)
class Picture:
    """The bytes of one picture with what they were found to be."""

    data: bytes
    sha256: str
    ext: str


def recognise(data: bytes, policy: ImagePolicy) -> Picture:
    """The picture's hash and file type, from its leading bytes."""
    if not data:
        raise SetupError("image: no bytes")
    if len(data) > policy.max_bytes:
        raise SetupError(f"image: {len(data)} bytes, more than {policy.max_bytes}")
    for ext, signature in policy.formats.items():
        if all(
            data[offset : offset + len(bytes.fromhex(magic))] == bytes.fromhex(magic)
            for offset, magic in signature
        ):
            return Picture(data, hashlib.sha256(data).hexdigest(), ext)
    raise SetupError(f"image: not one of {', '.join(policy.formats)}")


def folder(name: str, what: str) -> str:
    """A place or kind as a plain folder name."""
    if not FOLDER_NAME.match(name):
        raise SetupError(f"{what} {name!r} is not a plain lower-case name")
    return name
