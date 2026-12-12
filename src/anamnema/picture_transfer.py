"""Picture bytes through the memory service, in chunks no larger than a request may carry.

An upload is staged under the picture folder, in a place of the bearer's own (named by a digest of
the instance) and under an upload id the client chose; it starts by declaring the whole file's
size and SHA-256. Each chunk is appended at the exact offset the staging file has reached; the
same chunk sent again is accepted when it matches what is already there, and any other offset is
refused. Only a complete upload whose size and SHA-256 match the declaration is published, and the
publish (an ``image add``, ``replace`` or ``keep``) carries that SHA-256 so its receipt is bound to
the content.

A download names the picture and the SHA-256 it expects. The service answers a chunk only while
the picture's record and its file both still have that digest, so every chunk of one download
comes from the same immutable bytes, and the client checks the whole file before writing it.

The client side is here too: the ``image`` command through the service, whose waiting folder of
pasted pictures stays on the machine where the paste hook keeps it.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import json
import os
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any, Literal, cast

from pydantic import Field

from anamnema.file_lock import exclusive
from anamnema.graph_store import MemoryConflict
from anamnema.image_policy import ImagePolicy, image_policy
from anamnema.images import ImageRecords
from anamnema.images_capture import PasteCapture
from anamnema.memory_client import MemoryClient, Write, new_request_id
from anamnema.service_config import ServiceSettings
from anamnema.service_protocol import PICTURE_BYTES
from anamnema.setup_config import Nonempty, SetupError, StrictModel

UploadId = Annotated[str, Field(min_length=1, max_length=64, pattern="^[A-Za-z0-9]+$")]
Digest = Annotated[str, Field(pattern="^[0-9a-f]{64}$")]
UPLOADS = ".uploads"


class UploadCommand(StrictModel):
    """One step of an upload: ``begin`` declares the whole file, ``chunk`` carries its bytes."""

    action: Literal["begin", "chunk"]
    upload: UploadId
    size: Annotated[int, Field(gt=0)] | None = None
    sha256: Digest | None = None
    offset: Annotated[int, Field(ge=0)] | None = None
    data: str | None = None


class DownloadCommand(StrictModel):
    """One chunk of a picture, pinned to the SHA-256 the client expects."""

    id: Nonempty
    sha256: Digest
    offset: Annotated[int, Field(ge=0)] = 0
    length: Annotated[int, Field(gt=0)]


def chunk_bytes(max_request_bytes: int) -> int:
    """The raw bytes one chunk carries: base64 grows them by a third, and the request holds
    them with its other fields, so half the request bound leaves room for both."""
    return max_request_bytes // 2


class Uploads:
    """The staged uploads under the picture folder, one place per instance. Every step on a
    place runs under that place's file lock, so service workers in other processes take turns:
    two identical chunks at once advance the upload once, and a conflicting one is refused
    without touching what is staged. An upload is begun crash-safe: its empty bytes file first,
    then its declaration, written whole by rename; only the declaration says it was begun."""

    def __init__(self, policy: ImagePolicy, max_request_bytes: int) -> None:
        self.policy = policy
        self.chunk = chunk_bytes(max_request_bytes)

    @contextmanager
    def _place(self, instance: str, upload: str) -> Generator[tuple[Path, Path]]:
        place = hashlib.sha256(instance.encode()).hexdigest()[:32]
        folder = self.policy.kept_root() / UPLOADS / place
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        with exclusive(folder / ".lock", "picture staging"):
            yield folder / f"{upload}.json", folder / f"{upload}.part"

    def step(self, instance: str, request: UploadCommand) -> dict[str, Any]:
        """Begin an upload or append one chunk; the answer says how many bytes are staged.

        Raises:
            SetupError: When a field the step needs is missing, the file is over the picture
                bound, a chunk is over the chunk bound or not base64, or the upload was never
                begun.
            MemoryConflict: When an upload id is begun again with another size or digest, or a
                chunk does not continue the staged bytes.
        """
        if request.action == "begin":
            if request.size is None or request.sha256 is None:
                raise SetupError("an upload begins with the whole file's size and sha256")
            if request.size > self.policy.max_bytes:
                raise SetupError(f"image: {request.size} bytes, more than {self.policy.max_bytes}")
            declared = {"size": request.size, "sha256": request.sha256}
            with self._place(instance, request.upload) as (meta, part):
                if meta.is_file() and json.loads(meta.read_text(encoding="utf-8")) != declared:
                    raise MemoryConflict("this upload id was begun with another size or sha256")
                if not meta.is_file():
                    part.write_bytes(b"")
                    written = meta.with_name(f".{meta.name}.new")
                    written.write_text(json.dumps(declared), encoding="utf-8")
                    os.replace(written, meta)
                return self._answer(request.upload, part)
        if request.offset is None or request.data is None:
            raise SetupError("an upload chunk carries its offset and its data")
        try:
            raw = base64.b64decode(request.data, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise SetupError("an upload chunk's data is not base64") from exc
        if not raw or len(raw) > self.chunk:
            raise SetupError(f"an upload chunk carries 1 to {self.chunk} bytes")
        with self._place(instance, request.upload) as (meta, part):
            if not meta.is_file():
                raise SetupError("this upload was never begun")
            size = int(json.loads(meta.read_text(encoding="utf-8"))["size"])
            staged = part.read_bytes()
            end = request.offset + len(raw)
            if request.offset == len(staged) and end <= size:
                with part.open("ab") as stream:
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
            elif end > len(staged) or staged[request.offset : end] != raw:
                raise MemoryConflict(
                    f"this chunk does not continue the upload: {len(staged)} bytes are staged"
                )
            return self._answer(request.upload, part)

    def _answer(self, upload: str, part: Path) -> dict[str, Any]:
        return {"upload": upload, "received": part.stat().st_size, "chunk_bytes": self.chunk}

    def complete(self, instance: str, upload: str, sha256: str) -> bytes:
        """The staged bytes, only when they are whole and match the declared size and digest,
        and that digest is the one the publish names.

        Raises:
            SetupError: When the upload was never begun, is incomplete, or does not match.
        """
        with self._place(instance, upload) as (meta, part):
            if not meta.is_file():
                raise SetupError("this upload was never begun")
            declared = json.loads(meta.read_text(encoding="utf-8"))
            data = part.read_bytes()
        if declared["sha256"] != sha256:
            raise SetupError("the publish names another sha256 than the upload declared")
        if len(data) != declared["size"] or hashlib.sha256(data).hexdigest() != sha256:
            raise SetupError(
                f"the upload is not whole: {len(data)} of {declared['size']} bytes, or they do "
                "not match the declared sha256; nothing was published"
            )
        return data

    def discard(self, instance: str, upload: str) -> None:
        """Remove a published upload's staging files, its declaration first, so a crash between
        leaves bytes no declaration names; one already gone is no error."""
        with self._place(instance, upload) as (meta, part):
            meta.unlink(missing_ok=True)
            part.unlink(missing_ok=True)


def download(
    records: ImageRecords, instance: str, request: DownloadCommand, bound: int
) -> dict[str, Any]:
    """One chunk of the bearer's picture, from bytes that still have the pinned digest.

    Raises:
        MemoryConflict: When the picture's record no longer has the pinned digest.
        SetupError: When the file is missing, does not match its digest, or the chunk is over
            the bound.
    """
    if request.length > bound:
        raise SetupError(f"a download chunk is at most {bound} bytes")
    image, data = records.get(instance, request.id)
    if image.get("sha256") != request.sha256:
        raise MemoryConflict("the picture is not the one pinned by this download's sha256")
    if data is None or hashlib.sha256(data).hexdigest() != request.sha256:
        raise SetupError("the picture's file is missing here or does not match its digest")
    chunk = data[request.offset : request.offset + request.length]
    return {
        "id": request.id,
        "sha256": request.sha256,
        "size": len(data),
        "offset": request.offset,
        "data": base64.b64encode(chunk).decode("ascii"),
    }


# The image fields a record action sends, as the command line names them.
IMAGE_FIELDS = ("id", "kind", "query", "note", "entity", "role", "description", "reason")
# Sending an upload step again is safe: a begin with the same declaration and a chunk that
# matches the staged bytes change nothing.
STEP_AGAIN = "an upload step sent again changes nothing; run the command again"


def picture(
    args: argparse.Namespace,
    client: MemoryClient,
    service: ServiceSettings,
    once: Any,
) -> dict[str, Any]:
    """One ``image`` action: the paste folder here, bytes in chunks, or a record action;
    ``once`` sends a write once under its request id."""
    asked = getattr(args, "request_id", None)
    if args.action in ("add", "replace", "keep") and asked is not None:
        # The publish is recovered by its request id alone: no file is read, nothing is
        # uploaded and no paste is cleared.
        action = "add" if args.action == "keep" else args.action
        return client.write(service.image_command_path, {"action": action}, Write(asked, True))
    if args.action in ("pending", "drop", "keep"):
        return _paste(args, client, service, once)
    if args.action == "show" and args.out:
        return _download(args, client, service)
    if args.action in ("add", "replace"):
        data = _read(args.file)
        return _publish(args, client, service, once, (data, args.origin, args.session))
    body = {"action": args.action, **_fields(args)}
    if args.action in ("show", "list", "find"):
        return client.read(service.image_command_path, body)
    return once(args, client, service.image_command_path, body, ("id",))


def _fields(args: argparse.Namespace) -> dict[str, Any]:
    """The record fields the command line gave; an empty one is not given."""
    return {name: getattr(args, name, None) or None for name in IMAGE_FIELDS}


def _read(path: Path | None) -> bytes:
    if path is None:
        raise SetupError("image add and replace need --file")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise SetupError(f"image: reading {path}: {exc}") from exc


def _publish(
    args: argparse.Namespace,
    client: MemoryClient,
    service: ServiceSettings,
    once: Any,
    given: tuple[bytes, str, str | None],
) -> dict[str, Any]:
    """Upload the bytes in chunks, then publish them once by their digest."""
    data, origin, session = given
    client.require(PICTURE_BYTES)
    digest = hashlib.sha256(data).hexdigest()
    upload = new_request_id()
    path = service.image_upload_path
    begin = {"action": "begin", "upload": upload, "size": len(data), "sha256": digest}
    staged = client.write(path, begin, Write(None, state_hint=STEP_AGAIN, expect=("received",)))
    size = int(staged["chunk_bytes"])
    offset = int(staged["received"])
    while offset < len(data):
        piece = base64.b64encode(data[offset : offset + size]).decode("ascii")
        chunk = {"action": "chunk", "upload": upload, "offset": offset, "data": piece}
        staged = client.write(path, chunk, Write(None, state_hint=STEP_AGAIN, expect=("received",)))
        offset = int(staged["received"])
    shared = getattr(args, "shared_with", "") or ""
    body = {
        "action": "add" if args.action == "keep" else args.action,
        "id": getattr(args, "id", None),
        "kind": args.kind,
        "description": args.description or None,
        "upload": upload,
        "sha256": digest,
        "origin": origin,
        "session": session,
        "shared_with": [name.strip().lower() for name in shared.split(",") if name.strip()],
    }
    return cast(dict[str, Any], once(args, client, service.image_command_path, body, ("id",)))


def _download(
    args: argparse.Namespace, client: MemoryClient, service: ServiceSettings
) -> dict[str, Any]:
    """The picture in chunks pinned to the digest its record names, checked whole, then
    written at once: a partial or changed picture is never written."""
    asked = {"action": "show", **_fields(args)}
    image = client.read(service.image_command_path, asked)
    digest, size = str(image["sha256"]), int(image["bytes"])
    length = chunk_bytes(service.max_request_bytes)
    pieces: list[bytes] = []
    received = 0
    while received < size:
        body = {"id": args.id, "sha256": digest, "offset": received, "length": length}
        answer = client.read(service.image_download_path, body)
        piece = base64.b64decode(str(answer["data"]), validate=True)
        if not piece:
            break
        pieces.append(piece)
        received += len(piece)
    data = b"".join(pieces)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise SetupError("the picture came down incomplete or changed; nothing was written")
    out = Path(args.out)
    try:
        # A temporary file of this call's own, created exclusively beside the destination,
        # so no other download's bytes are ever published here; gone again on any failure.
        handle, name = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".part", dir=out.parent)
    except OSError as exc:
        raise SetupError(f"image: writing {out}: {exc}") from exc
    part = Path(name)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(part, out)
    except OSError as exc:
        part.unlink(missing_ok=True)
        raise SetupError(f"image: writing {out}: {exc}") from exc
    return {**image, "written_to": str(out)}


def _paste(
    args: argparse.Namespace, client: MemoryClient, service: ServiceSettings, once: Any
) -> dict[str, Any]:
    """The pasted pictures waiting here: listed or dropped here, or kept through the service
    and then cleared here."""
    capture = PasteCapture(image_policy(getattr(args, "images_config", None)))
    if args.action == "pending":
        return {
            "pending": [
                {"sha256": p.sha256, "file": str(p.path), "session": p.session, "at": p.at}
                for p in capture.pending()
            ]
        }
    if not args.pending:
        raise SetupError(f"image {args.action} needs --pending")
    item, taken = capture.take(args.pending)
    if args.action == "drop":
        if not args.reason:
            raise SetupError("image drop needs --reason")
        capture.decide(item)
        return {"sha256": item.sha256, "dropped": True, "reason": args.reason}
    if not (args.kind and args.description):
        raise SetupError("image keep needs --kind and --description")
    kept = _publish(args, client, service, once, (taken.data, "pasted by the owner", item.session))
    capture.decide(item)
    return kept
