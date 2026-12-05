"""Private pinned partials: explicit retry, validated HTTP ranges, full-pin publication."""

import hashlib
import os
import re
import time
from collections.abc import Generator
from contextlib import contextmanager
from http.client import HTTPException, HTTPResponse, IncompleteRead
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, cast
from urllib.error import HTTPError
from urllib.request import OpenerDirector, Request

from anamnema.setup_config import SetupError

if TYPE_CHECKING:
    from anamnema.private_files import PrivateFiles
    from anamnema.resource_download import DownloadPolicy, PinnedResource


class DownloadInterrupted(SetupError):
    """The partial remains private and may be resumed by another explicit fetch."""


class DownloadRejected(SetupError):
    """Protocol or pin failure: discard these bytes, never publish or resume them."""


def _cleanup_failure(
    primary: BaseException | None, error: OSError, operation: str
) -> BaseException:
    detail = (
        f"partial {operation} also failed ({type(error).__name__}); persistence is not guaranteed"
    )
    if primary is None:
        return SetupError(detail)
    if isinstance(primary, DownloadInterrupted | DownloadRejected):
        combined = type(primary)(f"{primary}; {detail}")
        combined.__cause__ = primary
        return combined
    primary.add_note(detail)
    return primary


@contextmanager
def _durable(output: BinaryIO) -> Generator[None]:
    """Close exactly once; cleanup errors must not replace the initiating transfer failure."""
    failure: BaseException | None = None
    try:
        yield
    except BaseException as error:
        failure = error
    try:
        output.flush()
        os.fsync(output.fileno())
    except OSError as error:
        failure = _cleanup_failure(failure, error, "sync")
    try:
        output.close()
    except OSError as error:
        failure = _cleanup_failure(failure, error, "close")
    if failure is not None:
        raise failure


def _interrupted(resource: PinnedResource, output: BinaryIO, reason: str) -> DownloadInterrupted:
    return DownloadInterrupted(
        f"resource transfer interrupted ({reason}); retained {output.tell()} of "
        f"{resource.size_bytes} pinned bytes; retry fetch to resume"
    )


def _prefix(output: BinaryIO, size: int, chunk: int) -> str:
    checksum = hashlib.sha256()
    output.seek(0)
    remaining = size
    while remaining:
        block = output.read(min(chunk, remaining))
        if not block:
            raise DownloadRejected("resource partial changed during verification")
        checksum.update(block)
        remaining -= len(block)
    return checksum.hexdigest()


def _start(response: HTTPResponse, received: int, resource: PinnedResource) -> int:
    if response.headers.get("Content-Encoding", "identity").lower() != "identity":
        raise DownloadRejected("resource server ignored the identity encoding request")
    if response.status == 200:
        return 0
    if response.status != 206 or not received:
        raise DownloadRejected(
            "resource server did not return a complete artifact or requested range"
        )
    match = re.fullmatch(
        r"bytes ([0-9]+)-([0-9]+)/([0-9]+)", response.headers.get("Content-Range", "")
    )
    expected = (received, resource.size_bytes - 1, resource.size_bytes)
    if match is None or tuple(map(int, match.groups())) != expected:
        raise DownloadRejected("resource server returned an invalid pinned Content-Range")
    return received


def _copy(
    response: HTTPResponse,
    output: BinaryIO,
    resource: PinnedResource,
    policy: DownloadPolicy,
    deadline: float,
) -> None:
    while output.tell() < resource.size_bytes:
        if time.monotonic() >= deadline:
            raise _interrupted(resource, output, "whole-transfer time budget exceeded")
        try:
            block = response.read(min(policy.chunk_bytes, resource.size_bytes - output.tell()))
        except IncompleteRead as exc:
            block = exc.partial
            if output.tell() + len(block) > resource.size_bytes:
                raise DownloadRejected("resource transfer exceeds its pinned size") from exc
            output.write(block)
            raise _interrupted(resource, output, "IncompleteRead") from exc
        if not block:
            raise _interrupted(resource, output, "short stream before pinned size")
        output.write(block)
    if time.monotonic() >= deadline:
        raise _interrupted(resource, output, "whole-transfer time budget exceeded")
    if response.read(1):
        raise DownloadRejected("resource transfer exceeds its pinned size")
    if time.monotonic() >= deadline:
        raise _interrupted(resource, output, "whole-transfer time budget exceeded")


def resume_transfer(
    resource: PinnedResource,
    partial: Path,
    policy: DownloadPolicy,
    files: PrivateFiles,
    opener: OpenerDirector,
) -> None:
    """Rehash resumed bytes and publish nothing; the caller owns lock and publication."""
    descriptor = os.open(
        partial, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, files.file_mode
    )
    output = os.fdopen(descriptor, "r+b")
    try:
        files.check_file(output.fileno())
    except BaseException:
        output.close()
        raise
    with _durable(output):
        received = os.fstat(output.fileno()).st_size
        if received > resource.size_bytes:
            raise DownloadRejected("resource partial exceeds its pinned size")
        if received == resource.size_bytes:
            if _prefix(output, received, policy.chunk_bytes) != resource.sha256:
                raise DownloadRejected("resource partial checksum differs from its pin")
            return
        output.seek(received)
        headers = {"Accept-Encoding": "identity"}
        if received:
            headers["Range"] = f"bytes={received}-"
        address = str(resource.url).removeprefix("https://")
        request = Request(f"https://{address}", headers=headers)
        deadline = time.monotonic() + policy.transfer_seconds
        try:
            with opener.open(
                request, timeout=min(policy.idle_seconds, policy.transfer_seconds)
            ) as raw:
                response = cast(HTTPResponse, raw)
                start = _start(response, received, resource)
                if not start:
                    output.seek(0)
                    output.truncate()
                _copy(response, output, resource, policy, deadline)
            if _prefix(output, resource.size_bytes, policy.chunk_bytes) != resource.sha256:
                raise DownloadRejected("resource transfer checksum differs from its pin")
        except HTTPError as exc:
            if exc.code == 416:
                raise DownloadRejected(
                    "resource server refused the requested range (HTTP 416); partial discarded; "
                    "retry fetch to start from zero"
                ) from exc
            raise _interrupted(resource, output, f"HTTP {exc.code}") from exc
        except (OSError, HTTPException) as exc:
            raise _interrupted(resource, output, type(exc).__name__) from exc
