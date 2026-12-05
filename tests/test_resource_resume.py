"""Resume the real download/publication path without downloading a remote model."""

import io
import urllib.error
from http.client import HTTPMessage, IncompleteRead
from typing import Any

import pytest
from test_resource_download import downloads as downloads
from test_resource_download import resource as resource

from anamnema.archive_models import digest
from anamnema.resource_transfer import DownloadInterrupted, DownloadRejected
from anamnema.setup_config import SetupError

WEIGHTS = b"synthetic weights"


class Response(io.BytesIO):
    def __init__(self, data: bytes = WEIGHTS, status: int = 200, **headers: str):
        super().__init__(data)
        self.status = status
        self.headers = HTTPMessage()
        for key, value in headers.items():
            self.headers[key.replace("_", "-")] = value


def open_with(monkeypatch, response: Response, requests: list[Any]) -> None:
    class Opener:
        def open(self, request, timeout):
            assert timeout > 0
            requests.append(request)
            return response

    monkeypatch.setattr(
        "anamnema.resource_download.urllib.request.build_opener", lambda *_: Opener()
    )


def partial_path(downloads, resource):
    return downloads.root / (".download-" + digest(resource.model_dump(mode="json")) + ".part")


def seed(downloads, resource, data: bytes):
    downloads.files.directory(downloads.root)
    partial = partial_path(downloads, resource)
    downloads.files.save(partial, data)
    return partial


def test_short_stream_is_kept_then_resumed_at_its_actual_offset(downloads, resource, monkeypatch):
    requests: list[Any] = []
    open_with(monkeypatch, Response(WEIGHTS[:8]), requests)
    with pytest.raises(DownloadInterrupted, match="short stream.*retained 8 of 17"):
        downloads.fetch(resource)
    partial = partial_path(downloads, resource)
    assert partial.read_bytes() == WEIGHTS[:8]
    assert partial.stat().st_mode & 0o777 == 0o600
    assert not (downloads.root / resource.filename).exists()
    open_with(monkeypatch, Response(WEIGHTS[8:], 206, Content_Range="bytes 8-16/17"), requests)
    path, reused = downloads.fetch(resource)
    assert not reused and path.read_bytes() == WEIGHTS
    assert requests[0].get_header("Range") is None
    assert requests[1].get_header("Range") == "bytes=8-"
    assert not partial.exists()


@pytest.mark.parametrize(
    "error", [TimeoutError(), ConnectionResetError(), IncompleteRead(WEIGHTS[4:6], 11)]
)
def test_read_errors_preserve_received_bytes_and_say_transport_not_checksum(
    downloads, resource, monkeypatch, error
):
    class Broken(Response):
        def read(self, size=-1):
            if self.tell() >= 4:
                raise error
            return super().read(size)

    open_with(monkeypatch, Broken(), [])
    with pytest.raises(DownloadInterrupted, match=type(error).__name__) as raised:
        downloads.fetch(resource)
    expected = WEIGHTS[:6] if isinstance(error, IncompleteRead) else WEIGHTS[:4]
    assert partial_path(downloads, resource).read_bytes() == expected
    assert "checksum" not in str(raised.value)
    assert not (downloads.root / resource.filename).exists()


@pytest.mark.parametrize(
    "content_range",
    [None, "bytes 0-16/17", "bytes 8-16/18", "bytes 8-15/17", "bytes 8-16/*", "garbage"],
)
def test_invalid_ranges_are_not_appended_or_published(
    downloads, resource, monkeypatch, content_range
):
    partial = seed(downloads, resource, WEIGHTS[:8])
    headers = {} if content_range is None else {"Content_Range": content_range}
    open_with(monkeypatch, Response(WEIGHTS[8:], 206, **headers), [])
    with pytest.raises(DownloadRejected, match="Content-Range"):
        downloads.fetch(resource)
    assert not partial.exists()
    assert not (downloads.root / resource.filename).exists()


def test_ignored_range_replaces_partial_not_appends(downloads, resource, monkeypatch):
    seed(downloads, resource, WEIGHTS[:8])
    requests: list[Any] = []
    open_with(monkeypatch, Response(), requests)
    assert downloads.fetch(resource)[0].read_bytes() == WEIGHTS
    assert requests[0].get_header("Range") == "bytes=8-"


def test_a_complete_partial_is_verified_and_published_without_network(
    downloads, resource, monkeypatch
):
    partial = seed(downloads, resource, WEIGHTS)
    monkeypatch.setattr(
        "anamnema.resource_download.urllib.request.build_opener", lambda *_: object()
    )
    assert downloads.fetch(resource)[0].read_bytes() == WEIGHTS
    assert not partial.exists()


@pytest.mark.parametrize("data", [b"x" * 17, WEIGHTS + b"extra"])
def test_invalid_complete_partial_is_rejected_without_network(
    downloads, resource, monkeypatch, data
):
    partial = seed(downloads, resource, data)
    monkeypatch.setattr(
        "anamnema.resource_download.urllib.request.build_opener", lambda *_: object()
    )
    with pytest.raises(DownloadRejected, match="pin"):
        downloads.fetch(resource)
    assert not partial.exists()


def test_a_bad_prefix_is_detected_by_the_full_pin_after_resume(downloads, resource, monkeypatch):
    partial = seed(downloads, resource, b"xxxxxxxx")
    open_with(monkeypatch, Response(WEIGHTS[8:], 206, Content_Range="bytes 8-16/17"), [])
    with pytest.raises(DownloadRejected, match="checksum"):
        downloads.fetch(resource)
    assert not partial.exists()


def test_encoded_response_is_rejected(downloads, resource, monkeypatch):
    open_with(monkeypatch, Response(Content_Encoding="gzip"), [])
    with pytest.raises(DownloadRejected, match="encoding"):
        downloads.fetch(resource)


@pytest.mark.parametrize("when", ["after-first", "after-last", "after-eof"])
def test_whole_transfer_deadline_keeps_progress_without_publishing(
    downloads, resource, monkeypatch, when
):
    clock = [0.0]
    monkeypatch.setattr("anamnema.resource_transfer.time.monotonic", lambda: clock[0])

    class Slow(Response):
        def read(self, size=-1):
            data = super().read(size)
            expired = (
                when == "after-first"
                or (when == "after-last" and self.tell() == len(WEIGHTS))
                or (when == "after-eof" and not data)
            )
            if expired:
                clock[0] = 6.0
            return data

    open_with(monkeypatch, Slow(), [])
    with pytest.raises(DownloadInterrupted, match="time budget"):
        downloads.fetch(resource)
    assert partial_path(downloads, resource).read_bytes() == (
        WEIGHTS[:4] if when == "after-first" else WEIGHTS
    )
    assert not (downloads.root / resource.filename).exists()


def test_an_overlong_incomplete_read_is_rejected(downloads, resource, monkeypatch):
    class Broken(Response):
        def read(self, size=-1):
            raise IncompleteRead(WEIGHTS + b"extra", 0)

    open_with(monkeypatch, Broken(), [])
    with pytest.raises(DownloadRejected, match="exceeds"):
        downloads.fetch(resource)
    assert not partial_path(downloads, resource).exists()


def test_a_partial_shrinking_during_verification_is_rejected(downloads, resource, monkeypatch):
    from anamnema import resource_transfer

    partial = seed(downloads, resource, WEIGHTS)
    prefix = resource_transfer._prefix

    def shrink(output, size, chunk):
        output.truncate(0)
        return prefix(output, size, chunk)

    monkeypatch.setattr(resource_transfer, "_prefix", shrink)
    with pytest.raises(DownloadRejected, match="changed during verification"):
        downloads.fetch(resource)
    assert not partial.exists()


def test_complete_bytes_survive_a_publication_failure_for_explicit_retry(
    downloads, resource, monkeypatch
):
    from anamnema import resource_download

    original = resource_download.os.link
    open_with(monkeypatch, Response(), [])

    def fail(*_args, **_kwargs):
        raise OSError("private filesystem diagnostic")

    monkeypatch.setattr(resource_download.os, "link", fail)
    with pytest.raises(SetupError, match="transfer failed.*OSError"):
        downloads.fetch(resource)
    assert partial_path(downloads, resource).read_bytes() == WEIGHTS
    monkeypatch.setattr(resource_download.os, "link", original)
    monkeypatch.setattr(
        "anamnema.resource_download.urllib.request.build_opener", lambda *_: object()
    )
    assert downloads.fetch(resource)[0].read_bytes() == WEIGHTS


def test_public_or_symlinked_partials_are_not_modified(downloads, resource, monkeypatch):
    partial = seed(downloads, resource, WEIGHTS[:8])
    partial.chmod(0o644)
    open_with(monkeypatch, Response(), [])
    with pytest.raises(SetupError, match="private"):
        downloads.fetch(resource)
    assert partial.read_bytes() == WEIGHTS[:8]
    partial.unlink()
    target = downloads.root / "operator-file"
    target.write_bytes(b"untouched")
    partial.symlink_to(target)
    with pytest.raises(SetupError):
        downloads.fetch(resource)
    assert target.read_bytes() == b"untouched"
    assert partial.is_symlink()


def test_connection_error_does_not_expose_signed_url_or_discard_prefix(
    downloads, resource, monkeypatch
):
    partial = seed(downloads, resource, WEIGHTS[:8])

    class Opener:
        def open(self, *_args, **_kwargs):
            raise urllib.error.URLError("https://private.example/?token=secret")

    monkeypatch.setattr(
        "anamnema.resource_download.urllib.request.build_opener", lambda *_: Opener()
    )
    with pytest.raises(DownloadInterrupted, match="URLError") as raised:
        downloads.fetch(resource)
    assert "token" not in str(raised.value)
    assert partial.read_bytes() == WEIGHTS[:8]


def fail_http(monkeypatch, status: int, requests: list[Any]) -> None:
    class Opener:
        def open(self, request, timeout):
            requests.append(request)
            raise urllib.error.HTTPError(request.full_url, status, "private remote text", {}, None)

    monkeypatch.setattr(
        "anamnema.resource_download.urllib.request.build_opener", lambda *_: Opener()
    )


def test_http_416_discards_the_partial_and_the_next_fetch_starts_at_zero(
    downloads, resource, monkeypatch
):
    partial = seed(downloads, resource, WEIGHTS[:8])
    requests: list[Any] = []
    fail_http(monkeypatch, 416, requests)
    with pytest.raises(DownloadRejected, match="HTTP 416.*start from zero"):
        downloads.fetch(resource)
    assert not partial.exists()
    assert not (downloads.root / resource.filename).exists()
    open_with(monkeypatch, Response(), requests)
    assert downloads.fetch(resource)[0].read_bytes() == WEIGHTS
    assert [request.get_header("Range") for request in requests] == ["bytes=8-", None]


@pytest.mark.parametrize("status", [500, 503])
def test_http_server_errors_keep_the_partial_for_a_later_resume(
    downloads, resource, monkeypatch, status
):
    partial = seed(downloads, resource, WEIGHTS[:8])
    requests: list[Any] = []
    fail_http(monkeypatch, status, requests)
    with pytest.raises(DownloadInterrupted, match=f"HTTP {status}") as raised:
        downloads.fetch(resource)
    assert "private remote" not in str(raised.value)
    assert partial.read_bytes() == WEIGHTS[:8]
    open_with(monkeypatch, Response(WEIGHTS[8:], 206, Content_Range="bytes 8-16/17"), requests)
    assert downloads.fetch(resource)[0].read_bytes() == WEIGHTS
    assert all(request.get_header("Range") == "bytes=8-" for request in requests)


@pytest.mark.parametrize("operation", ["flush", "fsync", "close"])
@pytest.mark.parametrize("status", [416, 503])
def test_cleanup_failure_does_not_hide_the_http_failure_or_change_rejection_policy(
    downloads, resource, monkeypatch, operation, status
):
    from anamnema import resource_transfer

    partial = seed(downloads, resource, WEIGHTS[:8])
    fail_http(monkeypatch, status, [])
    original = resource_transfer.os.fdopen

    class Output:
        def __init__(self, stream):
            self.stream = stream

        def __getattr__(self, name):
            return getattr(self.stream, name)

        def flush(self):
            if operation == "flush":
                raise OSError("private sync diagnostic")
            return self.stream.flush()

        def close(self):
            self.stream.close()
            if operation == "close":
                raise OSError("private close diagnostic")

    def fail_sync(_descriptor):
        raise OSError("private fsync diagnostic")

    monkeypatch.setattr(resource_transfer.os, "fdopen", lambda *a, **k: Output(original(*a, **k)))
    if operation == "fsync":
        monkeypatch.setattr(resource_transfer.os, "fsync", fail_sync)
    expected = DownloadRejected if status == 416 else DownloadInterrupted
    with pytest.raises(expected, match=f"HTTP {status}") as raised:
        downloads.fetch(resource)
    message = str(raised.value)
    assert "also failed (OSError)" in message
    assert "persistence is not guaranteed" in message
    assert "private" not in message
    assert partial.exists() == (status == 503)
    assert not (downloads.root / resource.filename).exists()


def test_sync_failure_after_a_clean_transfer_is_a_failure_not_publication(
    downloads, resource, monkeypatch
):
    from anamnema import resource_transfer

    open_with(monkeypatch, Response(), [])

    def fail_sync(_descriptor):
        raise OSError("private sync diagnostic")

    monkeypatch.setattr(resource_transfer.os, "fsync", fail_sync)
    with pytest.raises(SetupError, match="partial sync also failed"):
        downloads.fetch(resource)
    assert not (downloads.root / resource.filename).exists()


def test_cancel_is_preserved_if_sync_also_fails():
    from anamnema.resource_transfer import _cleanup_failure

    original = KeyboardInterrupt()
    failure = _cleanup_failure(original, OSError("private"), "sync")
    assert failure is original
    assert "sync also failed" in original.__notes__[0]
