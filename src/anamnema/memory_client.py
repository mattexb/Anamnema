"""The typed commands' one road to the memory: the configured service, never the stores.

Every typed read and write is one bounded POST to the same service address the hooks call,
with the same per-instance bearer. The client opens no database, holds no store credential and
has no fallback: when the service cannot be reached the command fails and says so.

Only two things prove a write was not applied: a failure before the request was sent, and an
explicit refusal in a versioned answer from the service itself. Anything else (a busy or
gateway status, a timeout, a dropped connection, an answer without the service's version) may
hide a committed write, so the outcome is reported unresolved. The client never sends a write
again on its own; a write that carries a request id can be looked up with ``--request-id``.
"""

from __future__ import annotations

import http.client
import json
import urllib.parse
import uuid
from dataclasses import dataclass
from typing import Any, cast

from anamnema.service_config import ServiceSettings
from anamnema.service_protocol import (
    API_HEADER,
    API_VERSION,
    FINISH_HEADER,
    REQUEST_HEADER,
    RESOLVE_HEADER,
)
from anamnema.setup_config import SetupError

HTTP_ERROR_FIRST = 400
SUCCESS_FIRST, SUCCESS_END = 200, 300
# Statuses only the service's own handler gives, for a request it refused before any effect.
REFUSALS = frozenset({401, 403, 404, 409, 413, 422})
HTTP_NOT_FOUND = 404
DETAIL_BYTES = 2048


class NotSent(SetupError):
    """The request never left this machine; nothing was applied."""


class Unresolved(SetupError):
    """A write was sent and no authoritative answer came back; it may or may not be applied.
    ``request`` is the id it was sent under, when it had one: the id a lookup asks after."""

    def __init__(self, message: str, request: str | None = None) -> None:
        super().__init__(message)
        self.request = request


class NoRecord(Unresolved):
    """A lookup the service answered with no record of the id: nothing was accepted under it
    when it looked. A write still on its way may yet be accepted, so this is not a failure of
    that write, only the authoritative absence of a record."""


class Refused(SetupError):
    """The service answered a write with a refusal before accepting it; ``status`` is its HTTP
    status, so a caller can tell input refused as invalid from a refusal for another cause."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class ServiceFailed(SetupError):
    """A read got no valid answer; a read changes nothing, so it can simply be asked again."""


def new_request_id() -> str:
    """A fresh id for one write; random, so it names nothing about the caller."""
    return uuid.uuid4().hex


@dataclass(frozen=True)
class Write:
    """How a write is sent: its request id, whether it only looks up an earlier outcome, the
    read that shows its state when it cannot be looked up, and the fields its result carries."""

    request_id: str | None
    resolve: bool = False
    state_hint: str = ""
    expect: tuple[str, ...] = ()
    finish: bool = False


@dataclass(frozen=True)
class MemoryClient:
    """One instance's calls to the selected memory service."""

    service: ServiceSettings
    bearer: str

    def read(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        """One read; any failure is a plain error, since nothing can have changed."""
        status, api, raw = self._post(path, body, {})
        if api != str(API_VERSION):
            raise ServiceFailed(_mismatch(api, status))
        if status >= HTTP_ERROR_FIRST:
            raise ServiceFailed(f"memory service answered HTTP {status}: {_detail(raw)}")
        return _object(raw, self.service)

    def write(self, path: str, body: dict[str, Any], write: Write) -> dict[str, Any]:
        """One write, sent once. Raises ``NotSent``, ``Unresolved`` or the service's refusal."""
        headers: dict[str, str] = {}
        if write.request_id is not None:
            headers[REQUEST_HEADER] = write.request_id
        if write.resolve:
            headers[RESOLVE_HEADER] = "1"
        if write.finish:
            headers[FINISH_HEADER] = "1"
        try:
            status, api, raw = self._post(path, body, headers)
        except ServiceFailed as exc:
            raise self._unresolved(write, str(exc)) from None
        if api == str(API_VERSION) and status in REFUSALS:
            if write.resolve and status == HTTP_NOT_FOUND:
                found = self._unresolved(write, f"HTTP {status}: {_detail(raw)}")
                raise NoRecord(str(found))
            if write.resolve:
                raise self._unresolved(write, f"HTTP {status}: {_detail(raw)}")
            raise Refused(status, f"memory service refused (HTTP {status}): {_detail(raw)}")
        if api != str(API_VERSION) or not SUCCESS_FIRST <= status < SUCCESS_END:
            raise self._unresolved(
                write, _mismatch(api, status) if api != str(API_VERSION) else f"HTTP {status}"
            )
        try:
            result = _object(raw, self.service)
        except SetupError as exc:
            raise self._unresolved(write, str(exc)) from None
        missing = [field for field in write.expect if field not in result]
        if missing:
            raise self._unresolved(write, f"answer without {', '.join(missing)}")
        return result

    def capabilities(self) -> set[str]:
        """What this service offers, read from its health route before a write needs it."""
        status, api, raw = self._request("GET", self.service.health_path, None, {})
        if api != str(API_VERSION) or status >= HTTP_ERROR_FIRST:
            raise ServiceFailed(
                _mismatch(api, status)
                if api != str(API_VERSION)
                else f"memory service health answered HTTP {status}"
            )
        offered: object = _object(raw, self.service).get("capabilities")
        if not isinstance(offered, list):
            return set()
        return {str(c) for c in cast(list[object], offered)}

    def require(self, capability: str) -> None:
        """Refuse before sending when the service does not offer what a write needs."""
        if capability not in self.capabilities():
            raise NotSent(
                f"memory service does not offer {capability!r}; update it before this "
                "command (nothing was sent)"
            )

    def _unresolved(self, write: Write, why: str) -> Unresolved:
        if write.request_id is None:
            how = write.state_hint or "read the current state before sending it again"
            return Unresolved(
                f"outcome unknown ({why}): the write may or may not be applied; {how}"
            )
        how = (
            f"look it up with the same command and --request-id {write.request_id}; "
            "a lookup never applies it"
        )
        if write.resolve:
            # A lookup that finds nothing proves nothing about the write it asks after.
            return Unresolved(
                f"lookup of request {write.request_id} gave no outcome ({why}); this does not "
                f"show the write failed or applied. Read the current state, or {how}",
                write.request_id,
            )
        return Unresolved(
            f"outcome unknown ({why}): the write may or may not be applied; {how}",
            write.request_id,
        )

    def _post(
        self, path: str, body: dict[str, Any], headers: dict[str, str]
    ) -> tuple[int, str | None, bytes]:
        payload = json.dumps(body).encode("utf-8")
        if len(payload) > self.service.max_request_bytes:
            raise NotSent("request exceeds the service's configured limit; nothing was sent")
        return self._request("POST", path, payload, headers)

    def _request(
        self, method: str, path: str, payload: bytes | None, extra: dict[str, str]
    ) -> tuple[int, str | None, bytes]:
        parts = urllib.parse.urlsplit(self.service.bind.url(path))
        kind = (
            http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        )
        timeout = self.service.client_timeout_seconds
        if method == "POST" and path == self.service.check_command_path:
            timeout = self.service.check_timeout_seconds
        connection = kind(parts.hostname or "", parts.port, timeout=timeout)
        headers = {
            "Authorization": f"Bearer {self.bearer}",
            API_HEADER: str(API_VERSION),
            **extra,
        }
        if payload is not None:
            headers["Content-Type"] = "application/json"
        try:
            try:
                connection.connect()
            except OSError as exc:
                raise NotSent(
                    f"memory service unreachable ({type(exc).__name__}); nothing was sent"
                ) from None
            try:
                connection.request(method, parts.path, body=payload, headers=headers)
                answer = connection.getresponse()
                raw = answer.read(self.service.max_response_bytes + 1)
            except (http.client.HTTPException, OSError) as exc:
                raise ServiceFailed(f"answer lost ({type(exc).__name__})") from None
        finally:
            connection.close()
        return answer.status, answer.getheader(API_HEADER), raw


def _mismatch(api: str | None, status: int) -> str:
    if api is None:
        return f"an answer without the service's version (HTTP {status}): not from the service"
    return (
        f"memory service version mismatch: it speaks API {api}, this client {API_VERSION}; "
        "update the older side"
    )


def _object(raw: bytes, service: ServiceSettings) -> dict[str, Any]:
    if len(raw) > service.max_response_bytes:
        raise SetupError("memory service answer exceeds the configured limit")
    try:
        data: object = json.loads(raw.decode("utf-8"))
    except UnicodeError, json.JSONDecodeError:
        raise SetupError("memory service answer is not JSON") from None
    if not isinstance(data, dict):
        raise SetupError("memory service answer is not an object")
    return cast(dict[str, Any], data)


def _detail(raw: bytes) -> str:
    """The reason a service error carries, bounded; never the request or a credential."""
    try:
        data: object = json.loads(raw[:DETAIL_BYTES].decode("utf-8", "replace"))
    except json.JSONDecodeError:
        return "no reason given"
    detail: object = cast(dict[str, object], data).get("detail") if isinstance(data, dict) else None
    return str(detail)[:DETAIL_BYTES] if detail else "no reason given"
