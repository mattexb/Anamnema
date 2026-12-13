"""Single-machine llama.cpp transport, exact token preflight and model-file identity."""

from __future__ import annotations

import hashlib
import http.client
import os
import ssl
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path

from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError

from anamnema.archive_models import canonical, digest
from anamnema.extraction_config import ExtractionConfig
from anamnema.model_attestation import RemoteModelAttestation, read_attestation
from anamnema.model_provider import Provider
from anamnema.readiness import ServiceNotReady
from anamnema.setup_config import Endpoint, RemoteEndpoint, SetupError

OBJECT = TypeAdapter(dict[str, JsonValue])


class LlamaProvider:
    """The reviewed llama.cpp route: the local endpoint, or the configured HTTPS model whose
    certificate and host name are verified before any request (and its bearer) is sent;
    no proxy or redirect handling."""

    def __init__(
        self,
        endpoint: Endpoint,
        config: ExtractionConfig,
        model_file: Path,
        token: str | None = None,
    ) -> None:
        self.endpoint: Endpoint | RemoteEndpoint = config.model_https or endpoint
        self.config = config
        self._tls: ssl.SSLContext | None = None
        if config.model_https is not None:
            try:
                self._tls = ssl.create_default_context(cafile=config.model_ca_file)
            except (OSError, ssl.SSLError) as exc:
                raise SetupError(f"model CA file cannot be loaded ({type(exc).__name__})") from exc
        self._headers = {"Content-Type": "application/json"}
        if token:
            if any(not 33 <= ord(character) <= 126 for character in token):
                raise SetupError("model credential has invalid bearer-header characters")
            self._headers["Authorization"] = f"Bearer {token}"
        self._model_file = model_file
        self._model_stamp = self._stamp_file()
        self._attestation: RemoteModelAttestation | None = None
        if config.model_identity == "operator-attested-remote":
            self._attestation = read_attestation(model_file, config.max_attestation_bytes)
            attested = self._attestation.endpoint
            if (self._attestation.transport == "https") != (self._tls is not None) or (
                attested.host,
                attested.port,
            ) != (self.endpoint.host, self.endpoint.port):
                raise SetupError("remote attestation endpoint differs from the configured route")
        self.identity = self._identify(model_file)
        if self._stamp_file() != self._model_stamp:
            raise SetupError("model file changed during provider identification")

    def _identify(self, path: Path) -> dict[str, JsonValue]:
        hashed = self._attestation.sha256 if self._attestation else hash_model(path, self.config)
        return self._properties(path, hashed)

    def _properties(self, path: Path, hashed: str) -> dict[str, JsonValue]:
        props = self.call("GET", self.config.props_path)
        model_path, alias = props.get("model_path"), props.get("model_alias")
        generation = props.get("default_generation_settings")
        if (
            not isinstance(model_path, str)
            or not isinstance(alias, str)
            or not alias
            or props.get("build_info") is None
        ):
            raise SetupError("llama.cpp properties lack model identity")
        attestation = self._attestation
        if attestation is not None:
            matches = (
                model_path == attestation.model_path
                and alias == attestation.alias
                and canonical(props.get("build_info")) == canonical(attestation.build)
                and canonical(generation) == canonical(attestation.generation)
            )
        else:
            try:
                matches = Path(model_path).resolve(strict=True) == path.resolve(strict=True)
            except (OSError, ValueError) as exc:
                raise SetupError("llama.cpp model path cannot be verified") from exc
        if not matches:
            if attestation is not None:
                raise SetupError("llama.cpp model identity differs from its remote attestation")
            raise SetupError("llama.cpp loaded model path differs from the explicit model file")
        context = generation.get("n_ctx") if isinstance(generation, dict) else None
        if type(context) is not int or context <= 0:
            raise SetupError("llama.cpp properties lack a valid context bound")
        identity: dict[str, JsonValue] = {
            "sha256": hashed,
            "alias": alias,
            "build": props.get("build_info"),
            "generation": generation,
            "context_tokens": context,
        }
        if attestation is not None:
            identity.update(
                verification="operator-attested-remote",
                attestation=digest(attestation.model_dump(mode="json")),
            )
        return identity

    def _stamp_file(self) -> tuple[int, int, int, int]:
        try:
            if self._model_file.is_symlink():
                raise SetupError("model file must not become a symlink")
            return _stamp(self._model_file.stat())
        except OSError as exc:
            raise SetupError(f"model identity cannot be checked ({type(exc).__name__})") from exc

    def verify_model(self) -> None:
        """Refuse file/metadata changes during a run rather than mixing model identities."""
        if self._stamp_file() != self._model_stamp:
            raise SetupError("model file changed during extraction")
        current = self._properties(self._model_file, str(self.identity["sha256"]))
        if (
            canonical(current) != canonical(self.identity)
            or self._stamp_file() != self._model_stamp
        ):
            raise SetupError("llama.cpp model identity changed during extraction")

    def generate(self, body: dict[str, JsonValue]) -> str:
        """Count the actual templated prompt before generation, then require a stopped reply."""
        body = deepcopy(body)
        self.verify_model()
        templated = self.call("POST", self.config.template_path, body)
        prompt = templated.get("prompt")
        if not isinstance(prompt, str):
            raise SetupError("llama.cpp template response is invalid")
        counted = self.call(
            "POST", self.config.tokenize_path, {"content": prompt, "parse_special": True}
        )
        tokens = counted.get("tokens")
        answer_limit = body.get("max_tokens")
        context = self.identity["context_tokens"]
        if not isinstance(tokens, list) or not all(type(token) is int for token in tokens):
            raise SetupError("llama.cpp token response is invalid")
        if (
            type(answer_limit) is not int
            or type(context) is not int
            or len(tokens) + answer_limit > context
        ):
            raise SetupError("templated prompt and answer exceed the model context")
        answer = self.call("POST", self.config.chat_path, body)
        choices = answer.get("choices")
        choice = choices[0] if isinstance(choices, list) and len(choices) == 1 else None
        message = choice.get("message") if isinstance(choice, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if (
            not isinstance(choice, dict)
            or choice.get("finish_reason") != "stop"
            or not isinstance(content, str)
        ):
            raise SetupError("llama.cpp did not return one complete text answer")
        self.verify_model()
        return content

    def call(
        self, method: str, path: str, body: dict[str, JsonValue] | None = None
    ) -> dict[str, JsonValue]:
        """Bound both directions and never expose response/error bodies in diagnostics."""
        try:
            data = canonical(body) if body is not None else None
        except (ValueError, TypeError) as exc:
            raise SetupError("model request is not valid finite JSON") from exc
        if data is not None and len(data) > self.config.max_request_bytes:
            raise SetupError("model request exceeds configured transport bound")
        target, timeout = self.endpoint, self.config.timeout_seconds
        connection = (
            http.client.HTTPSConnection(
                target.host, target.port, timeout=timeout, context=self._tls
            )
            if self._tls is not None
            else http.client.HTTPConnection(target.host, target.port, timeout=timeout)
        )
        try:
            connection.request(method, path, body=data, headers=self._headers)
            with connection.getresponse() as response:
                if response.status != 200:
                    if response.status == 503:
                        raise ServiceNotReady("llama.cpp is not ready (HTTP 503)")
                    raise SetupError(f"llama.cpp request failed (HTTP {response.status})")
                raw = response.read(self.config.max_response_bytes + 1)
                if len(raw) > self.config.max_response_bytes:
                    raise SetupError("model response exceeds configured transport bound")
            result = OBJECT.validate_json(raw)
            canonical(result)
            return result
        except SetupError:
            raise
        except (ConnectionError, TimeoutError) as exc:
            raise ServiceNotReady(f"llama.cpp transport failed ({type(exc).__name__})") from exc
        except (OSError, http.client.HTTPException, ValidationError, ValueError) as exc:
            raise SetupError(f"llama.cpp transport failed ({type(exc).__name__})") from exc
        finally:
            connection.close()


def hash_model(path: Path, config: ExtractionConfig) -> str:
    """Hash a stable explicit local file without reading it all into memory."""
    try:
        if path.is_symlink() or not path.is_file():
            raise SetupError("model must be an explicit regular nonsymlink file")
        hashed = hashlib.sha256()
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            if not 0 < before.st_size <= config.max_model_bytes:
                raise SetupError("model file violates configured size bounds")
            total = 0
            while block := stream.read(config.hash_block_bytes):
                total += len(block)
                if total > config.max_model_bytes:
                    raise SetupError("model file grew beyond configured size bounds")
                hashed.update(block)
            after = os.fstat(stream.fileno())
            named = path.stat()
        if _stamp(before) != _stamp(after) or _stamp(after) != _stamp(named) or path.is_symlink():
            raise SetupError("model file changed while hashing")
        return hashed.hexdigest()
    except OSError as exc:
        raise SetupError(f"model file cannot be read ({type(exc).__name__})") from exc


def _stamp(stat: os.stat_result) -> tuple[int, int, int, int]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def structured[A: BaseModel](
    provider: Provider,
    content: str,
    answer: type[A],
    request: tuple[Mapping[str, JsonValue], int],
    what: str,
    schema: JsonValue = None,
) -> A:
    """One structured call: the model options, then the alias, no streaming, the answer bound,
    one user message and the answer's JSON schema (``schema`` when given), in that key order,
    so the bytes on the wire stay the ones each writer sent by hand. ``request`` is the
    policy's model options and answer tokens.

    Raises:
        SetupError: When the answer does not validate as ``answer`` (``what`` names the caller).
    """
    options, max_tokens = request
    body: dict[str, JsonValue] = {
        **options,
        "model": str(provider.identity["alias"]),
        "stream": False,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": content}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"schema": answer.model_json_schema() if schema is None else schema},
        },
    }
    raw = provider.generate(body)
    try:
        return answer.model_validate_json(raw)
    except ValidationError as exc:
        raise SetupError(f"{what} returned an invalid structured answer") from exc
