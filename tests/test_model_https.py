"""A notes model behind HTTPS: the certificate and host name are verified before any request,
so an untrusted or wrong-host server never receives the bearer."""

import json
import shutil
import ssl
import subprocess

import pytest
from extraction_fixtures import ModelService, completion
from pydantic import ValidationError

from anamnema.extraction_config import ExtractionConfig, extraction_config
from anamnema.llama_provider import LlamaProvider
from anamnema.setup_config import Endpoint, SetupError

REQUEST = {"messages": [{"role": "user", "content": "synthetic request"}], "max_tokens": 100}
BEARER = "synthetic-bearer-value"
PROPS = {
    "model_path": "/synthetic-remote/models/notes.gguf",
    "model_alias": "fixture-model",
    "build_info": "fixture-build",
    "default_generation_settings": {"n_ctx": 8192},
}
PACKAGED = extraction_config().model_dump(mode="json")
UNUSED_LOCAL = Endpoint(host="127.0.0.1", port=9)


def _openssl(*arguments: str) -> None:
    executable = shutil.which("openssl")
    if executable is None:
        pytest.fail("the HTTPS fixture requires the openssl command; not a skipped gate")
    subprocess.run(  # noqa: S603 - the openssl command, fixed fixture arguments
        [executable, *arguments], check=True, capture_output=True, timeout=60
    )


def _authority(folder, name):
    """A disposable certificate authority: (certificate, key)."""
    certificate, key = folder / f"{name}.pem", folder / f"{name}.key"
    _openssl(
        "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256", "-nodes",
        "-keyout", str(key), "-out", str(certificate), "-days", "1", "-subj", f"/CN={name}",
        "-addext", "basicConstraints=critical,CA:TRUE",
        "-addext", "keyUsage=critical,keyCertSign,cRLSign",
    )  # fmt: skip
    return certificate, key


def _server_certificate(folder, authority, key):
    """A certificate for the host name localhost only, signed by ``authority``."""
    request, server_key, server = (
        folder / "server.csr",
        folder / "server.key",
        folder / "server.pem",
    )
    extensions = folder / "server.ext"
    extensions.write_text(
        "subjectAltName=DNS:localhost\nbasicConstraints=critical,CA:FALSE\n"
        "keyUsage=critical,digitalSignature\nextendedKeyUsage=serverAuth\n"
        "subjectKeyIdentifier=hash\nauthorityKeyIdentifier=keyid\n",
        encoding="utf-8",
    )
    _openssl(
        "req", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256", "-nodes",
        "-keyout", str(server_key), "-out", str(request), "-subj", "/CN=localhost",
    )  # fmt: skip
    _openssl(
        "x509", "-req", "-in", str(request), "-CA", str(authority), "-CAkey", str(key),
        "-set_serial", "1", "-days", "1", "-out", str(server), "-extfile", str(extensions),
    )  # fmt: skip
    return server, server_key


@pytest.fixture
def https(tmp_path):
    """A TLS llama.cpp fixture, its trusted CA, and a second CA it does not chain to."""
    trusted, key = _authority(tmp_path, "fixture-ca")
    other, _ = _authority(tmp_path, "other-ca")
    certificate, server_key = _server_certificate(tmp_path, trusted, key)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certificate, server_key)
    service = ModelService(tmp_path / "unused.gguf")
    service.overrides["/props"] = (200, PROPS)
    service.server.socket = context.wrap_socket(service.server.socket, server_side=True)
    with service:
        yield service, trusted, other, tmp_path


def _route(service, folder, host, ca_file, transport="https"):
    """An attestation for ``host`` and an extraction config that reaches it over HTTPS."""
    attestation = folder / f"attestation-{host}.json"
    document = {
        "schema_version": 1,
        "verification": "operator-attested-remote",
        "transport": transport,
        "endpoint": {"host": host, "port": service.port},
        "model_path": PROPS["model_path"],
        "sha256": "1" * 64,
        "alias": PROPS["model_alias"],
        "build": PROPS["build_info"],
        "generation": PROPS["default_generation_settings"],
    }
    if transport == "ssh-loopback":
        document["ssh_host_key_sha256"] = "SHA256:" + "A" * 43
    attestation.write_text(json.dumps(document), encoding="utf-8")
    return ExtractionConfig.model_validate_json(
        json.dumps(
            {
                **PACKAGED,
                "model_identity": "operator-attested-remote",
                "model_https": {"host": host, "port": service.port},
                "model_ca_file": None if ca_file is None else str(ca_file),
            }
        )
    ), attestation


def test_matching_certificate_carries_identity_generation_and_bearer(https):
    service, trusted, _, folder = https
    config, attestation = _route(service, folder, "localhost", trusted)
    model = LlamaProvider(UNUSED_LOCAL, config, attestation, BEARER)
    assert model.identity["verification"] == "operator-attested-remote"
    service.chat_replies.append(completion("synthetic answer"))
    assert model.generate(REQUEST) == "synthetic answer"
    assert all(headers["Authorization"] == f"Bearer {BEARER}" for headers in service.headers)


@pytest.mark.parametrize(
    "host,trust",
    [("localhost", "other"), ("localhost", "system"), ("127.0.0.1", "trusted")],
    ids=["untrusted-ca", "system-trust-only", "wrong-host"],
)
def test_unverified_server_never_receives_a_request(https, host, trust):
    service, trusted, other, folder = https
    ca_file = {"other": other, "system": None, "trusted": trusted}[trust]
    config, attestation = _route(service, folder, host, ca_file)
    with pytest.raises(SetupError, match="SSLCertVerificationError"):
        LlamaProvider(UNUSED_LOCAL, config, attestation, BEARER)
    assert not service.requests
    assert not service.headers


def test_attestation_transport_must_match_the_route(https):
    service, trusted, _, folder = https
    config, tunnel = _route(service, folder, "localhost", trusted, transport="ssh-loopback")
    with pytest.raises(SetupError, match="differs from the configured route"):
        LlamaProvider(UNUSED_LOCAL, config, tunnel, BEARER)
    _, attestation = _route(service, folder, "localhost", trusted)
    plain = extraction_config().model_copy(update={"model_identity": "operator-attested-remote"})
    with pytest.raises(SetupError, match="differs from the configured route"):
        LlamaProvider(Endpoint(host="localhost", port=service.port), plain, attestation)
    assert not service.requests


def test_https_attestation_names_no_ssh_host_key(https):
    service, trusted, _, folder = https
    config, attestation = _route(service, folder, "localhost", trusted)
    document = json.loads(attestation.read_text(encoding="utf-8"))
    document["ssh_host_key_sha256"] = "SHA256:" + "A" * 43
    attestation.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(SetupError, match="attestation"):
        LlamaProvider(UNUSED_LOCAL, config, attestation, BEARER)


def test_unreadable_ca_file_refuses_before_any_request(https):
    service, _, _, folder = https
    config, attestation = _route(service, folder, "localhost", folder / "missing-ca.pem")
    with pytest.raises(SetupError, match="CA file"):
        LlamaProvider(UNUSED_LOCAL, config, attestation, BEARER)
    assert not service.requests


@pytest.mark.parametrize(
    "update",
    [
        {"model_https": {"host": "model.example", "port": 443}},
        {
            "model_identity": "operator-attested-remote",
            "model_https": {"host": "https://model.example", "port": 443},
        },
        {"model_identity": "operator-attested-remote", "model_ca_file": "/abs/ca.pem"},
        {
            "model_identity": "operator-attested-remote",
            "model_https": {"host": "model.example", "port": 443},
            "model_ca_file": "relative-ca.pem",
        },
    ],
    ids=["local-identity", "scheme-in-host", "ca-without-https", "relative-ca"],
)
def test_https_settings_are_explicit(update):
    with pytest.raises(ValidationError):
        ExtractionConfig.model_validate_json(json.dumps({**PACKAGED, **update}))
