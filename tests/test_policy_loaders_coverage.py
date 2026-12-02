"""Policy loaders refuse unreadable or invalid files; small envelope and keyring guards."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from anamnema.archive_codec import encode_record, recover_record
from anamnema.archive_models import Record
from anamnema.briefing_policy import briefing_policy
from anamnema.facets import facet_policy
from anamnema.ingest_config import archive_settings
from anamnema.naming_policy import naming_policy
from anamnema.setup_config import Keyring, SetupError
from anamnema.windows_cli import windows_policy


@pytest.mark.parametrize(
    "loader,message",
    [
        (briefing_policy, "briefing policy cannot be read or validated"),
        (facet_policy, "invalid facet policy"),
        (naming_policy, "naming configuration cannot be read or validated"),
        (windows_policy, "invalid windows policy"),
    ],
)
@pytest.mark.parametrize("content", [None, b"\xff\xfe", b'{"unknown": 1}', b"not json"])
def test_policy_file_that_is_missing_undecodable_or_invalid_is_refused(
    tmp_path: Path, loader, message: str, content
) -> None:
    path = tmp_path / "policy.json"
    if content is not None:
        path.write_bytes(content)
    with pytest.raises(SetupError, match=message):
        loader(path)


def test_recovery_refuses_an_envelope_with_a_blank_field() -> None:
    settings = archive_settings()
    record = Record("agent", "claude", "session", "conversation", "2026-01-01", 1, {"x": 1})
    document = encode_record(record, settings) | {"session": ""}
    with pytest.raises(SetupError):
        recover_record(document, settings)


def test_keyring_policy_path_must_be_absolute() -> None:
    with pytest.raises(ValidationError, match="must be absolute"):
        Keyring(
            provider="secret-service",
            namespace="ns",
            executable="kr",
            policy=Path("relative/policy.json"),
        )
    absolute = Keyring(
        provider="secret-service", namespace="ns", executable="kr", policy=Path("/etc/p.json")
    )
    assert absolute.policy == Path("/etc/p.json")
