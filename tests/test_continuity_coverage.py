"""Session start refusals: identity sources, a snapshot journal that lies, unknown sources."""

import pytest
from test_continuity import continuity as continuity
from test_continuity import snapshot_text, state

from anamnema.continuity import Continuity
from anamnema.setup_config import SetupError


def test_identity_sources_that_are_blank_or_too_large_create_no_read_gate(
    continuity: Continuity,
) -> None:
    identity = continuity.config.identity_files[0]
    identity.write_text("  \n\n", encoding="utf-8")
    assert "Identity read unavailable (SetupError)" in continuity.start("session-one", "startup")
    assert state(continuity)[1].reads == ()
    assert not state(continuity)[1].initialized
    identity.write_text("A real identity.\n", encoding="utf-8")
    small = Continuity(
        continuity.config, continuity.policy.model_copy(update={"max_content_bytes": 5})
    )
    assert "Identity read unavailable (SetupError)" in small.start("session-one", "startup")
    assert state(continuity)[1].reads == ()


def test_a_session_start_source_the_policy_does_not_know_is_refused(
    continuity: Continuity,
) -> None:
    with pytest.raises(SetupError, match="unsupported continuity SessionStart source"):
        continuity.start("session-one", "teleport")


def test_more_required_reads_than_the_bound_refuses_the_start(continuity: Continuity) -> None:
    tight = Continuity(continuity.config, continuity.policy.model_copy(update={"max_pending": 0}))
    with pytest.raises(SetupError, match="required reads exceed configured bound"):
        tight.start("session-one", "startup")
    assert state(continuity)[1].reads == ()


def test_a_snapshot_whose_journal_digest_differs_from_its_content_is_not_applied(
    continuity: Continuity,
) -> None:
    core = continuity
    core.start("session-one", "startup")
    core.stage("session-one", snapshot_text(core))
    files, held = state(core)
    assert held.snapshot is not None
    forged = held.model_copy(
        update={"snapshot": held.snapshot.model_copy(update={"digest": "0" * 64})}
    )
    with files.locked():
        files.commit(forged)
    with pytest.raises(SetupError, match="journal digest does not match managed content"):
        core.start("session-one", "compact")
    assert state(core)[1].snapshot is not None
    assert state(core)[1].snapshot.applied is False
