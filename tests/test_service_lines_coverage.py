"""Single branches of the service path that larger tests do not reach: a refused lookup, a
service with no pictures, a plan that names a note the input no longer makes, an advice step
that was never sent, and a capture job's retry."""

import argparse
from types import SimpleNamespace
from typing import Any

import pytest
from test_memory_client import Scripted

from anamnema import receipts, remote_cli
from anamnema.graph_store import StoreUnavailable
from anamnema.memory_client import NotSent, Unresolved, Write
from anamnema.memory_service import _records
from anamnema.repeat_merge import restored_plan
from anamnema.service_config import load_service
from anamnema.setup_config import SetupError


def test_a_lookup_refused_for_another_cause_than_no_record_stays_unresolved() -> None:
    with Scripted(403, b'{"detail": "not yours"}') as fake:
        with pytest.raises(Unresolved, match="HTTP 403"):
            fake.client.write("/v1/commands/concept", {}, Write("abc123", resolve=True))


def test_a_service_without_a_picture_folder_keeps_no_pictures() -> None:
    with pytest.raises(SetupError, match="keeps no pictures"):
        _records(SimpleNamespace(pictures=None))  # pyright: ignore[reportArgumentType]


def test_a_saved_plan_naming_a_note_the_input_no_longer_makes_is_refused() -> None:
    plan = {
        "kept": [{"id": "gone", "merge_deferred": None, "changes_note": None}],
        "occurrences": [],
        "counts": [0, 0, 0, 0],
    }
    with pytest.raises(SetupError, match="no longer makes"):
        restored_plan(plan, {})


class Unsent:
    """A client through which nothing leaves this machine."""

    service = load_service()

    def require(self, _: Any) -> None:
        return None

    def write(self, *_: Any) -> Any:
        raise NotSent("the service is out of reach")


def test_an_advice_step_never_sent_is_held_as_not_accepted_with_its_way_on() -> None:
    args = argparse.Namespace(instance="me")
    done = remote_cli._advice_steps(args, Unsent(), load_service(), ("req1", "note1"))  # pyright: ignore[reportPrivateUsage, reportArgumentType]
    assert {step["state"] for step in done.values()} == {"not_accepted"}
    assert all("--request-id req1 --finish" in step["next"] for step in done.values())


class _Store:
    """A store whose first write (the reservation) fails; the second reads ``kept``."""

    def __init__(self, kept: dict[str, Any] | None) -> None:
        self.settings = SimpleNamespace(receipt_label="Receipt")
        self.kept, self.writes = kept, 0

    def write(self, _operation: Any) -> Any:
        self.writes += 1
        if self.writes == 1:
            raise StoreUnavailable("graph write failed (ResultFailedError); safe to resume")
        return self.kept


def test_a_failed_reservation_answers_a_twins_receipt_and_otherwise_is_unavailable() -> None:
    receipt = SimpleNamespace(key="id")
    twin = {"state": "accepted"}
    assert receipts.reserve(_Store(twin), receipt, {}) == twin  # pyright: ignore[reportArgumentType]
    with pytest.raises(StoreUnavailable, match="safe to resume"):
        receipts.reserve(_Store(None), receipt, {})  # pyright: ignore[reportArgumentType]
