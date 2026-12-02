"""Briefing stack refusals: policy, roots, session names, damaged state and bounds."""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from test_briefing_stack import bundle
from test_briefing_stack import stack as stack
from test_continuity import continuity as continuity

from anamnema.archive_models import digest
from anamnema.briefing_files import BriefFiles, brief_file_policy
from anamnema.briefing_policy import briefing_policy
from anamnema.briefing_stack import BriefStack, StackPolicy, stack_policy
from anamnema.setup_config import SetupError


def policy_data(**changes: Any) -> str:
    return json.dumps({**json.loads(stack_policy().model_dump_json()), **changes})


def state_path(stack: BriefStack, session: str = "session-one") -> Path:
    folder = stack.root / digest([stack.continuity.config.instance, session])
    return folder / stack.policy.state_file


def test_state_and_lock_names_must_be_distinct_local_basenames() -> None:
    for changes in (
        {"lock_file": stack_policy().state_file},
        {"state_file": "folder/state.json"},
        {"lock_file": ".."},
        {"state_file": "bad\nname"},
    ):
        policy_json = policy_data(**changes)
        with pytest.raises(ValidationError, match="distinct local basenames"):
            StackPolicy.model_validate_json(policy_json)


def test_a_policy_file_that_is_missing_or_invalid_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SetupError, match="stack policy cannot be read or validated"):
        stack_policy(tmp_path / "absent.json")
    path = tmp_path / "policy.json"
    path.write_text(policy_data(max_entries=3), encoding="utf-8")
    assert stack_policy(path).max_entries == 3
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(SetupError, match="stack policy cannot be read or validated"):
        stack_policy(path)


def test_a_stack_root_must_be_explicit_and_apart_from_the_bundles(
    continuity: Any, tmp_path: Path
) -> None:
    bundles = BriefFiles(tmp_path / "bundles", brief_file_policy())
    for root in (Path("stack"), Path("/"), bundles.root):
        briefing_rules = briefing_policy()
        stack_rules = stack_policy()
        with pytest.raises(SetupError, match="explicit and separate from bundles"):
            BriefStack(root, bundles, continuity, briefing_rules, stack_rules)


def test_a_session_name_outside_the_pattern_is_refused(stack: Any) -> None:
    with pytest.raises(SetupError, match="invalid briefing session identity"):
        stack.status("../escape")


def test_a_damaged_state_file_is_never_reset(stack: Any) -> None:
    stack.deliver("session-one", bundle(stack))
    state_path(stack).write_text("not json", encoding="utf-8")
    with pytest.raises(SetupError, match="stack is corrupt; no automatic reset"):
        stack.status("session-one")


def test_a_state_file_of_another_assistant_or_session_is_refused(stack: Any) -> None:
    stack.deliver("session-one", bundle(stack))
    path = state_path(stack)
    data = json.loads(path.read_text(encoding="utf-8"))
    for changes in ({"instance": "another"}, {"session": "session-two"}):
        path.write_text(json.dumps({**data, **changes}), encoding="utf-8")
        with pytest.raises(SetupError, match="identity or bounds differ"):
            stack.status("session-one")


def test_a_state_file_with_a_mislabelled_entry_is_refused(stack: Any) -> None:
    stack.deliver("session-one", bundle(stack))
    path = state_path(stack)
    data = json.loads(path.read_text(encoding="utf-8"))
    entry = next(iter(data["held"].values()))
    path.write_text(json.dumps({**data, "held": {"not-its-key": entry}}), encoding="utf-8")
    with pytest.raises(SetupError, match="identity or bounds differ"):
        stack.status("session-one")


def test_more_held_pages_than_the_policy_allows_are_refused(stack: Any) -> None:
    stack.policy = stack.policy.model_copy(update={"max_entries": 1})
    stack.deliver("session-one", bundle(stack))
    extra_bundle = bundle(stack, "Another synthetic ready recall.\n")
    with pytest.raises(SetupError, match="exceeds configured state bounds"):
        stack.deliver("session-one", extra_bundle)


def test_a_page_edited_after_the_bundle_was_saved_is_refused(stack: Any) -> None:
    identity = bundle(stack)
    page = stack.bundles.read("example", identity)[1][0]
    page.write_text("Edited by hand.\n", encoding="utf-8")
    with pytest.raises(SetupError):
        stack.deliver("session-one", identity)


def test_a_drop_needs_a_positive_integer_page_that_is_held(stack: Any) -> None:
    identity = bundle(stack)
    stack.deliver("session-one", identity)
    for page in (0, -1):
        with pytest.raises(SetupError, match="page must be a positive integer"):
            stack.drop("session-one", identity, page)
    with pytest.raises(SetupError, match="is not held in this session"):
        stack.drop("session-one", identity, 2)
    with pytest.raises(SetupError, match="is not held in this session"):
        stack.drop("session-one", "unknown-briefing")


def test_a_page_edited_after_the_bundle_was_verified_is_not_delivered(
    stack: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    identity = bundle(stack)
    real_read, real_bundle_read = stack.files.read, stack.bundles.read
    verified: list[bool] = []

    def bundle_then_mark(*args: Any) -> Any:
        found = real_bundle_read(*args)
        verified.append(True)
        return found

    def edited_meanwhile(path: Path, limit: int) -> bytes:
        # The bundle check passed; then the page file changed before the delivery read it.
        edit = b"\nan edit made after verification" if verified else b""
        return real_read(path, limit) + edit

    monkeypatch.setattr(stack.bundles, "read", bundle_then_mark)
    monkeypatch.setattr(stack.files, "read", edited_meanwhile)
    with pytest.raises(SetupError, match="changed after bundle verification"):
        stack.deliver("session-one", identity)
    assert not state_path(stack).exists()
