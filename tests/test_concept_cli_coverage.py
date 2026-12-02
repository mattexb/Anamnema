"""The concept review command: an unknown proposal, a merge, and a fix that fixes nothing."""

import argparse
from typing import Any

import pytest
from test_concept_proposals import NAME, _propose
from test_lesson_graph import lessons as lessons

from anamnema.concept_cli import run_concept
from anamnema.concepts import load_vocabulary
from anamnema.setup_config import SetupError


def command(owner: str, **given: Any) -> argparse.Namespace:
    fields = dict.fromkeys(
        ("show", "confirm", "fix", "merge", "drop", "into", "reason", "definition"), None
    )
    fields.update(aliases=None, alias=None, write_suffixes=None, operators=None)
    return argparse.Namespace(instance=owner, **{"status": False, **fields, **given})


def test_showing_a_proposal_that_does_not_exist_is_refused(lessons: Any) -> None:
    owner, graph = lessons
    missing_proposal_command = command(owner, show="nothing-like-it")
    with pytest.raises(SetupError, match="no proposed concept nothing-like-it"):
        run_concept(missing_proposal_command, graph.store)


def test_a_merge_names_the_concept_it_joins(lessons: Any) -> None:
    owner, graph = lessons
    _propose(graph, owner)
    merge_without_target = command(owner, merge=NAME, reason="same action")
    with pytest.raises(SetupError, match="--merge needs --into"):
        run_concept(merge_without_target, graph.store)
    target = sorted(load_vocabulary().concepts)[0]
    merged = run_concept(command(owner, merge=NAME, into=target, reason="same action"), graph.store)
    assert merged == {"concept": NAME, "decision": "merge", "into": target}
    status = run_concept(command(owner, status=True), graph.store)
    assert status["reviews"] == {"merge": 1}


def test_a_fix_that_changes_nothing_is_refused(lessons: Any) -> None:
    owner, graph = lessons
    _propose(graph, owner)
    empty_fix_command = command(owner, fix=NAME, reason="looked wrong")
    with pytest.raises(SetupError, match="at least one corrected field"):
        run_concept(empty_fix_command, graph.store)


def test_a_fix_with_aliases_lowercases_them(lessons: Any) -> None:
    owner, graph = lessons
    _propose(graph, owner)
    fixed = run_concept(
        command(owner, fix=NAME, aliases=["Alembic Up"], reason="spoken name"), graph.store
    )
    assert fixed == {"concept": NAME, "decision": "fix"}
