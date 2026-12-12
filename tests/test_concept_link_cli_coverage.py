"""link-concepts: note selection, dry-run and applied batches, a failing call and link_now."""

import argparse
from pathlib import Path
from typing import Any, cast

import pytest
from test_concept_link_graph import owner as owner
from test_concept_linker import Model

from anamnema.concept_link_cli import (
    add_link_concepts_arguments,
    concept_linker_for,
    selected_notes,
)
from anamnema.concept_link_graph import ConceptLinkGraph
from anamnema.concept_linker import ConceptLinker, concept_link_policy
from anamnema.concepts import load_vocabulary
from anamnema.extraction_config import extraction_config
from anamnema.ingest_config import archive_settings
from anamnema.setup_config import Endpoint, SetupError, load_config
from anamnema.speech_policy import speech_policy

PROPOSAL = {
    "definition": "Rotating a log file by hand.",
    "aliases": ["logrotate"],
    "fires_on": {"tool": "Bash", "command": "logrotate -f /etc/logrotate.conf"},
    "not_on": {"tool": "Bash", "command": "tail -f /var/log/syslog"},
}


def linker(answer: object) -> tuple[ConceptLinker, Model]:
    model = Model(answer)
    return ConceptLinker(cast(Any, model), concept_link_policy(), speech_policy()), model


def arguments(owner: str, *words: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_link_concepts_arguments(parser)
    found = parser.parse_args(list(words))
    found.instance = owner
    return found


def test_the_notes_a_call_judges_follow_the_selector_and_the_limit(graph: Any, owner: str):
    links, policy, vocabulary = ConceptLinkGraph(graph), concept_link_policy(), load_vocabulary()
    zero_limit_args = arguments(owner, "--pending", "--limit", "0")
    with pytest.raises(SetupError, match="--limit must be positive"):
        selected_notes(zero_limit_args, links, policy, vocabulary)
    named = selected_notes(arguments(owner, "--notes", "rule-one"), links, policy, vocabulary)
    assert [n["id"] for n in named] == ["rule-one"]
    assert selected_notes(arguments(owner, "--no-fit"), links, policy, vocabulary) == []
    owed = selected_notes(arguments(owner, "--pending"), links, policy, vocabulary)
    assert sorted(n["id"] for n in owed) == ["fail-one", "rule-one"]


def test_a_linker_is_built_only_from_an_explicit_model_file(model_service: Any, tmp_path: Path):
    execution = tmp_path / "execution.json"
    execution.write_text(extraction_config().model_dump_json(), encoding="utf-8")
    setup = load_config().model_copy(update={"backend": "cpu"})
    notes = Endpoint(host="127.0.0.1", port=model_service.port)
    setup = setup.model_copy(
        update={"services": setup.services.model_copy(update={"notes": notes})}
    )
    args = argparse.Namespace(
        model_file=None, extraction_config=execution, concept_links_config=None, speech_config=None
    )
    assert concept_linker_for(args, setup, archive_settings()) is None
    built = concept_linker_for(args, setup, archive_settings(), model_service.model_file)
    assert built is not None
    assert built.model == "fixture-model"
    args.model_file = model_service.model_file
    assert concept_linker_for(args, setup, archive_settings()) is not None
