"""link-concepts: note selection, dry-run and applied batches, a failing call and link_now."""

import argparse
import socket
from pathlib import Path
from typing import Any, cast

import pytest
from neo4j import GraphDatabase
from test_concept_link_graph import KINDS
from test_concept_link_graph import owner as owner
from test_concept_linker import Model

from anamnema.concept_link_cli import (
    add_link_concepts_arguments,
    concept_linker_for,
    link_now,
    run_link_concepts,
    selected_notes,
)
from anamnema.concept_link_graph import ConceptLinkGraph
from anamnema.concept_linker import ConceptLinker, concept_link_policy
from anamnema.concept_store import ConceptStore
from anamnema.concepts import load_vocabulary
from anamnema.extraction_config import extraction_config
from anamnema.graph_store import GraphStore
from anamnema.ingest_config import archive_settings
from anamnema.memory_config import load_memory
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


def test_a_dry_run_judges_every_note_and_writes_nothing(graph: Any, owner: str):
    judge, model = linker({"links": {"n1": ["code-quality-gate"], "n2": []}, "proposed": {}})
    result = run_link_concepts(arguments(owner, "--pending"), graph, None, judge)
    assert result["mode"] == "dry-run"
    assert result["notes"] == 2
    call = result["calls"][0]
    assert call["states"] == {"linked": 1, "no_fit": 1}
    assert "would_link" in call
    assert len(model.prompts) == 1
    assert ConceptLinkGraph(graph).no_fit(owner, KINDS, 10) == []


def test_an_applied_call_stores_the_links_a_proposal_and_binds_its_lessons(graph: Any, owner: str):
    answer = {
        "links": {"n1": ["log-rotation"], "n2": ["code-quality-gate"]},
        "proposed": {"log-rotation": PROPOSAL},
    }
    judge, _ = linker(answer)
    result = run_link_concepts(arguments(owner, "--pending", "--apply"), graph, None, judge)
    call = result["calls"][0]
    assert result["mode"] == "apply"
    assert call["written"] == 2
    assert call["proposed"] == ["log-rotation"]
    assert call["lessons_bound"] == {"log-rotation": 0}
    assert [row["name"] for row in ConceptStore(graph).proposed(owner)] == ["log-rotation"]


def test_a_rule_its_rows_show_is_a_proposal_becomes_a_design(graph: Any, owner: str):
    """The kind check rides on the link call; the old kind stays beside the new one."""
    answer = {
        "links": {"n1": ["code-quality-gate"], "n2": []},
        "proposed": {},
        "kinds": {
            "n1": {"kind": "design", "why": "the assistant proposed it"},
            "n2": {"kind": "design", "why": "the assistant proposed it"},
        },
    }
    judge, _ = linker(answer)
    dry = run_link_concepts(arguments(owner, "--pending"), graph, None, judge)
    assert [k["id"] for k in dry["calls"][0]["would_relabel"]] == ["rule-one"]
    result = run_link_concepts(arguments(owner, "--pending", "--apply"), graph, None, judge)
    assert result["calls"][0]["relabelled"] == 1
    (row,) = graph.read(
        f"MATCH (n:{graph.settings.note_label} {{instance:$owner, note_id:'rule-one'}}) "
        "RETURN n.kind AS kind, n.kind_was AS was, n.kind_reason AS why",
        owner=owner,
    )
    assert (row["kind"], row["was"]) == ("design", "rule")
    assert row["why"].endswith("the assistant proposed it")
    assert ConceptLinkGraph(graph).relabel(owner, [], "m") == 0


def test_a_call_that_fails_is_reported_and_its_notes_stay_owed(graph: Any, owner: str):
    judge, _ = linker("not json at all")
    result = run_link_concepts(arguments(owner, "--pending", "--apply"), graph, None, judge)
    assert result["calls"][0]["notes"] == 2
    assert "error" in result["calls"][0]
    assert result["status"] == "partial"
    owed = ConceptLinkGraph(graph).pending(owner, KINDS, load_vocabulary().version, 10)
    assert len(owed) == 2


def test_a_partial_concept_link_command_exits_two(graph: Any, owner: str, monkeypatch, capsys):
    from anamnema import cli

    judge, _ = linker("not json at all")
    result = run_link_concepts(arguments(owner, "--pending", "--apply"), graph, None, judge)
    monkeypatch.setattr(cli, "run_memory", lambda _args: result)
    assert cli.main(["link-concepts", "--instance", owner, "--pending"]) == 2
    assert '"status": "partial"' in capsys.readouterr().out


def test_notes_omitted_by_the_model_make_the_command_partial(graph: Any, owner: str):
    judge, _ = linker({"links": {}, "proposed": {}})
    result = run_link_concepts(arguments(owner, "--pending", "--apply"), graph, None, judge)
    assert result["calls"][0]["states"]["failed"] == 2
    assert result["status"] == "partial"


def test_status_counts_and_judging_without_a_model_is_refused(graph: Any, owner: str):
    counted = run_link_concepts(arguments(owner, "--status"), graph, None, None)
    assert counted["counts"]["rule"] == {"pending": 1}
    pending_args = arguments(owner, "--pending")
    with pytest.raises(SetupError, match="needs --model-file"):
        run_link_concepts(pending_args, graph, None, None)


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


def test_link_now_says_why_it_did_not_link(graph: Any, owner: str):
    assert link_now(None, graph, None, owner, ["rule-one"]) == {
        "notes": 1,
        "linked": False,
        "reason": "no linking model given",
    }
    judge, model = linker({"links": {}, "proposed": {}})
    assert link_now(judge, graph, None, owner, ["fact-one"]) == {
        "notes": 0,
        "linked": False,
        "reason": "no note owed a link",
    }
    assert model.prompts == []


def test_link_now_links_the_notes_it_is_given_and_reports_a_failing_call(graph: Any, owner: str):
    judge, _ = linker({"links": {"n1": ["code-quality-gate"]}, "proposed": {}})
    linked = link_now(judge, graph, None, owner, ["rule-one"])
    assert linked["linked"] is True
    assert linked["notes"] == 1
    assert linked["calls"][0]["written"] == 1
    failing, _ = linker("not json at all")
    refused = link_now(failing, graph, None, owner, ["fail-one"])
    assert refused["linked"] is False
    assert "invalid structured answer" in refused["reason"]


def test_link_now_leaves_the_notes_owed_when_the_graph_cannot_answer():
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    driver = GraphDatabase.driver(
        f"bolt://127.0.0.1:{port}", connection_timeout=0.1, max_transaction_retry_time=0
    )
    store = GraphStore(driver, load_memory())
    judge, model = linker({"links": {}, "proposed": {}})
    try:
        result = link_now(judge, store, None, "fixture", ["rule-one"])
    finally:
        driver.close()
    assert result["linked"] is False
    assert "graph read failed" in result["reason"]
    assert model.prompts == []
