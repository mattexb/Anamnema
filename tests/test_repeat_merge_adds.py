"""What a repeat adds to the note it repeats (KinTools task #190): kept, shown, never a rewrite."""

import json
import uuid

import pytest
from extraction_fixtures import completion
from test_graph import note

from anamnema.extraction_config import extraction_config
from anamnema.llama_provider import LlamaProvider
from anamnema.merge_judge import MergeJudge, Verdict
from anamnema.merge_policy import merge_policy
from anamnema.recall_hook import note_lines, recall_policy
from anamnema.repeat_merge import RepeatMerger
from anamnema.setup_config import Endpoint

QUALIFIER = "on an RX 480 setup; unverified reader comment"


@pytest.fixture
def repeats(graph, model_service):
    policy = merge_policy().model_copy(update={"enabled": True})
    provider = LlamaProvider(
        Endpoint(host="127.0.0.1", port=model_service.port),
        extraction_config(),
        model_service.model_file,
    )
    owner = "adds-fixture-" + uuid.uuid4().hex
    return owner, RepeatMerger(graph, policy, MergeJudge(provider, policy)), model_service


def answer_with(service, verdict, adds):
    service.chat_replies.append(
        completion(json.dumps({"verdicts": [{"pair": "p1", "verdict": verdict, "adds": adds}]}))
    )


def test_a_same_claim_keeps_its_qualifier_and_the_note_shows_it(graph, repeats):
    owner, merger, service = repeats
    root = note(owner, "root", window="old-window", source_ids=("original-source",))
    graph.put(owner, (root,))
    before = graph.note(owner, "root")
    repeated = note(owner, "alias", window="new-window", source_ids=("repeated-source",))
    answer_with(service, "same_claim", f"  {QUALIFIER}\n")
    result = merger.plan([repeated])
    assert result.occurrences[0]["adds"] == QUALIFIER
    assert merger.graph.append(owner, result.occurrences) == 1
    after = graph.note(owner, "root")
    assert after["also"] == [QUALIFIER]
    assert after["text"] == before["text"]
    assert merger.graph.occurrences(owner, "root")[0]["adds"] == QUALIFIER
    lines, _ = note_lines([{**after, "id": "root"}], recall_policy(), 10_000)
    assert f"also: {QUALIFIER}." in lines[0]


def test_a_changed_verdict_carries_no_qualifier_and_a_bare_note_shows_none(graph, repeats):
    owner, merger, service = repeats
    root = note(owner, "root", window="old-window", source_ids=("original-source",))
    graph.put(owner, (root,))
    repeated = note(owner, "alias", window="new-window", source_ids=("repeated-source",))
    answer_with(service, "changed", QUALIFIER)
    result = merger.plan([repeated])
    assert result.occurrences == []
    assert graph.note(owner, "root")["also"] == []
    lines, _ = note_lines([graph.note(owner, "root")], recall_policy(), 10_000)
    assert "also:" not in lines[0]


def test_a_same_event_with_nothing_added_stores_no_adds(graph, repeats):
    owner, merger, service = repeats
    graph.put(owner, (note(owner, "root", window="w0", source_ids=("s0",)),))
    answer_with(service, Verdict.EVENT.value, "")
    result = merger.plan([note(owner, "alias", window="w1", source_ids=("s1",))])
    merger.graph.append(owner, result.occurrences)
    assert "adds" not in merger.graph.occurrences(owner, "root")[0]
