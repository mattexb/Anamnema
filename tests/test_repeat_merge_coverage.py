"""Repeat candidates that are too far apart or gone, mixed owners, and a partly judged note."""

import json
import uuid
from typing import Any

import pytest
from extraction_fixtures import completion
from test_graph import note

from anamnema.extraction_config import extraction_config
from anamnema.graph_store import query
from anamnema.llama_provider import LlamaProvider
from anamnema.merge_judge import MergeJudge
from anamnema.merge_policy import merge_policy
from anamnema.repeat_merge import RepeatMerger
from anamnema.setup_config import Endpoint, SetupError

AWAY = (0.0, 0.0, 1.0, 0.0)
SIDEWAYS = (0.0, 1.0, 0.0, 0.0)


@pytest.fixture
def merger(graph: Any, model_service: Any) -> tuple[str, RepeatMerger, Any]:
    policy = merge_policy().model_copy(update={"enabled": True})
    provider = LlamaProvider(
        Endpoint(host="127.0.0.1", port=model_service.port),
        extraction_config(),
        model_service.model_file,
    )
    owner = "repeat-cov-" + uuid.uuid4().hex
    return owner, RepeatMerger(graph, policy, MergeJudge(provider, policy)), model_service


def test_a_neighbour_below_the_similarity_floor_is_never_judged(
    graph: Any, merger: tuple[str, RepeatMerger, Any]
) -> None:
    owner, repeats, service = merger
    far = note(owner, "far", passage_vector=AWAY, query_vector=AWAY)
    graph.put(owner, (far,))
    result = repeats.plan([note(owner, "new")])
    assert result.judged == 0
    assert [kept.id for kept in result.kept] == ["new"]
    assert service.calls == []


def test_a_candidate_whose_note_is_gone_is_skipped(
    graph: Any, merger: tuple[str, RepeatMerger, Any]
) -> None:
    owner, repeats, service = merger
    sideways = note(owner, "orphan", passage_vector=SIDEWAYS, query_vector=SIDEWAYS)
    graph.put(owner, (sideways,))
    graph.write(
        lambda tx: query(
            tx,
            f"MATCH (n:{graph.settings.note_label} {{note_id:'orphan', instance:$instance}}) "
            "DETACH DELETE n",
            instance=owner,
        )
    )
    new = note(owner, "new", passage_vector=SIDEWAYS, query_vector=SIDEWAYS)
    result = repeats.plan([new])
    assert result.judged == 0
    assert [kept.id for kept in result.kept] == ["new"]
    assert service.calls == []


def test_notes_of_two_assistants_cannot_be_planned_together(
    merger: tuple[str, RepeatMerger, Any],
) -> None:
    owner, repeats, _ = merger
    first_note = note(owner, "one")
    foreign_note = note(owner + "-other", "two")
    with pytest.raises(SetupError, match="mixes assistant instances"):
        repeats.plan([first_note, foreign_note])


def test_a_note_with_one_judged_and_one_unjudged_pair_stays_deferred(
    graph: Any, merger: tuple[str, RepeatMerger, Any]
) -> None:
    owner, repeats, service = merger
    graph.put(owner, (note(owner, "root-one"), note(owner, "root-two")))
    service.chat_replies.append(
        completion(json.dumps({"verdicts": [{"pair": "p1", "verdict": "same_claim"}]}))
    )
    result = repeats.plan([note(owner, "new")])
    assert result.judged == 2
    assert result.deferred == 1
    assert result.occurrences == []
    assert result.kept[0].merge_deferred
