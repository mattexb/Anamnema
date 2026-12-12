"""What ``serve`` builds on the model files it is started with, and the model steps it runs: a
naming, lesson-merge and card builder exists only on an explicit model file; a concept-link
batch whose call fails is reported and its notes stay owed, and a judge-only batch writes
nothing; the repeat judge answers a cleanup pass on notes already kept."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from test_concept_link_graph import owner as owner
from test_concept_linker import Model

from anamnema.card_cli import selected_builder
from anamnema.concept_link_cli import link_batches
from anamnema.concept_link_graph import ConceptLinkGraph
from anamnema.concept_linker import ConceptLinker, concept_link_policy
from anamnema.concepts import load_vocabulary
from anamnema.extraction_config import extraction_config
from anamnema.ingest_config import archive_settings
from anamnema.lesson_merge_cli import lesson_merger
from anamnema.merge_judge import MergeJudge, Verdict
from anamnema.merge_policy import merge_policy
from anamnema.naming_cli import naming_builder
from anamnema.setup_config import Endpoint, load_config
from anamnema.speech_policy import speech_policy

__all__ = ["owner"]


def test_each_builder_exists_only_on_an_explicit_model_file(
    model_service: Any, graph: Any, tmp_path: Path
) -> None:
    setup = load_config().model_copy(update={"backend": "cpu"})
    notes = Endpoint(host="127.0.0.1", port=model_service.port)
    setup = setup.model_copy(
        update={"services": setup.services.model_copy(update={"notes": notes})}
    )
    archive, model = archive_settings(), model_service.model_file
    execution = tmp_path / "execution.json"
    execution.write_text(extraction_config().model_dump_json(), encoding="utf-8")
    args = argparse.Namespace(
        extraction_config=execution,
        naming_config=None,
        lesson_merge_config=None,
        cards_config=None,
        card_model_file=None,
    )
    # The builder checks the encoder's dimensions against the store's; nothing is encoded here.
    encoder = SimpleNamespace(policy=SimpleNamespace(dimensions=graph.settings.dimensions))
    reach = cast(Any, (graph, encoder, None))
    assert naming_builder(args, (setup, archive), reach, None) is None
    assert naming_builder(args, (setup, archive), reach, model) is not None
    assert lesson_merger(args, setup, archive, None) is None
    assert lesson_merger(args, setup, archive, model) is not None
    assert selected_builder(args, setup, archive, graph) is None
    args.card_model_file = model
    assert selected_builder(args, setup, archive, graph) is not None


def test_a_failed_call_is_reported_and_a_judge_only_batch_writes_nothing(
    graph: Any, owner: str
) -> None:
    notes = [{"id": "rule-one", "text": "Run the gate before done.", "kind": "rule"}]
    vocabulary, kinds = load_vocabulary(), concept_link_policy().link_kinds
    before = ConceptLinkGraph(graph).counts(owner, kinds)
    linkers = [
        ConceptLinker(cast(Any, Model(answer)), concept_link_policy(), speech_policy())
        for answer in ("not json", {"links": {"n1": ["code-quality-gate"]}, "proposed": {}})
    ]
    failed = link_batches(linkers[0], graph, None, owner, notes, vocabulary, write=False)
    assert failed[0]["notes"] == 1 and failed[0]["error"]
    judged = link_batches(linkers[1], graph, None, owner, notes, vocabulary, write=False)
    assert judged[0]["would_link"] == {"rule-one": ["code-quality-gate"]}
    assert ConceptLinkGraph(graph).counts(owner, kinds) == before


def test_the_repeat_judge_answers_a_cleanup_pass_on_kept_notes() -> None:
    answer = {"verdicts": [{"pair": "p1", "verdict": Verdict.CLAIM.value, "adds": ""}]}
    judge = MergeJudge(cast(Any, Model(answer)), merge_policy())
    older = {"text": "The gate runs before done.", "kind": "rule"}
    newer = {"text": "Run the gate before calling it done.", "kind": "rule"}
    assert judge.stored_verdicts([(older, newer)]) == {0: Verdict.CLAIM}
