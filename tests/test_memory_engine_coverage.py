"""Memory engine: refused wiring and questions, pictures beside a search, pending card rebuilds."""

import pytest
from test_memory_workflow import memory_workflow as memory_workflow

from anamnema.card_graph import CardGraph
from anamnema.card_policy import card_policy
from anamnema.image_policy import image_policy
from anamnema.memory_engine import MemoryEngine
from anamnema.memory_models import Correction, MemoryInputError, Outcome
from anamnema.search_services import CPUEncoder, LocalJSON, load_search_services
from anamnema.setup_config import Endpoint, SetupError


def test_an_encoder_of_another_size_than_the_graph_is_refused(memory_workflow):
    _, _, engine, server, *_ = memory_workflow
    wider = load_search_services().model_copy(update={"dimensions": 9})
    encoder = CPUEncoder(
        LocalJSON(
            Endpoint(host="127.0.0.1", port=server.server.server_port),
            wider,
            "fixture-search-token",
            wider.timeout_seconds,
        )
    )
    with pytest.raises(SetupError, match="dimensions differ"):
        MemoryEngine(engine.store, engine.sources, encoder, engine.retriever)


@pytest.mark.parametrize("question", ["", "   \n"])
def test_a_blank_question_is_refused_before_any_encoding(memory_workflow, question):
    instance, _, engine, server, *_ = memory_workflow
    calls = len(server.calls)
    with pytest.raises(MemoryInputError, match="retrieval limit"):
        engine.search(instance, question)
    assert len(server.calls) == calls


def test_a_search_with_a_picture_folder_still_returns_the_notes(memory_workflow, tmp_path):
    instance, _, engine, *_ = memory_workflow
    root = tmp_path / "pictures"
    root.mkdir()
    policy = image_policy().model_copy(update={"root": root, "pending_dir": tmp_path / "pending"})
    with_pictures = MemoryEngine(
        engine.store, engine.sources, engine.encoder, engine.retriever, images=policy
    )
    assert with_pictures.pictures is not None
    found = with_pictures.search(instance, "How long is retention?")
    plain = engine.search(instance, "How long is retention?")
    assert found["notes"] == plain["notes"]
    assert found["notes"]


def test_a_correction_marks_the_cards_it_touches_as_pending_without_a_card_model(
    memory_workflow,
):
    instance, original, engine, *_ = memory_workflow
    cards = CardGraph(engine.store, card_policy())
    cards.create(instance, "Retention", "project", "Explicit entity")
    identity = engine.search(instance, "retention")["notes"][0]["id"]
    cards.link(instance, "Retention", identity, "Explicit source link", pinned=True)
    revision = cards.entity(instance, "Retention")["revision"]
    line = {
        "text": "Retention is seven days.",
        "notes": [identity],
        "front": True,
        "score": 0.5,
        "who": True,
        "moved": False,
    }
    cards.commit(instance, "Retention", revision, [line], "synthetic")
    result = engine.check(
        instance,
        Correction(
            id="outdated-retention",
            note=identity,
            outcome=Outcome.OUTDATED,
            reason="Compared with the original.",
            against=(original.identity,),
        ),
    )
    assert result["applied"]
    assert result["cards"] == [
        {
            "entity": "Retention",
            "status": "pending",
            "rebuild_pending": True,
            "reason": "no card model selected",
        }
    ]
