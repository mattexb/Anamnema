"""Manual entries: a bad event time, a secret, and the card rebuild after an added note."""

from typing import Any

import pytest
from test_manual_memory import manual as manual

from anamnema.card_builder import CardBuilder
from anamnema.card_graph import CardGraph
from anamnema.card_policy import card_policy
from anamnema.manual_memory import Entry, remember
from anamnema.setup_config import SetupError
from anamnema.speech_policy import speech_policy


class Rebuilds(CardBuilder):
    """A card builder that rebuilds without a model, or fails like an unreachable one."""

    def __init__(self, graph: CardGraph, fail: bool) -> None:
        self.graph, self.fail = graph, fail

    def rebuild(self, instance: str, name: str) -> dict[str, Any]:
        if self.fail:
            raise SetupError("card model unreachable")
        return {"entity": name, "status": "success", "statements": 1}


def test_an_event_time_must_be_an_iso_moment(manual: Any) -> None:
    instance, _, services = manual
    speech_rules = speech_policy()
    last_tuesday_entry = Entry("fact", "The disk is full.", "matteo", event_time="last tuesday")
    with pytest.raises(SetupError, match="ISO date and time"):
        remember(services, speech_rules, instance, last_tuesday_entry)


def test_an_entry_holding_a_secret_is_not_stored(manual: Any) -> None:
    instance, _, services = manual
    secret = "Demo" + "Password" + "42!"
    speech_rules = speech_policy()
    secret_entry = Entry("fact", f"Use {secret} once", "matteo")
    with pytest.raises(SetupError, match="holding a secret"):
        remember(services, speech_rules, instance, secret_entry)


@pytest.mark.parametrize("fail", [False, True])
def test_a_card_is_rebuilt_after_the_note_joins_it_and_a_failure_keeps_the_link(
    manual: Any, fail: bool
) -> None:
    instance, graph, services = manual
    cards = CardGraph(graph, card_policy())
    cards.create(instance, "Office NAS", "machine", "fixture machine")
    entry = Entry("fact", "The office NAS has six disks.", "matteo", entities=("office nas",))
    result = remember(services, speech_policy(), instance, entry, Rebuilds(cards, fail))
    done = result["cards"][0]
    assert done["entity"] == "Office NAS"
    assert done["linked"] is True
    if fail:
        assert done["rebuilt"] is False
        assert done["why"] == "card model unreachable"
    else:
        assert done["rebuilt"] is True
        assert done["status"] == "success"
    linked = graph.read(
        f"MATCH (n:{graph.settings.note_label} {{note_id:$note}})-[:ABOUT_ENTITY]->(e) "
        "RETURN e.name AS name",
        note=result["note"],
    )
    assert linked == [{"name": "Office NAS"}]
