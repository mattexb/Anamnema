"""Entity and card requests: incoherent combinations and the reasoned lifecycle transitions."""

import json
import uuid
from typing import Any

import pytest
from pydantic import ValidationError

from anamnema.card_graph import CardGraph
from anamnema.card_operations import CardRequest, EntityRequest, entity_operation
from anamnema.card_policy import card_policy
from anamnema.entity_link_graph import EntityLinkGraph
from anamnema.entity_link_policy import entity_link_policy
from anamnema.entity_link_writer import EntityProposal


@pytest.mark.parametrize(
    "fields",
    [
        {"operation": "settle", "name": "Andrea", "reason": "Meant her", "note": "n1"},
        {"operation": "link", "name": "Andrea", "reason": "Linked", "note": "n1", "spoken": "A."},
    ],
)
def test_only_a_settlement_names_the_ambiguous_spoken_name(fields: dict[str, Any]):
    dumps = json.dumps(fields)
    with pytest.raises(ValidationError, match="only settle names the ambiguous spoken name"):
        EntityRequest.model_validate_json(dumps)


@pytest.mark.parametrize("field", ["statement", "reason"])
def test_a_card_read_does_not_accept_a_move_argument(field: str):
    with pytest.raises(ValidationError, match="card read does not accept statement or reason"):
        CardRequest.model_validate({"name": "Andrea", field: "something"})


def test_a_proposed_entity_is_confirmed_dropped_and_restored_with_a_reason_each_time(graph: Any):
    instance = "entities-" + uuid.uuid4().hex
    cards = CardGraph(graph, card_policy())
    EntityLinkGraph(graph, entity_link_policy()).propose(
        instance, (EntityProposal(name="Lab Printer", type="machine"),)
    )

    def run(operation: str, reason: str) -> dict[str, Any]:
        request = EntityRequest(operation=operation, name="Lab Printer", reason=reason)
        return entity_operation(cards, instance, request)

    assert run("confirm", "Seen on the network")["entity"]["status"] == "confirmed"
    assert run("drop", "Retired")["entity"]["status"] == "dropped"
    restored = run("undrop", "Back in use")
    assert restored["entity"]["status"] == "confirmed"
    assert [event["action"] for event in restored["history"]][-3:] == ["confirm", "drop", "undrop"]


def test_a_status_request_changes_nothing_and_returns_the_entity(graph: Any):
    instance = "entities-" + uuid.uuid4().hex
    cards = CardGraph(graph, card_policy())
    entity_operation(
        cards,
        instance,
        EntityRequest(operation="create", name="Office NAS", kind="machine", reason="Fixture"),
    )
    shown = entity_operation(cards, instance, EntityRequest(operation="status", name="Office NAS"))
    assert shown["entity"]["name"] == "Office NAS"
    assert len(shown["history"]) == 1
