"""A session start's open items and placement fault, read from a real store."""

import uuid
from typing import Any

from test_graph import note

from anamnema.memory_models import Facet
from anamnema.start_items import StartRequest, start_items


def test_the_projects_open_items_come_best_first_and_only_from_that_project(graph: Any) -> None:
    owner = "start-" + uuid.uuid4().hex
    elsewhere = (Facet(kind="project", value="other-project"),)
    graph.put(
        owner,
        (
            note(owner, "open-a-weak", kind="open"),
            note(owner, "open-z-strong", kind="open"),
            note(owner, "open-elsewhere", kind="open", facets=elsewhere),
            note(owner, "a-decision"),
            note(owner, "open-doubted", kind="open"),
        ),
    )
    # The insert sets every note's trust prior; the ranking needs them apart.
    trust = {"open-a-weak": (2.0, 2.0), "open-z-strong": (9.0, 1.0), "open-doubted": (1.0, 9.0)}
    for identity, (positive, negative) in trust.items():
        graph.write(
            lambda tx, i=identity, p=positive, n=negative: tx.run(
                f"MATCH (x:{graph.settings.note_label} {{instance:$o, note_id:$i}}) "
                "SET x.trust_positive=$p, x.trust_negative=$n",
                o=owner,
                i=i,
                p=p,
                n=n,
            ).consume()
        )
    asked = StartRequest(project="FIXTURE-project", kinds=("open",), count=3)
    found = start_items(graph, owner, asked)
    assert [n["id"] for n in found["notes"]] == ["open-z-strong", "open-a-weak"]
    assert found["unplaced"] == []
    one = start_items(graph, owner, asked.model_copy(update={"count": 1}))
    assert [n["id"] for n in one["notes"]] == ["open-z-strong"]
    anywhere = start_items(graph, owner, StartRequest(kinds=("open",), count=5))
    assert len(anywhere["notes"]) == 3  # the doubted one is below the trust floor


def test_advice_past_the_deadline_is_counted_only_when_asked(graph: Any) -> None:
    owner = "start-" + uuid.uuid4().hex
    graph.put(owner, (note(owner, "advice", kind="failure"),))
    late = StartRequest(placement_kinds=("failure",), placement_hours=0.0001)
    assert start_items(graph, owner, late) == {"notes": [], "unplaced": ["advice"]}
    patient = late.model_copy(update={"placement_hours": 24.0})
    assert start_items(graph, owner, patient)["unplaced"] == []
    assert start_items(graph, owner, StartRequest()) == {"notes": [], "unplaced": []}
