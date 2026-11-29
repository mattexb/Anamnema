"""Exact facets by code (the source project facets.py port, alignment feature 7, 2026-11-28)."""

import uuid
from typing import Any

import pytest
from test_graph import note

from anamnema.facets import FacetPolicy, facet_policy, facets_of, project_of, record_project
from anamnema.memory_models import Facet
from anamnema.retrieval import Retriever
from anamnema.retrieval_config import load_retrieval


def _pairs(facets: tuple[Facet, ...]) -> list[tuple[str, str]]:
    return [(f.kind, f.value) for f in facets]


@pytest.mark.parametrize(
    ("text", "ips"),
    [
        ("The NAS is at 192.0.2.50.", ["192.0.2.50"]),
        ("The NAS is at 192.0.2.50 now", ["192.0.2.50"]),
        ("typo 198.51.100.2.6 here", ["198.51.100.2"]),
        ("(203.0.113.1), and 198.51.100.9;", ["198.51.100.9", "203.0.113.1"]),
        ("not an ip 300.1.2.3 or 203.0.113.256", []),
        ("version 1.2.3 only three parts", []),
        ("at 192.0.002.010 padded", []),
    ],
)
def test_an_ip_is_four_octets_whatever_ends_the_sentence(text: str, ips: list[str]) -> None:
    """A full stop after an address, or a typo's fifth part, never loses the address."""
    assert [f.value for f in facets_of(text, None, facet_policy()) if f.kind == "ip"] == ips


def test_names_ips_issues_and_acronyms_are_found_by_code() -> None:
    text = (
        "srv-db-001 at 192.0.2.41:7687 runs SMTP tasks; fixed in #49, see run_gates and "
        "node-ws3; plain words, a-b and 2026 stay out"
    )
    assert _pairs(facets_of(text, "Anamnema", facet_policy())) == [
        ("acronym", "smtp"),
        ("ip", "192.0.2.41"),
        ("issue", "anamnema#49"),
        ("name", "node-ws3"),
        ("name", "run_gates"),
        ("name", "srv-db-001"),
        ("project", "anamnema"),
    ]
    assert ("issue", "anamnema#49") not in _pairs(facets_of(text, None, facet_policy()))


def test_aliases_merge_spellings_and_prefixes_name_tools() -> None:
    policy = FacetPolicy(aliases={"gpu-01": "gpuhost"}, tool_prefixes=("acme-",))
    assert _pairs(facets_of("gpu-01 and acme-send", None, policy)) == [
        ("name", "acme-send"),
        ("name", "gpuhost"),
    ]
    assert _pairs(facets_of("acme-send", None, facet_policy())) == []


def test_the_project_is_the_most_common_folder() -> None:
    assert project_of(["/home/u/work/webapp", "/home/u/work/webapp/", "/x/tools"]) == "webapp"
    assert record_project([{"cwd": "/home/u/work/webapp"}, {}]) == "webapp"
    assert project_of([]) is None


def test_a_question_naming_a_host_finds_its_note_by_the_name(graph: Any) -> None:
    instance = "facets-" + uuid.uuid4().hex
    named = note(
        instance,
        "note-host",
        text="The graph runs on srv-db-001.",
        query_vector=(0.0, 1.0, 0.0, 0.0),
        passage_vector=(0.0, 1.0, 0.0, 0.0),
        facets=facets_of("The graph runs on srv-db-001.", None, facet_policy()),
    )
    graph.put(instance, (named,))
    settings = load_retrieval().model_copy(update={"rerank_enabled": False, "min_similarity": 0.0})
    found = Retriever(graph, settings).recall(
        instance, "what is on srv-db-001?", (1.0, 0.0, 0.0, 0.0)
    )
    assert [row["id"] for row in found["notes"]] == ["note-host"]
