"""A note's project, its decision label, and a deleted project retired."""

import argparse
import uuid
from datetime import date

import pytest

from anamnema.facets import FacetPolicy, project_of
from anamnema.note_origin import OriginPolicy, origin, origin_policy
from anamnema.project_cli import run_project
from anamnema.retrieval import replaced_line
from anamnema.setup_config import SetupError

HOME = FacetPolicy(
    project_roots=("/home/u/Projects",),
    renamed_projects={"PublicMemory": "Anamnema"},
    unlabelled_projects=("notes",),
)
RULES = OriginPolicy(decision_kinds=("decision", "rule"), decision_age_days=90)
TODAY = date(2026, 12, 7)


def test_a_project_is_the_first_folder_under_a_root():
    assert HOME.project("/home/u/Projects/shop-app/frontend") == "shop-app"
    assert HOME.project("/home/u/Projects/PublicMemory") == "Anamnema"
    assert HOME.project("/home/u/Projects") is None
    assert HOME.project("/srv/scratch") == "scratch"
    assert HOME.project("") is None
    assert project_of(
        ["/home/u/Projects/shop-app/server", "/srv/x", "/home/u/Projects/shop-app"], HOME
    )
    assert project_of(["/home/u/Projects/shop-app/server"]) == "server"  # no roots: as before
    assert project_of([], HOME) is None


def test_a_decision_names_its_project_and_its_age():
    decided = {"kind": "decision", "project": "shop-app", "said_at": "2026-12-01"}
    assert origin(decided, TODAY, RULES, HOME) == "; decided in shop-app"
    assert origin({**decided, "project": "PublicMemory"}, TODAY, RULES, HOME) == (
        "; decided in Anamnema"
    )
    assert origin({**decided, "project": "notes"}, TODAY, RULES, HOME) == ""
    assert origin({**decided, "kind": "principle"}, TODAY, RULES, HOME) == ""
    happened = {**decided, "event_time": "2025-11-20T10:00:00"}
    assert origin(happened, TODAY, RULES, HOME) == "; decided in shop-app; 12 months ago"
    one = {"kind": "rule", "said_at": "2026-11-01"}
    assert origin(one, TODAY, RULES.model_copy(update={"decision_age_days": 30}), HOME) == (
        "; 1 month ago"
    )
    assert origin({"kind": "rule", "said_at": "bad"}, TODAY, RULES, HOME) == ""
    assert origin_policy().decision_kinds == ("decision", "rule")


def test_a_retired_note_is_named_as_retired_in_a_search():
    retired = {"id": "n1", "text": "use Postgres", "status": "retired", "retired_project": "old"}
    assert replaced_line(retired, 80) == "retired with project old: use Postgres [n1]"


def _setup(graph, owner):
    s = graph.settings

    def work(tx):
        tx.run(
            f"CREATE (go:{s.group_label} {{id:$a, instance:$i, kind:'project', value:'old'}}),"
            f" (gn:{s.group_label} {{id:$b, instance:$i, kind:'project', value:'other'}}),"
            f" (d1:{s.note_label} {{id:$c, instance:$i, note_id:'d1', kind:'decision'}}),"
            f" (d2:{s.note_label} {{id:$d, instance:$i, note_id:'d2', kind:'rule'}}),"
            f" (p1:{s.note_label} {{id:$e, instance:$i, note_id:'p1', kind:'principle'}}),"
            f" (k1:{s.note_label} {{id:$f, instance:$i, note_id:'k1', kind:'decision'}}),"
            f" (l:{s.lesson_label} {{id:$g, instance:$i, lesson_id:'l1', status:'reviewed'}}),"
            " (d1)-[:IN_GROUP]->(go), (d2)-[:IN_GROUP]->(go), (p1)-[:IN_GROUP]->(go),"
            " (k1)-[:IN_GROUP]->(gn), (d2)-[:EPISODE_OF]->(l), (k1)-[:EPISODE_OF]->(l)",
            i=owner,
            **{key: f"{owner}-{key}" for key in "abcdefg"},
        )

    graph.write(work)


def _args(owner, **given):
    fields = {"instance": owner, "retire": None, "restore": None, "reason": None, "apply": False}
    return argparse.Namespace(**(fields | given))


def test_a_retired_project_keeps_what_became_general_and_comes_back(graph):
    owner = "project-" + uuid.uuid4().hex
    _setup(graph, owner)
    dry = run_project(_args(owner, retire="old", reason="deleted"), graph)
    assert dry["decisions"] == 2 and dry["retiring"] == 1 and dry["retired"] == 0
    assert dry["kept_general"] == [{"note": "d2", "lesson": "l1", "also_in": ["other"]}]
    done = run_project(_args(owner, retire="old", reason="deleted", apply=True), graph)
    assert done["retired"] == 1
    status = {
        r["id"]: r["s"]
        for r in graph.read(
            f"MATCH (n:{graph.settings.note_label} {{instance:$i}}) "
            "RETURN n.note_id AS id, n.status AS s",
            i=owner,
        )
    }
    assert status == {"d1": "retired", "d2": None, "p1": None, "k1": None}
    assert run_project(_args(owner, restore="old"), graph)["restored"] is None
    assert run_project(_args(owner, restore="old", apply=True), graph)["restored"] == 1
    with pytest.raises(SetupError, match="needs --reason"):
        run_project(_args(owner, retire="old"), graph)


def test_the_line_before_an_action_carries_the_label():
    from anamnema.recall_hook import _note_line
    from anamnema.web_notes import web_notes_policy

    note = {
        "id": "n1",
        "kind": "decision",
        "text": "t",
        "said_at": "2026-12-01",
        "project": "shop-app",
    }
    line = _note_line(note, 200, web_notes_policy(), "2026-12-07")
    assert line == "- [decision] t (2026-12-01; decided in shop-app) [n1]"
