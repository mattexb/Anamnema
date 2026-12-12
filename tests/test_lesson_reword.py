"""A lesson's routes reworded by hand: a new version, the old kept, evidence still checked."""

import json
from argparse import Namespace
from importlib.resources import files

import pytest
from fastapi.testclient import TestClient
from service_fixtures import remote
from test_action_lessons import Encoder as ActionEncoder
from test_action_lessons import Engine
from test_lesson_graph import document, tokens
from test_lesson_graph import lessons as lessons

from anamnema.graph_store import MemoryDenied
from anamnema.lesson_models import LessonRoute
from anamnema.lesson_policy import lesson_policy
from anamnema.lesson_reword import HAND, retire_lesson, reword_routes, settle_lesson
from anamnema.lesson_roads import LessonRoads
from anamnema.lesson_search import LessonSearch
from anamnema.memory_service import create_memory_app
from anamnema.retrieval_config import load_retrieval
from anamnema.search_services import CPUEncoder
from anamnema.service_config import load_service
from anamnema.setup_config import SetupError

WIDER = LessonRoute(
    condition="Before any gate run, whole or on changed files",
    correction="Read the source",
    notes=("note-one",),
    exception=False,
)


class Encoder(CPUEncoder):
    def __init__(self) -> None:
        self.texts: list[str] = []

    def encode(
        self, texts: list[str], passage: bool, *, subjects: list[str] | None = None
    ) -> tuple[tuple[float, ...], ...]:
        assert passage
        self.texts += texts
        return tuple((0.0, 1.0, 0.0, 0.0) for _ in texts)


def through_service(command: str, args: Namespace, store, encoder) -> dict:
    """A lesson hand write as the command line runs it: through the service."""
    return remote(store, Namespace(**{**vars(args), "command": command}), encoder)


def run_reword(args: Namespace, store, encoder) -> dict:
    return through_service("reword-lesson", args, store, encoder)


def run_retire(args: Namespace, store, encoder) -> dict:
    return through_service("retire-lesson", args, store, encoder)


def run_settle(args: Namespace, store, encoder) -> dict:
    return through_service("settle-lesson", args, store, encoder)


def test_a_reword_is_a_new_version_with_the_old_routes_in_history(lessons):
    owner, graph = lessons
    graph.write(owner, document(), 0, tokens(owner, graph))
    encoder = Encoder()
    answer = reword_routes(graph, encoder, owner, "lesson-one", (WIDER,), "condition too narrow")
    assert answer == {"lesson": "lesson-one", "version": 2, "routes": 1}
    stored = graph.get(owner, "lesson-one")
    assert stored["routes"][0]["condition"] == WIDER.condition
    assert stored["model"] == f"{HAND}: condition too narrow"
    assert json.loads(stored["history"][0]["routes"])[0]["condition"] == "Before using retention"
    assert "Before any gate run" in encoder.texts[0]  # the passage is embedded from the new text


def test_a_reword_needs_routes_a_reason_and_cited_episode_notes(lessons):
    owner, graph = lessons
    graph.write(owner, document(), 0, tokens(owner, graph))
    route_encoder = Encoder()
    with pytest.raises(SetupError, match="route and a reason"):
        reword_routes(graph, route_encoder, owner, "lesson-one", (), "r")
    route_encoder = Encoder()
    with pytest.raises(SetupError, match="route and a reason"):
        reword_routes(graph, route_encoder, owner, "lesson-one", (WIDER,), " ")
    foreign = WIDER.model_copy(update={"notes": ("note-elsewhere",)})
    route_encoder = Encoder()
    with pytest.raises(ValueError, match="cite supplied episode notes"):
        reword_routes(graph, route_encoder, owner, "lesson-one", (foreign,), "r")
    route_encoder = Encoder()
    with pytest.raises(MemoryDenied):
        reword_routes(graph, route_encoder, "someone-else", "lesson-one", (WIDER,), "r")


def test_the_command_reads_a_checked_routes_file(lessons, tmp_path):
    owner, graph = lessons
    graph.write(owner, document(), 0, tokens(owner, graph))
    path = tmp_path / "routes.json"
    path.write_text(json.dumps([WIDER.model_dump(mode="json")]), encoding="utf-8")
    args = Namespace(instance=owner, lesson="lesson-one", routes_file=path, reason="too narrow")
    assert run_reword(args, graph.store, Encoder())["version"] == 2
    path.write_text('[{"condition": "c"}]', encoding="utf-8")
    route_encoder = Encoder()
    with pytest.raises(SetupError, match="routes file is invalid"):
        run_reword(args, graph.store, route_encoder)


def test_a_wrong_lesson_is_retired_once_with_its_history_kept(lessons):
    # a lesson whose rule the owner changed is wrong; retired, it keeps its notes and history and is
    # never written again.
    owner, graph = lessons
    graph.write(owner, document(), 0, tokens(owner, graph))
    answer = retire_lesson(graph, Encoder(), owner, "lesson-one", "the rule changed")
    assert answer == {"lesson": "lesson-one", "version": 2, "status": "retired"}
    stored = graph.get(owner, "lesson-one")
    assert stored["status"] == "retired" and stored["model"] == f"{HAND}: the rule changed"
    assert stored["history"][0]["status"] == "reviewed"
    with pytest.raises(SetupError, match="is retired"):
        retire_lesson(graph, Encoder(), owner, "lesson-one", "again")
    with pytest.raises(SetupError, match="needs a reason"):
        retire_lesson(graph, Encoder(), owner, "lesson-one", " ")
    args = Namespace(instance=owner, lesson="lesson-one", reason="r", statement=None)
    with pytest.raises(SetupError, match="is retired"):
        run_retire(args, graph.store, Encoder())


def test_a_conflict_is_listed_then_settled_by_hand_and_reworded(lessons):
    owner, graph = lessons
    disputed = document(status="conflict", conflict="n1 forbids chaining; n2 allows it")
    graph.write(owner, disputed, 0, tokens(owner, graph))
    roads = LessonRoads(graph.store)
    assert roads.conflicts(owner, 5) == [
        {
            "id": "lesson-one",
            "statement": disputed.statement,
            "conflict": "n1 forbids chaining; n2 allows it",
        }
    ]
    args = Namespace(
        instance=owner, lesson="lesson-one", reason="Matteo, 2026-11-30", statement="Reworded."
    )
    assert run_settle(args, graph.store, Encoder()) == {
        "lesson": "lesson-one",
        "version": 2,
        "status": "reviewed",
    }
    stored = graph.get(owner, "lesson-one")
    assert (stored["status"], stored["conflict"], stored["statement"]) == (
        "reviewed",
        "",
        "Reworded.",
    )
    assert roads.conflicts(owner, 5) == []
    with pytest.raises(SetupError, match="needs a reason"):
        settle_lesson(graph, Encoder(), owner, "lesson-one", "")
    assert run_retire(args, graph.store, Encoder())["status"] == "retired"


def test_http_conflicts_route_lists_only_the_bearers_own(lessons):
    owner, graph = lessons
    graph.write(owner, document(status="conflict", conflict="two rules"), 0, tokens(owner, graph))
    engine = Engine(graph.store, ActionEncoder(), lesson_policy())
    settings = load_service()
    client = TestClient(
        create_memory_app(engine, settings, {owner: "own-token", "other": "other-token"})
    )
    path = settings.lesson_conflicts_path
    assert client.post(path, json={"limit": 5}).status_code == 401
    own = client.post(path, json={"limit": 5}, headers={"Authorization": "Bearer own-token"})
    assert own.status_code == 200, own.text
    assert [item["id"] for item in own.json()["conflicts"]] == ["lesson-one"]
    other = client.post(path, json={"limit": 5}, headers={"Authorization": "Bearer other-token"})
    assert other.json() == {"conflicts": []}


def test_files_written_before_the_new_keys_still_load(tmp_path):
    # Three optional keys were added; an operator file without them loads.
    for name, loader, key in (
        ("retrieval.json", load_retrieval, "replaced_characters"),
        ("memory_service.json", load_service, "lesson_conflicts_path"),
        ("lessons.json", lesson_policy, "concept_candidates"),
    ):
        raw = json.loads(files("anamnema").joinpath(f"config/{name}").read_text("utf-8"))
        packaged = loader()
        raw.pop(key)
        raw.pop("ruling_kinds", None)
        path = tmp_path / name
        path.write_text(json.dumps(raw), encoding="utf-8")
        assert getattr(loader(path), key) == getattr(packaged, key)


def test_retired_is_final_in_the_guarded_write_and_merge_pairing(lessons):
    # Elian, 2026-12-04: retired must hold in the storage write, not only in the reads.
    owner, graph = lessons
    graph.write(owner, document(), 0, tokens(owner, graph))
    retire_lesson(graph, Encoder(), owner, "lesson-one", "the rule changed")
    revision = graph.get(owner, "lesson-one")["revision"]
    stale = document(statement="Brought back by a stale judgement.")
    with pytest.raises(SetupError, match="lesson-one is retired"):
        graph.write(owner, stale, revision, tokens(owner, graph))
    assert graph.get(owner, "lesson-one")["status"] == "retired"
    assert LessonSearch(graph.store).pairs(owner, 5, 0.0) == []
