"""Real-store lessons by fit: every admitted owned lesson near the action, nothing else."""

import pytest
from fastapi.testclient import TestClient
from test_lesson_graph import document, tokens
from test_lesson_graph import lessons as lessons
from test_lesson_read import nominate

from anamnema.action_lessons import ActionLessons, action_policy
from anamnema.condition_judge import ConditionCheck
from anamnema.graph_store import GraphStore
from anamnema.lesson_policy import LessonPolicy, lesson_policy
from anamnema.memory_engine import MemoryEngine
from anamnema.memory_models import MemoryInputError
from anamnema.memory_service import create_memory_app
from anamnema.search_services import CPUEncoder
from anamnema.service_config import load_service

NEAR = (1.0, 0.0, 0.0, 0.0)
FAR = (0.0, 1.0, 0.0, 0.0)


class Encoder(CPUEncoder):
    """Query vectors by subject word, as the fixture encoder does for passages."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], bool]] = []

    def encode(
        self, texts: list[str], passage: bool, *, subjects: list[str] | None = None
    ) -> tuple[tuple[float, ...], ...]:
        self.calls.append((texts, passage))
        return tuple(NEAR if "retention" in text else FAR for text in texts)


class Engine(MemoryEngine):
    """The parts of the engine the advice route reads: the store, encoder and lesson policy."""

    def __init__(self, store: GraphStore, encoder: CPUEncoder, lessons: LessonPolicy) -> None:
        self.store, self.encoder, self.lesson_settings = store, encoder, lessons


def save(owner, graph, identity, embedding=NEAR):
    proposed = document(id=identity, statement=f"{identity} statement", embedding=embedding)
    proposed = proposed.model_copy(
        update={"episodes": (proposed.episodes[0].model_copy(update={"evidence": "ruling"}),)}
    )
    graph.write(owner, proposed, 0, tokens(owner, graph))


def test_every_near_admitted_lesson_comes_with_its_routes_not_a_fixed_count(lessons):
    owner, graph = lessons
    for identity in ("lesson-one", "lesson-two", "lesson-three"):
        save(owner, graph, identity)
    save(owner, graph, "lesson-far", FAR)
    encoder = Encoder()
    found = ActionLessons(graph.store, encoder, lesson_policy()).fitting(
        owner, "Bash\ncommand: purge retention"
    )["lessons"]
    assert sorted(item["id"] for item in found) == ["lesson-one", "lesson-three", "lesson-two"]
    assert all(item["similarity"] >= action_policy().min_similarity for item in found)
    assert found[0]["routes"] == [
        {"condition": "Before using retention", "correction": "Read the source", "exception": False}
    ]
    assert encoder.calls == [(["Bash\ncommand: purge retention"], False)]


def test_unrelated_stopped_and_foreign_lessons_stay_away(lessons):
    owner, store = lessons
    save(owner, store, "lesson-one")
    finder = ActionLessons(store.store, Encoder(), lesson_policy())
    assert finder.fitting(owner, "Bash\ncommand: ls")["lessons"] == []
    assert finder.fitting("someone-else", "purge retention")["lessons"] == []
    nominate(owner, store)
    assert finder.fitting(owner, "purge retention")["lessons"] == []


class Holding(ConditionCheck):
    """A condition check that says one route of one lesson holds."""

    def __init__(self, holds):
        self.holds, self.asked = holds, []

    def holding(self, action, cwd, lessons):
        found = lessons
        self.asked.append((action, cwd, [item["id"] for item in found]))
        return self.holds


def test_with_the_condition_check_only_holding_lessons_and_routes_come(lessons):
    owner, graph = lessons
    for identity in ("lesson-one", "lesson-two"):
        save(owner, graph, identity)
    check = Holding({"lesson-two": [0]})
    finder = ActionLessons(graph.store, Encoder(), lesson_policy(), check=check)
    found = finder.fitting(owner, "Bash\ncommand: purge retention", "/work")["lessons"]
    assert [item["id"] for item in found] == ["lesson-two"]
    assert found[0]["routes"][0]["condition"] == "Before using retention"
    assert check.asked[0][:2] == ("Bash\ncommand: purge retention", "/work")
    assert sorted(check.asked[0][2]) == ["lesson-one", "lesson-two"]
    assert ActionLessons(graph.store, Encoder(), lesson_policy(), check=check).fitting(
        owner, "Bash\ncommand: ls"
    ) == {"lessons": [], "always": [], "fired": [], "advised": []}
    assert len(check.asked) == 1  # nothing near: the check is not asked


def test_action_bounds_are_explicit(lessons):
    owner, graph = lessons
    finder = ActionLessons(graph.store, Encoder(), lesson_policy())
    with pytest.raises(MemoryInputError):
        finder.fitting(owner, " ")
    bounds_policy = action_policy()
    with pytest.raises(MemoryInputError):
        finder.fitting(owner, "x" * (bounds_policy.max_action_characters + 1))


def test_http_advice_route_uses_the_bearer_owner(lessons):
    owner, graph = lessons
    save(owner, graph, "lesson-one")
    engine = Engine(graph.store, Encoder(), lesson_policy())
    settings = load_service()
    client = TestClient(
        create_memory_app(engine, settings, {owner: "own-token", "other": "other-token"})
    )
    body = {"action": "Bash\ncommand: purge retention", "cwd": "/work"}
    assert client.post(settings.advice_path, json=body).status_code == 401
    other = client.post(
        settings.advice_path, json=body, headers={"Authorization": "Bearer other-token"}
    )
    assert other.status_code == 200
    assert other.json() == {
        "lessons": [],
        "always": [],
        "fired": [],
        "advised": [],
    }
    own = client.post(
        settings.advice_path, json=body, headers={"Authorization": "Bearer own-token"}
    )
    assert own.status_code == 200, own.text
    assert [item["id"] for item in own.json()["lessons"]] == ["lesson-one"]
    extra = {**body, "count": 2}
    assert (
        client.post(
            settings.advice_path, json=extra, headers={"Authorization": "Bearer own-token"}
        ).status_code
        == 422
    )


def test_http_advice_route_takes_a_failure_by_the_activities_it_names(lessons):
    owner, graph = lessons
    proposed = document(id="lesson-gate", statement="lesson-gate statement", embedding=NEAR)
    proposed = proposed.model_copy(
        update={
            "concepts": ("code-quality-gate",),
            "episodes": (proposed.episodes[0].model_copy(update={"evidence": "ruling"}),),
        }
    )
    graph.write(owner, proposed, 0, tokens(owner, graph))
    engine = Engine(graph.store, Encoder(), lesson_policy())
    settings = load_service()
    client = TestClient(create_memory_app(engine, settings, {owner: "own-token"}))
    body = {"action": "pytest: 2 failed", "cwd": "/work", "failure": True, "spent": []}
    answer = client.post(
        settings.advice_path, json=body, headers={"Authorization": "Bearer own-token"}
    )
    assert answer.status_code == 200, answer.text
    assert [item["id"] for item in answer.json()["lessons"]] == ["lesson-gate"]
    assert answer.json()["named"] == ["code-quality-gate"]
