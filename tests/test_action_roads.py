"""The concept road and the rule lessons before an action.

Real-store lessons, as in test_action_lessons: a lesson linked to an activity concept comes when
the action reaches that concept, even far in meaning; a lesson whose proven match rule fits comes
every time, with only the routes whose rules fit.
"""

import io
import json
from pathlib import Path
from typing import Any, cast

import pytest
from test_action_lessons import NEAR, Encoder
from test_lesson_graph import document, tokens
from test_lesson_graph import lessons as lessons

from anamnema import action_hook, recall_hook
from anamnema.action_hook import action_hook_policy, run_action
from anamnema.action_lessons import ActionLessons, action_policy
from anamnema.concepts import Concept, Vocabulary, guard, load_vocabulary
from anamnema.lesson_policy import lesson_policy
from anamnema.lesson_roads import LessonRoads, in_turns_of
from anamnema.memory_models import MemoryInputError
from anamnema.recall_hook import RecallDeployment
from anamnema.setup_config import SetupError

GATE = {"command": "uv run pytest -q tests", "run_in_background": False}
RULE = {"route": 0, "tools": ["Bash"], "programs": ["pytest"], "background": False}


def save(owner: str, graph: Any, identity: str, concepts: tuple[str, ...] = ()) -> None:
    # Far in meaning from every action here (the fixture encoder gives them FAR): only the
    # concept road or a rule can bring them.
    proposed = document(id=identity, statement=f"{identity} statement", embedding=NEAR)
    proposed = proposed.model_copy(
        update={
            "concepts": concepts,
            "episodes": (proposed.episodes[0].model_copy(update={"evidence": "ruling"}),),
        }
    )
    graph.write(owner, proposed, 0, tokens(owner, graph))


def test_a_concept_the_action_reaches_brings_its_lessons(lessons: Any) -> None:
    owner, graph = lessons
    save(owner, graph, "lesson-gate", ("code-quality-gate",))
    save(owner, graph, "lesson-commit", ("commit-changes",))
    finder = ActionLessons(graph.store, Encoder(), lesson_policy())
    found = finder.fitting(owner, "Bash\ncommand: uv run pytest", None, "Bash", GATE)
    assert [(i["id"], i.get("via")) for i in found["lessons"]] == [
        ("lesson-gate", ["code-quality-gate"])
    ]
    plain = finder.fitting(owner, "Bash\ncommand: uv run pytest")
    assert plain["lessons"] == []
    assert plain["always"] == []


def test_a_proven_rule_brings_its_lesson_every_time_with_its_routes(lessons: Any) -> None:
    owner, graph = lessons
    save(owner, graph, "lesson-bg")
    roads = LessonRoads(graph.store)
    assert roads.set_rules(owner, "lesson-bg", [{**RULE, "proven_by": ["c001"]}]) == 1
    finder = ActionLessons(graph.store, Encoder(), lesson_policy())
    found = finder.fitting(owner, "Bash\ncommand: uv run pytest", None, "Bash", GATE)
    assert [i["id"] for i in found["always"]] == ["lesson-bg"]
    assert len(found["always"][0]["routes"]) == 1
    encoder = Encoder()
    repeat = ActionLessons(graph.store, encoder, lesson_policy()).fitting(
        owner, "Bash\ncommand: uv run pytest", None, "Bash", GATE, (False, frozenset())
    )
    assert repeat["always"] == found["always"]
    assert encoder.calls == []
    background = {**GATE, "run_in_background": True}
    assert finder.fitting(owner, "x", None, "Bash", background)["always"] == []
    roads.set_rules(owner, "lesson-bg", [RULE])  # unproven: not on the live path
    assert finder.fitting(owner, "x", None, "Bash", GATE)["always"] == []
    assert roads.set_rules(owner, "lesson-bg", []) == 0
    assert roads.rule_lessons(owner) == []


def test_rules_are_checked_before_they_are_written(lessons: Any) -> None:
    owner, graph = lessons
    save(owner, graph, "lesson-bg")
    roads = LessonRoads(graph.store)
    with pytest.raises(SetupError, match="route the lesson does not have"):
        roads.set_rules(owner, "lesson-bg", [{**RULE, "route": 9}])
    with pytest.raises(SetupError, match="integer route"):
        roads.set_rules(owner, "lesson-bg", [{"tools": ["Bash"]}])
    with pytest.raises(SetupError, match="no owned valid lesson"):
        roads.set_rules(owner, "lesson-gone", [RULE])


def test_every_packaged_concept_is_in_the_lesson_vocabulary() -> None:
    names = {k: c.definition for k, c in load_vocabulary().concepts.items()}
    assert names == dict(lesson_policy().concepts)


def test_a_proposed_concept_passes_its_guard_only_when_its_examples_hold() -> None:
    from anamnema.action_targets import action_concepts

    vocabulary = load_vocabulary()
    proposed = Concept("helm-release", "Releasing a chart with helm.", ("helm upgrade",))
    fires = {"tool": "Bash", "command": "helm upgrade api ./chart"}
    quiet = {"tool": "Bash", "command": "helm list"}
    assert guard(vocabulary, proposed, fires, quiet, action_concepts, 5) == []
    taken = Concept("ruff-again", "Linting.", ("ruff",))
    problems = guard(vocabulary, taken, fires, quiet, action_concepts, 5)
    assert any("shorter than" in p for p in problems)
    assert any("overlaps" in p for p in problems)
    assert Vocabulary("v", {}).of_action("Write", "", "a.py") == set()


@pytest.fixture
def bearer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recall_hook, "service_bearer", lambda _d, _s: "fixture-bearer")


def _pre_tool(tmp_path: Path, tool_input: dict[str, Any], tool: str = "Bash") -> io.StringIO:
    data = {
        "hook_event_name": "PreToolUse",
        "tool_name": tool,
        "tool_input": tool_input,
        "cwd": str(tmp_path),
        "session_id": "s1",
    }
    return io.StringIO(json.dumps(data))


def test_the_hook_warns_a_foreground_gate_sends_the_input_and_shows_rules_first(
    tmp_path: Path, bearer: None
) -> None:
    sent: list[dict[str, Any]] = []

    def ask(_url: str, body: dict[str, Any], _token: str, _policy: Any) -> dict[str, Any]:
        sent.append(body)
        lesson = {
            "id": "L1",
            "statement": "Gates in the background.",
            "severity": "normal",
            "routes": [{"condition": "a gate", "correction": "background", "exception": False}],
        }
        return {"always": [lesson], "lessons": []}

    deployment = RecallDeployment(instance="aura", cwd=tmp_path, config=tmp_path / "s.json")
    out = run_action(_pre_tool(tmp_path, GATE), deployment, action_hook_policy(), ask)
    context = out["hookSpecificOutput"]["additionalContext"]
    assert context.startswith("Foreground gate: this runs pytest in the foreground.")
    assert context.index("they come every time") < context.index("[L1]")
    assert sent[0]["tool"] == "Bash"
    assert sent[0]["tool_input"] == GATE


def test_a_command_that_only_reads_brings_nothing(tmp_path: Path, bearer: None) -> None:
    def ask(*_args: Any) -> dict[str, Any]:
        raise AssertionError("no lessons before a read")

    deployment = RecallDeployment(instance="aura", cwd=tmp_path, config=tmp_path / "s.json")
    for command in ("git status", "grep -rn pytest src", "ls -la"):
        stream = _pre_tool(tmp_path, {"command": command})
        assert run_action(stream, deployment, action_hook_policy(), ask) == {}, command


def test_the_gate_warning_comes_while_the_service_rests(tmp_path: Path, bearer: None) -> None:
    from anamnema.hook_session import SessionState, save_session, state_path

    path = state_path(tmp_path / "st", "s1")
    assert path is not None
    save_session(path, SessionState(resting_until=10**12))
    deployment = RecallDeployment(
        instance="aura", cwd=tmp_path, config=tmp_path / "s.json", state_dir=tmp_path / "st"
    )
    out = run_action(
        _pre_tool(tmp_path, GATE), deployment, action_hook_policy(), action_hook.recall_hook.fetch
    )
    assert "Foreground gate" in out["hookSpecificOutput"]["additionalContext"]


def test_without_a_check_the_concept_road_brings_only_the_nearest_two(lessons: Any) -> None:
    """Nearest first by meaning, and capped when nothing judges them."""
    owner, graph = lessons
    for number in range(4):
        save(owner, graph, f"lesson-gate-{number}", ("code-quality-gate",))
    finder = ActionLessons(graph.store, Encoder(), lesson_policy())
    found = finder.fitting(owner, "Bash\ncommand: uv run pytest", None, "Bash", GATE)
    concept = [i for i in found["lessons"] if i.get("via")]
    assert len(concept) == 2


def test_a_scratch_file_reaches_no_concept_lessons(lessons: Any) -> None:
    """A throwaway file is not the work."""
    from anamnema.action_targets import SCRATCH_PREFIXES

    owner, graph = lessons
    save(owner, graph, "lesson-code", ("write-code",))
    finder = ActionLessons(graph.store, Encoder(), lesson_policy())
    scratch = {"file_path": f"{SCRATCH_PREFIXES[0]}probe/x.py"}
    assert finder.fitting(owner, "Edit x.py", None, "Edit", scratch)["lessons"] == []
    real = {"file_path": "/home/u/project/src/x.py"}
    assert [i["id"] for i in finder.fitting(owner, "Edit x.py", None, "Edit", real)["lessons"]] == [
        "lesson-code"
    ]


def test_the_generic_safety_activity_is_packaged() -> None:
    """Secret-in-input is generic and kept."""
    vocabulary = load_vocabulary()
    assert "secret-in-input" in vocabulary.of_action("Bash", "sshpass -f pw ssh host", "")


def test_anamnemas_own_reads_bring_nothing(tmp_path: Path, bearer: None) -> None:
    """A memory read is not an action."""

    def ask(*_args: Any) -> dict[str, Any]:
        raise AssertionError("no lessons before a read")

    deployment = RecallDeployment(instance="aura", cwd=tmp_path, config=tmp_path / "s.json")
    for command in ("anamnema source --note n1", "anamnema search --question x"):
        stream = _pre_tool(tmp_path, {"command": command})
        assert run_action(stream, deployment, action_hook_policy(), ask) == {}, command


def test_a_concept_lesson_without_a_vector_is_passed_over_not_a_failure(lessons: Any) -> None:
    """A null similarity must not reach float() and fail every action."""
    owner, graph = lessons
    save(owner, graph, "lesson-bare", ("code-quality-gate",))
    save(owner, graph, "lesson-gate", ("code-quality-gate",))
    label = graph.store.settings.lesson_label
    graph.store.write(
        lambda tx: tx.run(
            f"MATCH (l:{label} {{lesson_id:'lesson-bare'}}) REMOVE l.passage_vector"
        ).consume()
    )
    finder = ActionLessons(graph.store, Encoder(), lesson_policy())
    found = finder.fitting(owner, "Bash\ncommand: uv run pytest", None, "Bash", GATE)
    assert [i["id"] for i in found["lessons"]] == ["lesson-gate"]


def test_a_card_command_is_not_taken_for_a_read() -> None:
    """Card also promotes, demotes and forgets moves, abbreviated flags included."""
    from anamnema.action_targets import only_reads

    policy = action_hook_policy()
    for command in (
        "anamnema card --entity X",
        "anamnema card --entity X --promote L1 --reason r",
        "anamnema card --entity X --prom L1 --reason r",
    ):
        assert not only_reads(command, policy.read_commands, policy.write_words), command


def test_a_ruling_meets_every_live_lesson_on_its_activity(lessons: Any) -> None:
    # on 2026-11-30 a changed rule met only the one of its three
    # lessons that was among the nearest in meaning; the others kept telling the old rule.
    owner, graph = lessons
    save(owner, graph, "lesson-gate", ("code-quality-gate",))
    save(owner, graph, "lesson-other", ("commit-changes",))
    store = graph.store
    s = store.settings

    def link(tx: Any) -> None:
        tx.run(
            f"MATCH (l:{s.lesson_label} {{instance:$owner, lesson_id:'lesson-gate'}})"
            "-[:APPLIES_WHEN]->(c) "
            f"MATCH (n:{s.note_label} {{instance:$owner, note_id:'note-one'}}) "
            "MERGE (n)-[:APPLIES_WHEN]->(c)",
            owner=owner,
        ).consume()

    store.write(link)
    roads = LessonRoads(store)
    assert roads.on_activity(owner, ["note-one"], 30, 10) == (["lesson-gate"], 0)
    assert roads.on_activity(owner, ["note-one"], 0, 1) == (["lesson-gate"], 0)
    assert roads.on_activity(owner, ["note-one"], 30, 0) == ([], 0)
    assert roads.on_activity(owner, [], 30, 10) == ([], 0)


class _Rows:
    """A store that answers the activity query with fixed rows."""

    def __init__(self, rows: list[dict[str, Any]], settings: Any) -> None:
        self.rows, self.settings = rows, settings

    def read(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        return self.rows


def test_one_call_meets_narrow_activities_first_and_never_more_than_the_total(
    lessons: Any,
) -> None:
    # the cap held per activity, so 40 rules over many activities gave the
    # judge 420 lessons. One call now gives at most all_up_to + limit, the narrowest first.
    _, graph = lessons

    def taken(prefix: str, count: int, score: float) -> list[dict[str, Any]]:
        return [{"id": f"{prefix}-{i}", "score": score - i * 0.001} for i in range(count)]

    rows = [
        {"found": 400, "taken": taken("broad", 10, 0.99)},
        {"found": 300, "taken": taken("plan", 10, 0.98)},
        {"found": 24, "taken": taken("narrow", 24, 0.2)},
    ]
    roads = LessonRoads(cast("Any", _Rows(rows, graph.store.settings)))
    found, left = roads.on_activity("owner", ["n1"], 30, 10)
    total = 40
    assert len(found) == total
    assert {f"narrow-{i}" for i in range(24)} <= set(found)
    assert found[0] == "broad-0"
    assert left == 400 + 300 + 24 - total


def test_pairs_of_the_lessons_just_born_only(lessons: Any) -> None:
    # the birth merge asks only about the lessons a build just made.
    from anamnema.lesson_search import LessonSearch

    owner, graph = lessons
    save(owner, graph, "lesson-a", ("code-quality-gate",))
    save(owner, graph, "lesson-b", ("code-quality-gate",))
    save(owner, graph, "lesson-c", ("commit-changes",))
    search = LessonSearch(graph.store)
    every = search.pairs(owner, 3, 0.0)
    assert {pair[:2] for pair in every} == {
        ("lesson-a", "lesson-b"),
        ("lesson-a", "lesson-c"),
        ("lesson-b", "lesson-c"),
    }
    born = search.pairs(owner, 3, 0.0, ["lesson-c"])
    assert {pair[:2] for pair in born} == {("lesson-a", "lesson-c"), ("lesson-b", "lesson-c")}


TWO_ACTIVITIES = {"command": "git commit -m change && uv run pytest -q tests"}


def _ranked(owner: str, graph: Any, identity: str, concepts: tuple[str, ...], severity: str):
    proposed = document(id=identity, statement=f"{identity} statement", embedding=NEAR)
    proposed = proposed.model_copy(
        update={
            "concepts": concepts,
            "severity": severity,
            "episodes": (proposed.episodes[0].model_copy(update={"evidence": "ruling"}),),
        }
    )
    graph.write(owner, proposed, 0, tokens(owner, graph))


def test_without_the_near_road_only_the_concept_road_brings_lessons(lessons: Any) -> None:
    """A lesson near in meaning but on no activity the action reaches stays away when off."""
    owner, graph = lessons
    save(owner, graph, "lesson-near")
    save(owner, graph, "lesson-gate", ("code-quality-gate",))
    action = "Bash\ncommand: uv run pytest retention"
    both = ActionLessons(graph.store, Encoder(), lesson_policy())
    assert {i["id"] for i in both.fitting(owner, action, None, "Bash", GATE)["lessons"]} == {
        "lesson-near",
        "lesson-gate",
    }
    policy = action_policy().model_copy(update={"near_road": False})
    roads = ActionLessons(graph.store, Encoder(), lesson_policy(), policy=policy)
    assert [i["id"] for i in roads.fitting(owner, action, None, "Bash", GATE)["lessons"]] == [
        "lesson-gate"
    ]


def test_concept_turns_rank_by_severity_and_let_every_activity_speak(lessons: Any) -> None:
    """Unjudged, the places go by severity first, and one activity cannot take them all."""
    owner, graph = lessons
    for number in range(3):
        _ranked(owner, graph, f"lesson-a-gate-{number}", ("code-quality-gate",), "normal")
    _ranked(owner, graph, "lesson-z-commit", ("commit-changes",), "normal")
    _ranked(owner, graph, "lesson-z-gate-high", ("code-quality-gate",), "high")
    action = "Bash\ncommand: git commit -m change && uv run pytest -q tests"
    plain = ActionLessons(graph.store, Encoder(), lesson_policy())
    nearest = plain.fitting(owner, action, None, "Bash", TWO_ACTIVITIES)["lessons"]
    assert [i["id"] for i in nearest] == ["lesson-a-gate-0", "lesson-a-gate-1"]
    policy = action_policy().model_copy(update={"concept_turns": True})
    turns = ActionLessons(graph.store, Encoder(), lesson_policy(), policy=policy)
    found = turns.fitting(owner, action, None, "Bash", TWO_ACTIVITIES)["lessons"]
    assert [i["id"] for i in found] == ["lesson-z-gate-high", "lesson-z-commit"]


def test_the_concept_road_can_measure_nearness_from_the_action_in_words(lessons: Any) -> None:
    """Its description and what it does, never the whole text it writes."""
    owner, graph = lessons
    save(owner, graph, "lesson-gate", ("code-quality-gate",))
    gate = {**GATE, "description": "Run the tests"}
    encoder = Encoder()
    policy = action_policy().model_copy(update={"query_characters": 300})
    finder = ActionLessons(graph.store, encoder, lesson_policy(), policy=policy)
    found = finder.fitting(owner, "Bash\ncommand: uv run pytest -q tests", None, "Bash", gate)
    assert [i["id"] for i in found["lessons"]] == ["lesson-gate"]
    assert (["Run the tests run uv run pytest"], False) in encoder.calls


def test_in_turns_keeps_each_concepts_order_and_starts_with_the_best() -> None:
    home = {"a1": "a", "a2": "a", "a3": "a", "b1": "b", "c1": "c"}
    assert in_turns_of(["a1", "a2", "b1", "a3", "c1"], home) == ["a1", "b1", "c1", "a2", "a3"]


def test_a_failure_brings_the_lessons_of_the_activities_it_names_once(lessons: Any) -> None:
    """Its words name the activity; an activity the session already met is passed over."""
    owner, graph = lessons
    save(owner, graph, "lesson-gate", ("code-quality-gate",))
    save(owner, graph, "lesson-commit", ("commit-changes",))
    finder = ActionLessons(graph.store, Encoder(), lesson_policy())
    found = finder.named(owner, "pyright: 3 errors found", None, frozenset())
    assert [i["id"] for i in found["lessons"]] == ["lesson-gate"]
    assert found["named"] == ["code-quality-gate"]
    assert found["advised"] == ["code-quality-gate"]
    again = finder.named(owner, "pyright: 3 errors found", None, frozenset({"code-quality-gate"}))
    assert again == {"lessons": [], "always": [], "named": [], "advised": []}
    assert finder.named(owner, "connection refused", None, frozenset())["named"] == []


def test_a_failure_text_is_bounded(lessons: Any) -> None:
    owner, graph = lessons
    finder = ActionLessons(graph.store, Encoder(), lesson_policy())
    for text in ("  ", "x" * (finder.policy.max_action_characters + 1)):
        with pytest.raises(MemoryInputError):
            finder.named(owner, text, None, frozenset())
