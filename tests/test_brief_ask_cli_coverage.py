"""brief-ask: the deployment it needs, the stack it opens, and a briefing built and delivered."""

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest
from test_graph import note
from test_subjects import NEAR, Encoder, _ask, _held

from anamnema import brief_ask_cli
from anamnema.briefing_files import BriefFiles
from anamnema.briefing_stack import BriefStack
from anamnema.continuity_config import ContinuityConfig
from anamnema.delivery_log import BRIEFING_CHANNEL, delivery_path
from anamnema.hook_session import SessionState, save_session, state_path
from anamnema.judge_config import JudgeConfig
from anamnema.recall_hook import RecallDeployment
from anamnema.setup_config import SetupError


def stored(graph: Any, tmp_path: Path, messages: int = 3) -> str:
    owner = "ask-" + uuid.uuid4().hex[:12]
    graph.put(owner, (note(owner, "n1", passage_vector=NEAR, query_vector=NEAR, pieces=()),))
    path = state_path(tmp_path / "s", "s1")
    assert path is not None
    save_session(path, SessionState(messages=messages))
    return owner


def judge_file(tmp_path: Path) -> Path:
    path = tmp_path / "judge.json"
    path.write_text(
        JudgeConfig(
            executable=Path(sys.executable), cwd=tmp_path, model="fixture"
        ).model_dump_json(),
        encoding="utf-8",
    )
    return path


class Stack:
    """A stack that holds whatever it is given and asks for it to be read."""

    def __init__(self) -> None:
        self.delivered: list[tuple[str, str]] = []

    def deliver(self, session: str, identity: str) -> dict[str, Any]:
        self.delivered.append((session, identity))
        return {"required_read": ["page 1"]}


def hold(monkeypatch: pytest.MonkeyPatch, stack: Any, held: list[Any]) -> None:
    monkeypatch.setattr(brief_ask_cli, "stack_of", lambda _args: (stack, None))
    monkeypatch.setattr(brief_ask_cli, "held_briefings", lambda *_a: held)


def test_a_deployment_of_another_assistant_or_without_state_is_refused(
    graph: Any, tmp_path: Path
) -> None:
    owner = stored(graph, tmp_path)
    foreign = _ask(tmp_path, owner, instance=owner + "-other")
    near_encoder = Encoder(NEAR)
    with pytest.raises(SetupError, match="instance's recall deployment with its state_dir"):
        brief_ask_cli.run_brief_ask(foreign, graph, near_encoder, None)
    stateless = _ask(tmp_path, owner)
    stateless.deployment.write_text(
        RecallDeployment(
            instance=owner, cwd=tmp_path, config=tmp_path / "setup.json"
        ).model_dump_json(),
        encoding="utf-8",
    )
    near_encoder = Encoder(NEAR)
    with pytest.raises(SetupError, match="instance's recall deployment with its state_dir"):
        brief_ask_cli.run_brief_ask(stateless, graph, near_encoder, None)


def test_a_session_that_is_not_a_plain_token_is_refused(graph: Any, tmp_path: Path) -> None:
    owner = stored(graph, tmp_path)
    escaping_ask = _ask(tmp_path, owner, session="../escape")
    near_encoder = Encoder(NEAR)
    with pytest.raises(SetupError, match="not a plain token"):
        brief_ask_cli.run_brief_ask(escaping_ask, graph, near_encoder, None)


def test_the_stack_belongs_to_the_assistant_of_the_continuity_deployment(tmp_path: Path) -> None:
    identity = tmp_path / "identity.txt"
    identity.write_text("Synthetic identity.", encoding="utf-8")
    continuity = tmp_path / "continuity.json"
    continuity.write_text(
        ContinuityConfig(
            instance="aurum", state_root=tmp_path / "continuity", identity_files=(identity,)
        ).model_dump_json(),
        encoding="utf-8",
    )
    args = argparse.Namespace(
        instance="someone-else",
        continuity_config=continuity,
        continuity_policy=None,
        briefing_root=tmp_path / "briefings",
        briefing_files_config=None,
        briefing_config=None,
        stack_root=tmp_path / "stacks",
        stack_config=None,
    )
    with pytest.raises(SetupError, match="briefing assistant differs"):
        brief_ask_cli.stack_of(args)
    args.instance = "aurum"
    stack, files = brief_ask_cli.stack_of(args)
    assert isinstance(stack, BriefStack)
    assert isinstance(files, BriefFiles)
    assert brief_ask_cli.held_briefings(stack, files, "aurum", "s1") == []


def test_a_briefing_needs_a_judge_that_can_be_read(
    graph: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner = stored(graph, tmp_path)
    hold(monkeypatch, Stack(), [])
    plain_ask = _ask(tmp_path, owner)
    near_encoder = Encoder(NEAR)
    with pytest.raises(SetupError, match="needs --judge-config"):
        brief_ask_cli.run_brief_ask(plain_ask, graph, near_encoder, None)
    garbled = tmp_path / "garbled.json"
    garbled.write_text("{not a judge", encoding="utf-8")
    args = _ask(tmp_path, owner, judge_config=garbled)
    near_encoder = Encoder(NEAR)
    with pytest.raises(SetupError, match="judge configuration cannot be read or validated"):
        brief_ask_cli.run_brief_ask(args, graph, near_encoder, None)


@pytest.mark.parametrize("refocus", [False, True])
def test_a_held_briefing_that_does_not_cover_the_subject_is_built_and_delivered(
    graph: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refocus: bool
) -> None:
    owner = stored(graph, tmp_path)
    built: list[tuple[str, tuple[str, ...], str]] = []

    class Builder:
        def __init__(self, *_args: Any) -> None:
            pass

        def build(self, _instance: str, subject: str, selectors: Any, parent: str) -> Any:
            built.append((subject, tuple(s.key for s in selectors), parent))
            return {"briefing": "b2", "status": "ready", "metadata": {"cited": ["n1"]}}

    stack = Stack()
    unrelated = _held(cited=("z",), pages=(), judged=())
    covering = _held(name="b0", cited=("n1",), pages=(), judged=())
    hold(monkeypatch, stack, [covering if refocus else unrelated])
    monkeypatch.setattr(brief_ask_cli, "BriefBuilder", Builder)
    args = _ask(tmp_path, owner, judge_config=judge_file(tmp_path), refocus=refocus)
    answer = brief_ask_cli.run_brief_ask(args, graph, Encoder(NEAR), None)
    assert built == [("retention", ("note:n1",), "")]
    assert stack.delivered == [("s1", "b2")]
    assert answer["status"] == "ready"
    assert answer["required_read"] == ["page 1"]
    assert "is ready and held: read it now" in answer["line"]
    state = state_path(tmp_path / "s", "s1")
    assert state is not None
    rows = [json.loads(line) for line in delivery_path(state).read_text("utf-8").splitlines()]
    assert [(r["channel"], r["notes"], r["briefing"]) for r in rows] == [
        (BRIEFING_CHANNEL, ["n1"], "b2")
    ]
