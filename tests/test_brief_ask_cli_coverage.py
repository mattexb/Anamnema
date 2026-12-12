"""brief-ask: the deployment it needs, the stack it opens, and a briefing built and delivered."""

import argparse
import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from test_graph import note
from test_subjects import NEAR, _ask, _held, serve_ask

from anamnema import brief_ask_cli
from anamnema.briefing_files import BriefFiles
from anamnema.briefing_stack import BriefStack
from anamnema.continuity_config import ContinuityConfig
from anamnema.delivery_log import BRIEFING_CHANNEL, delivery_path
from anamnema.hook_session import SessionState, save_session, state_path
from anamnema.recall_hook import RecallDeployment
from anamnema.setup_config import SetupError


def stored(graph: Any, tmp_path: Path, messages: int = 3) -> str:
    owner = "ask-" + uuid.uuid4().hex[:12]
    graph.put(owner, (note(owner, "n1", passage_vector=NEAR, query_vector=NEAR, pieces=()),))
    path = state_path(tmp_path / "s", "s1")
    assert path is not None
    save_session(path, SessionState(messages=messages))
    return owner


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
    graph: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner = stored(graph, tmp_path)
    bodies = serve_ask(monkeypatch, graph, owner, NEAR)
    foreign = _ask(tmp_path, owner, instance=owner + "-other")
    with pytest.raises(SetupError, match="instance's recall deployment with its state_dir"):
        brief_ask_cli.run_brief_ask(foreign, None)
    stateless = _ask(tmp_path, owner)
    stateless.deployment.write_text(
        RecallDeployment(
            instance=owner, cwd=tmp_path, config=tmp_path / "setup.json"
        ).model_dump_json(),
        encoding="utf-8",
    )
    with pytest.raises(SetupError, match="instance's recall deployment with its state_dir"):
        brief_ask_cli.run_brief_ask(stateless, None)
    assert bodies == []  # refused before anything was asked of the service


def test_a_session_that_is_not_a_plain_token_is_refused(
    graph: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner = stored(graph, tmp_path)
    serve_ask(monkeypatch, graph, owner, NEAR)
    escaping_ask = _ask(tmp_path, owner, session="../escape")
    with pytest.raises(SetupError, match="not a plain token"):
        brief_ask_cli.run_brief_ask(escaping_ask, None)


def test_the_stack_belongs_to_the_assistant_of_the_continuity_deployment(tmp_path: Path) -> None:
    identity = tmp_path / "identity.txt"
    identity.write_text("Synthetic identity.", encoding="utf-8")
    continuity = tmp_path / "continuity.json"
    continuity.write_text(
        ContinuityConfig(
            instance="aura", state_root=tmp_path / "continuity", identity_files=(identity,)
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
    args.instance = "aura"
    stack, files = brief_ask_cli.stack_of(args)
    assert isinstance(stack, BriefStack)
    assert isinstance(files, BriefFiles)
    assert brief_ask_cli.held_briefings(stack, files, "aura", "s1") == []


@pytest.mark.parametrize("refocus", [False, True])
def test_a_held_briefing_that_does_not_cover_the_subject_is_built_and_delivered(
    graph: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refocus: bool
) -> None:
    owner = stored(graph, tmp_path)
    composed = {"briefing": "b2", "status": "ready", "metadata": {"cited": ["n1"]}}
    bodies = serve_ask(monkeypatch, graph, owner, NEAR, composed)
    stack = Stack()
    unrelated = _held(cited=("z",), pages=(), judged=())
    covering = _held(name="b0", cited=("n1",), pages=(), judged=())
    hold(monkeypatch, stack, [covering if refocus else unrelated])
    args = _ask(tmp_path, owner, refocus=refocus)
    answer = brief_ask_cli.run_brief_ask(args, None)
    assert [(b["subject"], b["selectors"], b["parent"]) for b in bodies] == [
        ("retention", ["note:n1"], "")
    ]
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
