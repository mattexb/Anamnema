"""The turn command's refusals, and a note delivered twice in one message shown once."""

import argparse
import uuid
from pathlib import Path
from typing import Any

import pytest
from service_fixtures import remote
from test_graph import note

from anamnema.delivery_log import ACTION_CHANNEL, PROMPT_CHANNEL, record_delivery
from anamnema.fit_cli import run_fit
from anamnema.recall_hook import RecallDeployment
from anamnema.setup_config import SetupError


def _args(tmp_path: Path, owner: str, *, state_dir: Path | None, back: int = 0) -> Any:
    deployment = tmp_path / "recall.json"
    deployment.write_text(
        RecallDeployment(
            instance=owner, cwd=tmp_path, config=tmp_path / "setup.json", state_dir=state_dir
        ).model_dump_json(),
        encoding="utf-8",
    )
    return argparse.Namespace(
        command="turn", instance=owner, session="s1", deployment=deployment, back=back
    )


def run_turn(args: argparse.Namespace, graph: Any) -> dict[str, Any]:
    """``anamnema turn`` as the command line runs it: the note texts come through the service."""
    return remote(graph, args)


def test_a_deployment_without_a_state_folder_cannot_show_a_turn(graph: Any, tmp_path: Path) -> None:
    no_state_args = _args(tmp_path, "owner", state_dir=None)
    with pytest.raises(SetupError, match="needs the recall deployment's state_dir"):
        run_turn(no_state_args, graph)


def test_a_session_without_a_delivery_log_is_refused(graph: Any, tmp_path: Path) -> None:
    state = tmp_path / "state"
    state.mkdir()
    no_log_args = _args(tmp_path, "owner", state_dir=state)
    with pytest.raises(SetupError, match="session s1 has no delivery log"):
        run_turn(no_log_args, graph)


def test_asking_further_back_than_the_log_reaches_is_refused(graph: Any, tmp_path: Path) -> None:
    state = tmp_path / "state"
    state.mkdir()
    record_delivery(state / "s1.recall.json", PROMPT_CHANNEL, (1, 0), ["a"])
    far_back_args = _args(tmp_path, "owner", state_dir=state, back=5)
    with pytest.raises(SetupError, match="no message 5 back from the newest"):
        run_turn(far_back_args, graph)


def test_a_note_delivered_by_two_roads_is_looked_up_once(graph: Any, tmp_path: Path) -> None:
    owner = "turncov-" + uuid.uuid4().hex[:12]
    graph.put(owner, (note(owner, "a", text="The rack is in room four."),))
    state = tmp_path / "state"
    state.mkdir()
    path = state / "s1.recall.json"
    record_delivery(path, PROMPT_CHANNEL, (1, 0), ["a"])
    record_delivery(path, ACTION_CHANNEL, (1, 0), ["a"])
    shown = run_turn(_args(tmp_path, owner, state_dir=state), graph)
    assert [d["road"] for d in shown["deliveries"]] == ["prompt", "action"]
    assert all(
        d["brought"] == [{"id": "a", "text": "The rack is in room four."}]
        for d in shown["deliveries"]
    )


def test_a_fit_verdict_needs_a_reason_and_a_check_id(graph: Any) -> None:
    for reason, check_id in (("  ", "fit-1"), ("not about this", " ")):
        args = argparse.Namespace(
            instance="owner",
            note="n1",
            subject="concept:write-code",
            reason=reason,
            check_id=check_id,
            by=None,
            restore=False,
        )
        with pytest.raises(SetupError, match="needs a reason and a check id"):
            run_fit(args, graph)
