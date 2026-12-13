"""Actual Neo4j selection: the chain runs each due stage's command and records every outcome."""

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest
from test_graph import note

from anamnema import cli
from anamnema.card_graph import CardGraph
from anamnema.card_policy import card_policy
from anamnema.finishing import (
    STDERR_KEY,
    FinishingConfig,
    FinishingPass,
    diagnostic,
    lesson_notes,
    run_command,
)
from anamnema.private_files import PrivateStateBusy
from anamnema.remote_cli import through_service
from anamnema.setup_config import SetupError


def _config(tmp_path: Path, owner: str, **changes: Any) -> FinishingConfig:
    values: dict[str, Any] = {
        "instance": owner,
        "executable": tmp_path / "anamnema",
        "state_directory": tmp_path / "finishing",
        "common": ("--config", str(tmp_path / "setup.json")),
        "link_limit": 50,
        "naming_rounds": 2,
        "max_cards": 10,
        "lesson_batch": 40,
        "stage_deadline_seconds": 30.0,
        "max_output_bytes": 65536,
        "history": 2,
    }
    return FinishingConfig(**{**values, **changes})


OLD_MODEL_FIELDS = ("model_file", "card_model_file", "lesson_model_file")


class Recorder:
    def __init__(self, fail: str = "") -> None:
        self.commands: list[list[str]] = []
        self.fail = fail

    def __call__(self, command: list[str], _deadline: float, _limit: int) -> dict[str, Any]:
        self.commands.append(command)
        failed = command[1] == self.fail
        return {"exit": 2 if failed else 0, "seconds": 0.0, "summary": {}}


@pytest.fixture
def owner(graph: Any) -> str:
    name = "finishing-" + uuid.uuid4().hex
    graph.put(name, (note(name, kind="failure"), note(name, "note-two", kind="fact")))
    cards = CardGraph(graph, card_policy())
    cards.create(name, "Andie", "person", "fixture person")
    cards.create(name, "Lonely", "person", "fixture person without notes")
    cards.link(name, "Andie", "note-two", "fixture link")
    return name


def test_due_stages_run_in_order_with_their_selected_inputs(
    graph: Any, owner: str, tmp_path: Path
) -> None:
    recorder = Recorder()
    record = FinishingPass(_config(tmp_path, owner), graph, recorder).run()
    verbs = [command[1] for command in recorder.commands]
    assert verbs == [
        "link-entities",
        "build-cards",
        "name-notes",
        "name-notes",
        "link-concepts",
        "build-lessons",
    ]
    cards = recorder.commands[1]
    assert cards[cards.index("--entity") + 1] == "Andie"
    lessons = recorder.commands[-1]
    assert lessons.count("--note") == 1
    assert lessons[lessons.index("--note") + 1] == "note-one"
    assert all(command[2:4] == ["--instance", owner] for command in recorder.commands)
    assert record["failed"] == []
    assert lesson_notes(graph, owner, ("failure",), 10) == ["note-one"]


def test_every_stage_command_goes_to_the_service_without_a_local_model(
    graph: Any, owner: str, tmp_path: Path
) -> None:
    """The service runs each job on its own models: the parsed command of every stage is one the
    service takes, and a configuration still naming the old model files is accepted and passes
    them to no stage."""
    old = {name: tmp_path / "notes.gguf" for name in OLD_MODEL_FIELDS}
    recorder = Recorder()
    FinishingPass(_config(tmp_path, owner, **old), graph, recorder).run()
    assert len(recorder.commands) == 6
    for command in recorder.commands:
        args = cli._parser().parse_args(command[1:])
        assert through_service(args), command[1]
        assert not any(getattr(args, field, None) for field in OLD_MODEL_FIELDS)


def test_older_model_file_paths_must_still_be_absolute(owner: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="absolute"):
        _config(tmp_path, owner, lesson_model_file=Path("lessons.gguf"))


def test_a_capture_asks_only_for_its_own_pending_advice_notes(graph: Any, owner: str) -> None:
    """The capture worker's lesson step takes the capture's notes, never older pending ones."""
    graph.put(owner, (note(owner, "note-three", kind="failure"),))
    assert lesson_notes(graph, owner, ("failure",), 10, ["note-three"]) == ["note-three"]
    assert lesson_notes(graph, owner, ("failure",), 10, ["note-two"]) == []
    assert lesson_notes(graph, owner, ("failure",), 10, []) == []
    assert lesson_notes(graph, owner, ("failure",), 10) == ["note-one", "note-three"]


def test_a_failed_stage_is_recorded_and_the_independent_stages_still_run(
    graph: Any, owner: str, tmp_path: Path
) -> None:
    recorder = Recorder(fail="link-entities")
    record = FinishingPass(_config(tmp_path, owner), graph, recorder).run()
    assert record["failed"] == ["links"]


@pytest.mark.parametrize(
    "summary",
    [
        {"calls": [{"error": "TimeoutError"}]},
        {"calls": [{"error": ""}]},
        {"status": "partial"},
        {"failed": ["batch-1"]},
        {"error": "timeout"},
    ],
)
def test_a_zero_exit_with_failed_work_fails_the_saved_finishing_run(
    graph: Any, owner: str, tmp_path: Path, summary: dict[str, Any]
) -> None:
    recorder = Recorder()

    def runner(command: list[str], deadline: float, limit: int) -> dict[str, Any]:
        result = recorder(command, deadline, limit)
        if command[1] == "link-concepts":
            result["summary"] = summary
        return result

    config = _config(tmp_path, owner)
    record = FinishingPass(config, graph, runner).run()
    assert record["failed"] == ["concept-links"]
    assert recorder.commands[-1][1] == "build-lessons"
    (run,) = (config.state_directory / "runs").glob("*.json")
    assert json.loads(run.read_text(encoding="utf-8"))["failed"] == ["concept-links"]
    assert [c[1] for c in recorder.commands][1:] == [
        "build-cards",
        "name-notes",
        "name-notes",
        "link-concepts",
        "build-lessons",
    ]


def test_naming_stops_at_its_first_failure_and_runs_are_pruned_to_history(
    graph: Any, owner: str, tmp_path: Path
) -> None:
    config = _config(tmp_path, owner)
    for _ in range(3):
        FinishingPass(config, graph, Recorder(fail="name-notes")).run()
    runs = sorted((config.state_directory / "runs").glob("*.json"))
    assert len(runs) == 2
    assert '"naming"' in runs[-1].read_text(encoding="utf-8")


def test_one_chain_at_a_time(graph: Any, owner: str, tmp_path: Path) -> None:
    config = _config(tmp_path, owner)
    finishing = FinishingPass(config, graph, Recorder())
    config.state_directory.mkdir(mode=0o700)
    with finishing.files.locked(config.state_directory / ".nightly.lock"):
        with pytest.raises(PrivateStateBusy):
            finishing.run()


def test_the_real_runner_bounds_time_and_output(tmp_path: Path) -> None:
    ok = run_command([sys.executable, "-c", "print('{\"done\": 1}')"], 10.0, 1000)
    assert ok["exit"] == 0
    assert ok["summary"] == {"done": 1}
    slow = run_command([sys.executable, "-c", "import time; time.sleep(30)"], 0.3, 1000)
    assert slow["exit"] is None
    assert "timed out" in slow["error"]
    assert slow["seconds"] < 5
    # The bound holds while reading: an endless writer is cut off, never buffered whole.
    loud = run_command([sys.executable, "-c", "while True: print('x' * 4096)"], 10.0, 100)
    assert loud["exit"] is None
    assert "output exceeds configured bound" in loud["error"]
    noisy = run_command(
        [sys.executable, "-c", "import sys; sys.stderr.write('e' * 5000)"], 10.0, 100
    )
    assert "output exceeds configured bound" in noisy["error"]
    prose = run_command([sys.executable, "-c", "print('hello')"], 10.0, 100)
    assert prose["error"] == "output is not JSON"


def test_a_changed_held_briefing_is_rebuilt_and_recorded_as_its_replacement(
    graph: Any, owner: str, tmp_path: Path
) -> None:
    from anamnema.briefing_refresh import load_replacements
    from anamnema.finishing import FinishingBriefings

    stacks = tmp_path / "stacks"
    folder = stacks / "session-digest"
    folder.mkdir(parents=True, mode=0o700)
    stacks.chmod(0o700)
    held = {"k1": {"briefing": "old-bundle", "page": 1, "content_bytes": 10, "dropped": False}}
    state = folder / "stack.json"
    state.write_text(
        json.dumps({"instance": owner, "session": "s1", "held": held}),
        encoding="utf-8",
    )
    state.chmod(0o600)
    briefings = FinishingBriefings(
        briefing_root=tmp_path / "bundles",
        stack_root=stacks,
        judge_config=tmp_path / "judge.json",
        service_config=tmp_path / "service.json",
        max_rebuilds=5,
    )
    config = _config(tmp_path, owner, briefings=briefings)

    def runner(command: list[str], _deadline: float, _limit: int) -> dict[str, Any]:
        if command[1] == "brief":
            assert command[command.index("--rebuild") + 1] == "old-bundle"
            summary = {"briefing": "new-bundle", "status": "ready", "unchanged": False}
            return {"exit": 0, "seconds": 0.0, "summary": summary}
        return {"exit": 0, "seconds": 0.0, "summary": {}}

    record = FinishingPass(config, graph, runner).run()
    assert record["stages"][-1]["stage"] == "briefing:old-bundle"
    replacements = load_replacements(config.state_directory, owner, 4096)
    assert replacements.current("old-bundle") == "new-bundle"


def _cli_parser(monkeypatch: pytest.MonkeyPatch) -> argparse.ArgumentParser:
    """The command surface main() builds, taken from its own parse call."""
    built: list[argparse.ArgumentParser] = []

    class Taken(Exception):
        pass

    def take(self: argparse.ArgumentParser, *_args: Any, **_more: Any) -> argparse.Namespace:
        built.append(self)
        raise Taken

    with monkeypatch.context() as patch:
        patch.setattr(argparse.ArgumentParser, "parse_args", take)
        with pytest.raises(Taken):
            cli.main([])
    return built[0]


def test_execution_and_search_profiles_reach_only_the_commands_that_take_them(
    graph: Any, owner: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anamnema.finishing import FinishingBriefings

    stacks = tmp_path / "stacks"
    folder = stacks / "session-digest"
    folder.mkdir(parents=True, mode=0o700)
    stacks.chmod(0o700)
    held = {"k1": {"briefing": "old-bundle", "page": 1, "content_bytes": 10, "dropped": False}}
    state = folder / "stack.json"
    state.write_text(
        json.dumps({"instance": owner, "session": "s1", "held": held}), encoding="utf-8"
    )
    state.chmod(0o600)
    briefings = FinishingBriefings(
        briefing_root=tmp_path / "bundles",
        stack_root=stacks,
        judge_config=tmp_path / "judge.json",
        service_config=tmp_path / "service.json",
        max_rebuilds=5,
    )
    extraction, search = tmp_path / "execution.json", tmp_path / "search.json"
    config = _config(
        tmp_path,
        owner,
        extraction_config=extraction,
        search_config=search,
        briefings=briefings,
    )
    recorder = Recorder()
    FinishingPass(config, graph, recorder).run()
    parser = _cli_parser(monkeypatch)
    verbs = {command[1] for command in recorder.commands}
    assert verbs == {
        "link-entities",
        "build-cards",
        "name-notes",
        "link-concepts",
        "build-lessons",
        "brief",
    }
    for command in recorder.commands:
        verb = command[1]
        assert ("--extraction-config" in command) == (verb != "brief"), verb
        assert ("--search-config" in command) == (verb != "link-entities"), verb
        # Every option the chain passes is one the real subcommand parser declares.
        parsed = parser.parse_args(command[1:])
        if verb != "brief":
            assert parsed.extraction_config == extraction, verb


def test_without_the_profiles_no_option_is_added(graph: Any, owner: str, tmp_path: Path) -> None:
    recorder = Recorder()
    FinishingPass(_config(tmp_path, owner), graph, recorder).run()
    assert "build-cards" in {command[1] for command in recorder.commands}
    for command in recorder.commands:
        assert "--extraction-config" not in command
        assert "--search-config" not in command


def test_relative_profile_paths_are_refused(owner: str, tmp_path: Path) -> None:
    relative_profile = Path("execution.json")
    with pytest.raises(ValueError, match="absolute"):
        _config(tmp_path, owner, extraction_config=relative_profile)


def test_the_real_runner_hands_stderr_only_for_a_failed_stage() -> None:
    failed = run_command(
        [sys.executable, "-c", "import sys; sys.stderr.write('why'); sys.exit(2)"], 10.0, 1000
    )
    assert failed["exit"] == 2
    assert failed[STDERR_KEY] == b"why"
    quiet = run_command(
        [sys.executable, "-c", "import sys; sys.stderr.write('note'); print('{}')"], 10.0, 1000
    )
    assert quiet["exit"] == 0
    assert STDERR_KEY not in quiet


def test_a_structured_error_is_kept_cut_to_the_tail() -> None:
    reason = json.dumps({"error": "lesson answer names an unknown lesson label"}).encode()
    assert diagnostic(reason, 4096) == {"error": "lesson answer names an unknown lesson label"}
    assert diagnostic(reason, 6) == {"error": "lesson"}
    assert diagnostic(b"x" * 10 + b"Traceback: end", 8) == {"stderr_tail": "ack: end"}
    assert diagnostic(b'{"error": 3}', 50) == {"stderr_tail": '{"error": 3}'}


class Failing(Recorder):
    """Lessons fail with the CLI's SetupError JSON on stderr, as the guest run did."""

    def __call__(self, command: list[str], deadline: float, limit: int) -> dict[str, Any]:
        result = super().__call__(command, deadline, limit)
        if command[1] == "build-lessons":
            reason = json.dumps({"error": "lesson answer names an unknown lesson label"})
            result.update(exit=2, **{STDERR_KEY: reason.encode()})
        return result


def test_a_failed_stage_reason_stays_in_the_private_run_file(
    graph: Any, owner: str, tmp_path: Path
) -> None:
    config = _config(tmp_path, owner)
    record = FinishingPass(config, graph, Failing()).run()
    lessons = record["stages"][-1]
    assert record["failed"] == ["lessons"]
    assert lessons["diagnostic_kept"] is True
    assert "diagnostic" not in lessons
    assert "unknown lesson label" not in json.dumps(record)
    (run,) = (config.state_directory / "runs").glob("*.json")
    assert run.stat().st_mode & 0o777 == 0o600
    kept = json.loads(run.read_text(encoding="utf-8"))["stages"]
    assert kept[-1]["diagnostic"] == {"error": "lesson answer names an unknown lesson label"}
    assert all(STDERR_KEY not in stage for stage in kept)


def test_the_tail_is_bounded_by_the_output_bound_and_defaults_for_old_configs(
    owner: str, tmp_path: Path
) -> None:
    assert _config(tmp_path, owner).diagnostic_tail_bytes == 4096
    with pytest.raises(ValueError, match="diagnostic_tail_bytes"):
        _config(tmp_path, owner, max_output_bytes=100, diagnostic_tail_bytes=101)


def test_an_advice_note_past_the_placement_deadline_fails_the_run(
    graph: Any, owner: str, tmp_path: Path
) -> None:
    """an unplaced advice note is a fault, never silent."""
    default = FinishingPass(_config(tmp_path, owner), graph, Recorder()).run()
    assert default["placement"]["deadline_hours"] == 24.0
    assert default["failed"] == []
    off = _config(tmp_path, owner, placement_deadline_hours=None)
    unchecked = FinishingPass(off, graph, Recorder()).run()
    assert unchecked["placement"] == {"checked": False}
    assert unchecked["failed"] == []
    config = _config(tmp_path, owner, placement_deadline_hours=0.0001)
    record = FinishingPass(config, graph, Recorder()).run()
    assert record["placement"]["notes"] == ["note-one"]
    assert record["failed"] == ["placement"]
    patient = _config(tmp_path, owner, placement_deadline_hours=24.0)
    assert FinishingPass(patient, graph, Recorder()).run()["placement"]["overdue"] == 0


def test_a_placement_check_that_cannot_run_keeps_the_record_and_fails_the_run(
    graph: Any, owner: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A store read failing in the check never loses the night's record."""
    from anamnema import finishing as module

    def unreadable(*_args: Any) -> list[str]:
        raise SetupError("graph read failed (ServiceUnavailable)")

    monkeypatch.setattr(module, "overdue_unplaced", unreadable)
    config = _config(tmp_path, owner)
    record = FinishingPass(config, graph, Recorder()).run()
    assert record["placement"] == {
        "checked": False,
        "error": "graph read failed (ServiceUnavailable)",
    }
    assert record["failed"] == ["placement"]
    assert len(record["stages"]) == 6
    kept = sorted((config.state_directory / "runs").glob("*.json"))
    assert kept
    assert "ServiceUnavailable" in kept[-1].read_text(encoding="utf-8")
