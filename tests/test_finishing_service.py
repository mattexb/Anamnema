"""The finishing chain's own commands, run as processes against ``anamnema serve``: the service
runs on the model it was started with, and no stage is refused for a client model file."""

import json
import sys
from pathlib import Path
from typing import Any

from test_entity_link_cli_coverage import link_options
from test_memory_workflow import memory_workflow as memory_workflow

from anamnema.finishing import FinishingConfig, FinishingPass, run_command

__all__ = ["memory_workflow"]

REFUSED = "cannot travel"


def finishing(options: list[str], tmp_path: Path, **changes: Any) -> FinishingConfig:
    """The chain as an installer writes it: the installed command and the shared options."""
    owner = options[options.index("--instance") + 1]
    common = [value for value in options if value not in ("--instance", owner)]
    values: dict[str, Any] = {
        "instance": owner,
        "executable": Path(sys.executable).with_name("anamnema"),
        "state_directory": tmp_path / "finishing",
        "common": tuple(common),
        "link_limit": 50,
        "naming_rounds": 1,
        "max_cards": 5,
        "lesson_batch": 40,
        "stage_deadline_seconds": 120.0,
        "max_output_bytes": 1048576,
        "history": 3,
        "placement_deadline_hours": None,
    }
    return FinishingConfig(**{**values, **changes})


def test_the_chain_links_on_the_service_model_with_no_stage_refused(
    memory_workflow: Any, model_service: Any, tmp_path: Path
) -> None:
    serve_args = ("--entity-links-model-file", str(model_service.model_file))
    _, options = link_options(memory_workflow, model_service, tmp_path, serve_args)
    old = {name: model_service.model_file for name in ("model_file", "lesson_model_file")}
    config = finishing(options, tmp_path, **old)
    graph = memory_workflow[2].store
    record = FinishingPass(config, graph).run()
    links = record["stages"][0]
    assert links["stage"] == "links" and links["exit"] == 0
    assert links["summary"]["status"] == "complete" and links["summary"]["written"] == 1
    # The service opened the model it was started with; the client named none.
    assert ("GET", "/props") in [(method, path) for method, path, _ in model_service.requests]
    # Every failed stage's private diagnostic, from the one saved run: none was refused.
    (run,) = (config.state_directory / "runs").glob("*.json")
    stages = json.loads(run.read_text(encoding="utf-8"))["stages"]
    assert not any(REFUSED in str(stage.get("diagnostic", "")) for stage in stages)


def test_a_client_model_file_is_still_refused_before_anything_is_sent(
    memory_workflow: Any, model_service: Any, tmp_path: Path
) -> None:
    _, options = link_options(memory_workflow, model_service, tmp_path)
    config = finishing(options, tmp_path)
    command = [
        str(config.executable),
        "link-entities",
        *options,
        "--model-file",
        str(model_service.model_file),
        "--apply",
    ]
    result = run_command(command, config.stage_deadline_seconds, config.max_output_bytes)
    assert result["exit"] == 2
    assert REFUSED in result["_stderr"].decode("utf-8")
    assert not model_service.calls
