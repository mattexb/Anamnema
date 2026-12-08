"""The memory command line in this process: previews, refusals and each command's own route."""

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from search_fixtures import SearchHTTP
from test_memory_workflow import _cli_options
from test_memory_workflow import memory_workflow as memory_workflow
from test_search_services import onnx_ranker as onnx_ranker

from anamnema.cli import main
from anamnema.image_policy import image_policy
from anamnema.merge_policy import merge_policy
from anamnema.onnx_ranker import load_onnx
from anamnema.recall_hook import RecallDeployment
from anamnema.service_config import Access, load_service
from anamnema.setup_config import load_config


def run(arguments: list[str], capsys: Any) -> tuple[int, dict[str, Any], str]:
    code = main(arguments)
    captured = capsys.readouterr()
    return code, json.loads(captured.out) if captured.out.strip() else {}, captured.err


def workflow_options(workflow: Any, tmp_path: Path) -> list[str]:
    instance, _, engine, server, _, _, _, archive = workflow
    return _cli_options(instance, engine, server, archive, tmp_path)


def without_instance(options: list[str]) -> list[str]:
    at = options.index("--instance")
    return [*options[:at], *options[at + 2 :]]


def option_path(options: list[str], name: str) -> Path:
    return Path(options[options.index(f"--{name}") + 1])


def recall_deployment(tmp_path: Path, instance: str, **changes: Any) -> Path:
    deployment = RecallDeployment(
        instance=instance,
        cwd=tmp_path,
        config=tmp_path / "setup.json",
        state_dir=tmp_path / "state",
        **changes,
    )
    path = tmp_path / "recall.json"
    path.write_text(deployment.model_dump_json(), encoding="utf-8")
    return path


def test_naming_cannot_be_applied_without_its_model(tmp_path: Path, capsys: Any) -> None:
    code, _, error = run(["name-notes", "--instance", "fixture", "--pending", "--apply"], capsys)
    assert code == 2
    assert "naming apply requires --model-file" in error


def test_a_store_preview_counts_the_closed_stretches_without_infrastructure(
    tmp_path: Path, capsys: Any
) -> None:
    source = tmp_path / "source.jsonl"
    source.write_text(
        json.dumps({"type": "user", "timestamp": "2026-01-01T10:00:00Z", "message": "A decision."})
        + "\n",
        encoding="utf-8",
    )
    args = ["store", "--instance", "fixture", "--file", str(source), "--session", "s1"]
    args += ["--run", "fixture-run"]
    code, shown, _ = run([*args, "--closed"], capsys)
    assert code == 0
    assert shown["closed_stretches"] == 1
    assert shown["graph_written"] is False
    code, shown, _ = run(args, capsys)
    assert code == 0
    assert shown["closed_stretches"] == 0
    assert shown["run"] == "fixture-run"


def test_a_store_with_no_closed_stretch_stores_nothing(
    memory_workflow: Any, tmp_path: Path, capsys: Any
) -> None:
    _, original, *_ = memory_workflow
    options = workflow_options(memory_workflow, tmp_path)
    source = tmp_path / "open.jsonl"
    source.write_text(json.dumps(original.source) + "\n", encoding="utf-8")
    args = ["store", "--file", str(source), "--session", "session-one", "--run", "fixture-run"]
    code, _, error = run([*args, "--apply", *options], capsys)
    assert code == 2
    assert "no closed stretches to store" in error


def test_a_web_store_of_an_empty_folder_runs_and_a_merge_without_a_model_is_refused(
    memory_workflow: Any, tmp_path: Path, capsys: Any
) -> None:
    options = workflow_options(memory_workflow, tmp_path)
    facts = tmp_path / "facts"
    facts.mkdir()
    code, shown, error = run(["web-store", "--facts-dir", str(facts), *options], capsys)
    assert code == 0, error
    assert shown
    merging = tmp_path / "merge.json"
    data = json.loads(merge_policy().model_dump_json())
    merging.write_text(json.dumps({**data, "enabled": True}), encoding="utf-8")
    args = ["web-store", "--facts-dir", str(facts), "--merge-config", str(merging)]
    code, _, error = run([*args, *options], capsys)
    assert code == 2
    assert "enabled repeat merge requires --merge-model-file" in error


def test_the_boot_identity_and_the_concept_review_are_commands_of_their_own(
    memory_workflow: Any, tmp_path: Path, capsys: Any
) -> None:
    options = workflow_options(memory_workflow, tmp_path)
    boot = tmp_path / "boot.md"
    code, shown, error = run(["identity", "export", "--file", str(boot), *options], capsys)
    assert code == 0, error
    assert shown["file"] == str(boot)
    assert shown["change"] is None
    code, shown, error = run(["concept", "--status", *options], capsys)
    assert code == 0, error
    assert isinstance(shown, dict)


def test_lesson_commands_refuse_what_cannot_be_applied(
    memory_workflow: Any, tmp_path: Path, capsys: Any
) -> None:
    options = workflow_options(memory_workflow, tmp_path)
    rules = tmp_path / "rules.json"
    rules.write_text("[]", encoding="utf-8")
    args = ["lesson-rules", "--lesson", "lesson-gone", "--rules-file", str(rules), *options]
    code, _, error = run(args, capsys)
    assert code == 2
    assert "no owned valid lesson" in error
    routes = tmp_path / "absent-routes.json"
    args = ["reword-lesson", "--lesson", "lesson-gone", "--routes-file", str(routes)]
    code, _, error = run([*args, "--reason", "Better words", *options], capsys)
    assert code == 2
    assert "routes file is invalid" in error
    for command in (["retire-lesson"], ["settle-lesson", "--statement", "Reworded."]):
        args = [*command, "--lesson", "lesson-gone", "--reason", "the rule changed"]
        code, _, error = run([*args, *options], capsys)
        assert code == 2, error
    code, shown, error = run(["lessons-stopped", *options], capsys)
    assert code == 0, error
    assert shown == {"voted": 0, "stopped": 0, "lessons": []}, error
    code, _, error = run(["merge-lessons", "--dry-run", *options], capsys)
    assert code == 2
    assert "merge-lessons needs --lesson-model-file" in error


def test_a_subject_request_and_the_turn_need_the_deployments_state(
    memory_workflow: Any, tmp_path: Path, capsys: Any
) -> None:
    instance = memory_workflow[0]
    options = workflow_options(memory_workflow, tmp_path)
    deployment = recall_deployment(tmp_path, instance)
    code, shown, error = run(
        ["subject-report", "--session", "s1", "--deployment", str(deployment), *options], capsys
    )
    assert code == 0, error
    assert shown["session"] == "s1", error
    code, _, error = run(
        ["turn", "--session", "s1", "--deployment", str(deployment), *options], capsys
    )
    assert code == 2
    assert "has no delivery log" in error
    args = ["brief-ask", "--subject", "retention", "--session", "s1"]
    held = ["--briefing-root", str(tmp_path / "bundles"), "--stack-root", str(tmp_path / "stack")]
    held += ["--continuity-config", str(tmp_path / "continuity.json")]
    code, _, error = run([*args, "--deployment", str(deployment), *held, *options], capsys)
    assert code in (0, 2), error


def test_the_loop_check_writes_a_record_for_a_day(
    memory_workflow: Any, tmp_path: Path, capsys: Any
) -> None:
    instance = memory_workflow[0]
    options = workflow_options(memory_workflow, tmp_path)
    deployment = recall_deployment(tmp_path, instance)
    reports = tmp_path / "reports"
    args = ["loop-check", "--deployment", str(deployment), "--reports", str(reports)]
    code, shown, error = run([*args, "--day", "2026-11-28", *options], capsys)
    assert code == 0, error
    assert Path(shown["written_to"]).parent == reports


def test_a_note_can_be_rated_fitted_and_cleaned(
    memory_workflow: Any, tmp_path: Path, capsys: Any
) -> None:
    instance, _, engine, *_ = memory_workflow
    options = workflow_options(memory_workflow, tmp_path)
    store = engine.store
    note = store.read(
        f"MATCH (n:{store.settings.note_label} {{instance:$instance}}) RETURN n.note_id AS id",
        instance=instance,
    )[0]["id"]
    code, shown, error = run(["rating", "--note", note, "--history", *options], capsys)
    assert code == 0, error
    fit = ["fit", "--note", note, "--subject", "concept:write-code", "--check-id", "fit-cov"]
    code, _, error = run([*fit, "--reason", "Not about writing code", *options], capsys)
    assert code in (0, 2)
    code, shown, error = run(["clean", "--subject", f"note:{note}", *options], capsys)
    assert code == 0, error
    assert shown["applied"] is False, error
    # a project's decisions retired from the command line, dry run.
    retire = ["project", "--retire", "nowhere", "--reason", "deleted", *options]
    code, shown, error = run(retire, capsys)
    assert code == 0, error
    assert shown["decisions"] == 0 and shown["applied"] is False


def test_remembering_a_plain_fact_stores_it_without_a_lesson_step(
    memory_workflow: Any, tmp_path: Path, capsys: Any
) -> None:
    options = workflow_options(memory_workflow, tmp_path)
    code, shown, error = run(
        ["remember", "--kind", "fact", "--text", "The rack is in room four.", *options], capsys
    )
    assert code == 0, error
    assert shown.get("note")
    assert "lesson_step" not in shown


def test_a_search_names_its_facets_as_kind_value_pairs(
    memory_workflow: Any, tmp_path: Path, capsys: Any
) -> None:
    options = workflow_options(memory_workflow, tmp_path)
    code, _, error = run(["search", "retention", "--facet", "no-equals-sign", *options], capsys)
    assert code == 2
    assert "facet must be an explicit kind=value pair" in error
    code, shown, error = run(
        ["search", "retention", "--facet", "project=nothing", *options], capsys
    )
    assert code == 0, error
    assert "notes" in shown


def test_a_correction_file_that_is_missing_or_too_large_is_refused(
    memory_workflow: Any, tmp_path: Path, capsys: Any
) -> None:
    options = workflow_options(memory_workflow, tmp_path)
    code, _, error = run(["check", "--file", str(tmp_path / "absent.json"), *options], capsys)
    assert code == 2
    assert "correction file cannot be read/validated" in error
    big = tmp_path / "big.json"
    big.write_text(json.dumps({"id": "c" * 400}), encoding="utf-8")
    small = tmp_path / "service.json"
    data = json.loads(load_service().model_dump_json())
    small.write_text(json.dumps({**data, "max_request_bytes": 50}), encoding="utf-8")
    code, _, error = run(
        ["check", "--file", str(big), "--service-config", str(small), *options], capsys
    )
    assert code == 2
    assert "exceeds configured request bound" in error


def test_an_applied_check_keeps_its_turn_so_the_review_does_not_ask_again(
    memory_workflow: Any, tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The verdict hold: only an applied check is remembered."""
    from anamnema import review_pace
    from anamnema.memory_engine import MemoryEngine

    options = workflow_options(memory_workflow, tmp_path)
    correction = tmp_path / "check.json"
    body = {"id": "c1", "note": "n1", "outcome": "right", "reason": "the source says so"}
    body["against"] = ["r1"]
    correction.write_text(json.dumps(body), encoding="utf-8")
    state = tmp_path / "state"
    state.mkdir()
    for applied, expected in ((False, {}), (True, {"n1": 0})):
        monkeypatch.setattr(
            MemoryEngine,
            "check",
            lambda _self, _instance, check, applied=applied: {
                "check": check.id,
                "note": check.note,
                "applied": applied,
            },
        )
        arguments = ["check", "--file", str(correction), "--state-dir", str(state), *options]
        code, shown, error = run(arguments, capsys)
        assert code == 0, error
        assert shown["applied"] is applied
        assert review_pace.verdicts(state) == expected


def test_a_service_needs_access_entries_and_then_serves_with_a_token_per_instance(
    memory_workflow: Any, tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance = memory_workflow[0]
    options = workflow_options(memory_workflow, tmp_path)
    plain = without_instance(options)
    code, _, error = run(["serve", *plain], capsys)
    assert code == 2
    assert "service access needs explicit instance/keyring selectors" in error
    served: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "anamnema.memory_cli.uvicorn.run", lambda app, **kwargs: served.append(kwargs)
    )
    access = Access(instance=instance, entry="encoder/local", field="token")
    service = load_service().model_copy(update={"access": (access,)})
    path = tmp_path / "access.json"
    path.write_text(service.model_dump_json(), encoding="utf-8")
    serve = ["serve", "--service-config", str(path), *plain]
    code, shown, error = run(serve, capsys)
    assert code == 0, error
    assert shown == {"status": "success", "service": "memory-stopped"}
    assert served[0]["host"] == service.bind.host
    assert served[0]["port"] == service.bind.port


def test_a_search_with_the_reranker_enabled_asks_the_reranker_service(
    memory_workflow: Any, tmp_path: Path, capsys: Any
) -> None:
    instance, _, engine, server, _, _, _, archive = memory_workflow
    options = _cli_options(instance, engine, server, archive, tmp_path)
    keyring = option_path(options, "config")
    setup = json.loads(keyring.read_text(encoding="utf-8"))
    ranker = SearchHTTP()
    setup["services"]["reranker"]["port"] = ranker.server.server_address[1]
    script = Path(setup["keyring"]["executable"])
    text = script.read_text(encoding="utf-8")
    script.write_text(
        text.replace(
            "values={", "values={('reranker/local', 'token'): 'fixture-search-token', ", 1
        ),
        encoding="utf-8",
    )
    keyring.write_text(json.dumps(setup), encoding="utf-8")
    retrieval = option_path(options, "retrieval-config")
    data = json.loads(retrieval.read_text(encoding="utf-8"))
    retrieval.write_text(json.dumps({**data, "rerank_enabled": True}), encoding="utf-8")
    with ranker:
        code, shown, error = run(["search", "fourteen", *options], capsys)
    assert code == 0, error
    assert any(path == "/v1/rerank" for path, _ in ranker.calls)
    assert shown["notes"]


def test_the_reranker_service_starts_with_the_packaged_model(
    onnx_ranker: Any, tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    onnx_config = tmp_path / "onnx.json"
    onnx_config.write_text(
        load_onnx()
        .model_copy(update={"model_alias": "synthetic-onnx", "max_length": 8})
        .model_dump_json(),
        encoding="utf-8",
    )
    script = tmp_path / "fixture-keyring"
    script.write_text(f"#!{sys.executable}\nimport sys\nsys.stdout.write('fixture-token')\n")
    script.chmod(0o700)
    setup = load_config().model_dump(mode="json")
    setup["keyring"]["executable"] = str(script)
    config = tmp_path / "setup.json"
    config.write_text(json.dumps(setup), encoding="utf-8")
    access = Access(instance="aurum", entry="reranker/local", field="token")
    service = tmp_path / "service.json"
    service.write_text(
        load_service().model_copy(update={"access": (access,)}).model_dump_json(), encoding="utf-8"
    )
    served: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "anamnema.memory_cli.uvicorn.run", lambda app, **kwargs: served.append(kwargs)
    )
    arguments = ["serve-reranker", "--model-dir", str(tmp_path), "--config", str(config)]
    arguments += ["--service-config", str(service), "--onnx-config", str(onnx_config)]
    code, shown, error = run(arguments, capsys)
    assert code == 0, error
    assert shown == {"status": "success", "service": "reranker-stopped"}
    assert served[0]["port"] == setup["services"]["reranker"]["port"]


def test_a_pictures_command_reads_the_pasted_pictures_waiting_for_a_decision(
    memory_workflow: Any, tmp_path: Path, capsys: Any
) -> None:
    options = workflow_options(memory_workflow, tmp_path)
    policy = image_policy().model_copy(
        update={"root": tmp_path / "images", "pending_dir": tmp_path / "pending"}
    )
    config = tmp_path / "images.json"
    config.write_text(policy.model_dump_json(), encoding="utf-8")
    code, shown, error = run(["image", "pending", "--images-config", str(config), *options], capsys)
    assert code == 0, error
    assert shown == {"pending": []}


def test_marked_lines_of_a_transcript_are_captured_as_notes_with_their_sources(
    memory_workflow: Any, tmp_path: Path, capsys: Any
) -> None:
    instance = memory_workflow[0]
    options = workflow_options(memory_workflow, tmp_path)
    source = tmp_path / "session.jsonl"
    rows = [
        {
            "type": "assistant",
            "sessionId": "session-two",
            "timestamp": "2026-01-02T10:00:00Z",
            "uuid": "capture-row-one",
            "message": {"content": [{"type": "text", "text": "fact: The rack is in room four."}]},
        }
    ]
    source.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    args = ["capture", "--file", str(source), "--session", "session-two", "--whole", "--apply"]
    code, shown, error = run([*args, *options], capsys)
    assert code == 0, error
    assert shown["mode"] == "apply"
    assert shown["sources_verified"] is True
    assert shown["inserted"] == 1
    assert shown["lesson_notes"] == []
    assert instance
    assert shown["card_growth"] == []
