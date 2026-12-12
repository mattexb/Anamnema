"""The memory command line in this process: previews, refusals and each command's own route."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from search_fixtures import SearchHTTP
from test_memory_workflow import _cli_options
from test_memory_workflow import memory_workflow as memory_workflow
from test_search_services import onnx_ranker as onnx_ranker

from anamnema import memory_cli, settings_files
from anamnema.cli import main
from anamnema.image_policy import image_policy
from anamnema.merge_policy import merge_policy
from anamnema.onnx_ranker import load_onnx
from anamnema.recall_hook import RecallDeployment
from anamnema.service_config import Access, load_service
from anamnema.setup_config import SetupError, load_config


def run(arguments: list[str], capsys: Any) -> tuple[int, dict[str, Any], str]:
    code = main(arguments)
    captured = capsys.readouterr()
    return code, json.loads(captured.out) if captured.out.strip() else {}, captured.err


def workflow_options(workflow: Any, tmp_path: Path) -> list[str]:
    instance, _, engine, server, _, _, _, archive = workflow
    return _cli_options(instance, engine, server, archive, tmp_path, typed=True)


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


def test_naming_without_its_model_goes_to_the_service(tmp_path: Path, capsys: Any) -> None:
    code, _, error = run(["name-notes", "--instance", "fixture", "--pending", "--apply"], capsys)
    assert code == 2
    assert "memory service" in error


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


def test_a_web_store_of_an_empty_folder_runs_and_a_local_merge_option_is_refused(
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
    # The service runs its own repeat merge; a merge option given here is refused, not dropped.
    assert code == 2
    assert "service's own repeat merge" in error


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
    assert "no model" in error  # refused by a service without the merge model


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
    data = json.loads(option_path(options, "service-config").read_text(encoding="utf-8"))
    small.write_text(json.dumps({**data, "max_request_bytes": 50}), encoding="utf-8")
    code, _, error = run(
        ["check", "--file", str(big), *options, "--service-config", str(small)], capsys
    )
    assert code == 2
    assert "exceeds configured request bound" in error


def test_an_applied_check_keeps_its_turn_so_the_review_does_not_ask_again(
    memory_workflow: Any, tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The verdict hold: only an applied check is remembered."""
    from anamnema import review_pace
    from anamnema.memory_engine import MemoryEngine

    applied_now = {"value": False}
    # The service binds the engine's check when it starts, so the stub is set before it.
    monkeypatch.setattr(
        MemoryEngine,
        "check",
        lambda _self, _instance, check: {
            "check": check.id,
            "note": check.note,
            "applied": applied_now["value"],
        },
    )
    options = workflow_options(memory_workflow, tmp_path)
    correction = tmp_path / "check.json"
    body = {"id": "c1", "note": "n1", "outcome": "right", "reason": "the source says so"}
    body["against"] = ["r1"]
    correction.write_text(json.dumps(body), encoding="utf-8")
    state = tmp_path / "state"
    state.mkdir()
    for applied, expected in ((False, {}), (True, {"n1": 0})):
        applied_now["value"] = applied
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
    empty = tmp_path / "no-access.json"
    empty.write_text(load_service().model_dump_json(), encoding="utf-8")
    code, _, error = run(["serve", *plain, "--service-config", str(empty)], capsys)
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
    serve = ["serve", *plain, "--service-config", str(path)]
    code, shown, error = run(serve, capsys)
    assert code == 0, error
    assert shown == {"status": "success", "service": "memory-stopped"}
    assert served[0]["host"] == service.bind.host
    assert served[0]["port"] == service.bind.port


def test_a_search_with_the_reranker_enabled_asks_the_reranker_service(
    memory_workflow: Any, tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch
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
    # Search runs in the service: the app `serve` builds asks the reranker while it serves.
    access = Access(instance=instance, entry="encoder/local", field="token")
    service = load_service().model_copy(update={"access": (access,)})
    path = tmp_path / "serve.json"
    path.write_text(service.model_dump_json(), encoding="utf-8")
    answers: list[Any] = []

    def serve_once(app: Any, **_: Any) -> None:
        answers.append(
            TestClient(app).post(
                service.search_path,
                json={"question": "fourteen"},
                headers={"Authorization": "Bearer fixture-search-token"},
            )
        )

    monkeypatch.setattr("anamnema.memory_cli.uvicorn.run", serve_once)
    with ranker:
        code, _, error = run(
            ["serve", *without_instance(options), "--service-config", str(path)], capsys
        )
    assert code == 0, error
    assert answers[0].status_code == 200, answers[0].text
    assert any(path == "/v1/rerank" for path, _ in ranker.calls)
    assert answers[0].json()["notes"]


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
    access = Access(instance="aura", entry="reranker/local", field="token")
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


def test_typed_commands_work_with_the_stores_out_of_reach_and_fail_when_the_service_is(
    memory_workflow: Any, tmp_path: Path, capsys: Any
) -> None:
    """The CLI's own store settings point nowhere: concept and search still answer, because
    they reach the memory only through the service; with the service down they fail."""
    from service_fixtures import free_port

    from anamnema.concept_store import ConceptStore
    from anamnema.concepts import MEMORY_ORIGIN, UNCONFIRMED, Concept

    instance, _, engine, *_ = memory_workflow
    concept = Concept(
        id="deploy-gate",
        definition="a deploy",
        aliases=("deploy",),
        status=UNCONFIRMED,
        origin=MEMORY_ORIGIN,
    )
    ConceptStore(engine.store).write_proposed(
        instance, concept, ({"tool": "Bash"}, {"tool": "Bash"}), "fixture", "fixture"
    )
    options = workflow_options(memory_workflow, tmp_path)
    setup_path = option_path(options, "config")
    setup = json.loads(setup_path.read_text(encoding="utf-8"))
    for store in ("graph", "archive", "encoder", "reranker"):
        setup["services"][store]["port"] = free_port()
    setup_path.write_text(json.dumps(setup), encoding="utf-8")
    code, shown, error = run(["concept", "--status", *options], capsys)
    assert code == 0, error
    assert shown["list"] == [{"name": "deploy-gate", "status": "unconfirmed", "fired": 0}]
    decide = ["concept", "--drop", "deploy-gate", "--reason", "it never fired", *options]
    code, shown, error = run(decide, capsys)
    assert code == 0, error
    assert shown == {"concept": "deploy-gate", "decision": "drop"}
    code, shown, error = run(["search", "fourteen", *options], capsys)
    assert code == 0, error
    assert shown["notes"]
    code, _, error = run([*decide, "--request-id", "0123abcd"], capsys)
    assert code == 2
    assert "HTTP 404" in error and "applies nothing" in error
    service_path = option_path(options, "service-config")
    service = json.loads(service_path.read_text(encoding="utf-8"))
    service["bind"]["port"] = free_port()
    service_path.write_text(json.dumps(service), encoding="utf-8")
    code, _, error = run(["concept", "--status", *options], capsys)
    assert code == 2
    assert "nothing was sent" in error


def test_a_review_held_at_the_stop_resolves_once_and_an_outage_defers_it_visibly(
    memory_workflow: Any, tmp_path: Path, capsys: Any
) -> None:
    """The Stop hook and the CLI, both through the one service: a fired proposal holds the turn,
    the CLI decision clears it once; with the service down the review is deferred, the turn is
    not held, nothing is marked done, and it holds again when the service is back."""
    import io

    from service_fixtures import free_port

    from anamnema import turn_review
    from anamnema.concept_store import ConceptStore
    from anamnema.concepts import MEMORY_ORIGIN, UNCONFIRMED, Concept
    from anamnema.hook_session import SessionState, load_session, save_session, state_path
    from anamnema.recall_hook import RecallDeployment

    instance, _, engine, *_ = memory_workflow
    name = "deploy-gate"
    concept = Concept(
        id=name,
        definition="a deploy",
        aliases=("deploy",),
        status=UNCONFIRMED,
        origin=MEMORY_ORIGIN,
    )
    concepts = ConceptStore(engine.store)
    concepts.write_proposed(instance, concept, ({"tool": "Bash"}, {"tool": "Bash"}), "f", "f")
    concepts.fired(instance, [name], "Bash: deploy")
    options = workflow_options(memory_workflow, tmp_path)
    service_path = option_path(options, "service-config")
    deployment = RecallDeployment(
        instance=instance,
        cwd=tmp_path,
        config=option_path(options, "config"),
        archive_config=option_path(options, "archive-config"),
        service_config=service_path,
        state_dir=tmp_path / "state",
    )
    path = state_path(deployment.state_dir, "s1")
    assert path is not None
    save_session(path, SessionState(fired=(name,)))
    policy = turn_review.turn_review_policy().model_copy(update={"review_every_turns": 1})

    def stop(**data: Any) -> dict[str, Any]:
        event = io.StringIO(json.dumps({"session_id": "s1", "cwd": str(tmp_path), **data}))
        return turn_review.run_review(event, deployment, None, policy)

    first = stop()
    assert first["decision"] == "block"
    assert name in load_session(path).review_owed
    # The service goes down while the decision is owed.
    live = service_path.read_text(encoding="utf-8")
    dead = json.loads(live)
    dead["bind"]["port"] = free_port()
    service_path.write_text(json.dumps(dead), encoding="utf-8")
    down = stop(stop_hook_active=True)
    assert "decision" not in down  # no Stop lock while the memory cannot answer
    assert down["systemMessage"].startswith("Memory turn review deferred")
    assert name in load_session(path).review_owed  # nothing lost, nothing marked done
    decide = ["concept", "--drop", name, "--reason", "it fired on the wrong action", *options]
    code, _, error = run(decide, capsys)
    assert code == 2
    assert "nothing was sent" in error
    # Back: the review holds again, the decision clears it, once.
    service_path.write_text(live, encoding="utf-8")
    assert stop(stop_hook_active=True)["decision"] == "block"
    code, shown, error = run(decide, capsys)
    assert code == 0, error
    assert shown == {"concept": name, "decision": "drop"}
    assert stop(stop_hook_active=True) == {}
    assert load_session(path).review_owed == {}
    code, _, error = run(decide, capsys)
    assert code == 2
    assert "no proposed concept" in error
    rows = engine.store.read(
        "MATCH (c:AnamnemaConcept {instance:$i, name:$n}) RETURN c.reviews AS r", i=instance, n=name
    )
    assert len(rows[0]["r"]) == 1


def test_clean_apply_goes_to_the_service_judge_and_a_model_file_is_refused(
    memory_workflow: Any, tmp_path: Path, capsys: Any
) -> None:
    """``clean --apply`` runs on the service's merge judge, and a service with none refuses it
    before judging anything; a local model file is refused before anything is opened."""
    options = workflow_options(memory_workflow, tmp_path)
    assert main(["clean", "--apply", *options]) == 2
    assert "service has no model" in capsys.readouterr().err
    missing = tmp_path / "absent.gguf"
    assert main(["clean", "--apply", "--merge-model-file", str(missing), *options]) == 2
    assert "--merge-model-file cannot travel" in capsys.readouterr().err


def test_a_local_concept_list_or_lesson_model_is_refused_before_any_store(
    memory_workflow: Any, tmp_path: Path, capsys: Any
) -> None:
    """A local concept list or lesson model cannot travel to the service: the command is
    refused before anything is opened, its dry run included."""
    options = workflow_options(memory_workflow, tmp_path)
    words = tmp_path / "concepts.json"
    words.write_text(settings_files.text("concepts.json"), encoding="utf-8")
    code, _, error = run(
        ["link-concepts", "--vocabulary", str(words), "--status", *options], capsys
    )
    assert code == 2 and "--vocabulary cannot travel" in error
    absent = tmp_path / "absent.gguf"
    code, _, error = run(
        ["merge-lessons", "--lesson-model-file", str(absent), "--dry-run", *options], capsys
    )
    assert code == 2 and "--lesson-model-file cannot travel" in error


def test_an_enabled_repeat_merge_without_its_model_is_refused(tmp_path: Path) -> None:
    merging = tmp_path / "merge.json"
    data = json.loads(merge_policy().model_dump_json())
    merging.write_text(json.dumps({**data, "enabled": True}), encoding="utf-8")
    args = argparse.Namespace(merge_config=merging, merge_model_file=None)
    with pytest.raises(SetupError, match="requires --merge-model-file"):
        memory_cli._merger(args, None)  # pyright: ignore[reportPrivateUsage, reportArgumentType]


def test_every_memory_command_has_a_road_and_one_without_is_refused_before_any_store() -> None:
    from anamnema import remote_cli

    local = {"subject-report", "brief-ask", "serve", "serve-reranker"}
    routed = {"web-store", "link-concepts", "link-entities", "merge-lessons"}
    previewed = {"capture", "store", "name-notes", "brief"}
    roads = set(remote_cli.REMOTE_COMMANDS) | local | routed | previewed
    assert set(memory_cli.COMMANDS) <= roads
    with pytest.raises(SetupError, match="has no road to the memory here; nothing was opened"):
        memory_cli.run_memory(argparse.Namespace(command="a-command-added-later"))
