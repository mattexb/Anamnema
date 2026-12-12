"""Batch plans, policy, journal guards and the window-batch deployment file."""

import hashlib
import json
import stat
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from test_batch_journal import journal as journal

from anamnema.archive_models import digest
from anamnema.batch_config import window_batch_config
from anamnema.batch_journal import BatchJournal
from anamnema.batch_models import (
    BatchAttempt,
    BatchPlan,
    BatchPolicy,
    BatchStage,
    BatchState,
    batch_policy,
)
from anamnema.batch_runner import BatchRunner
from anamnema.setup_config import SetupError

STAGES = ("import", "process", "store")


def _plan(tmp_path: Path, **changes: Any) -> dict[str, Any]:
    source = tmp_path / "prepared.jsonl"
    source.write_bytes(b"prepared input\n")
    values: dict[str, Any] = {
        "instance": "fixture",
        "session": "session",
        "input_path": source,
        "input_digest": hashlib.sha256(source.read_bytes()).hexdigest(),
        "profile_digest": digest("deployment"),
        "stages": STAGES,
    }
    return {**values, **changes}


def _state(plan: BatchPlan, *stages: BatchStage) -> str:
    return BatchState(plan=plan, stages=stages).model_dump_json()


def _bare(plan: BatchPlan) -> tuple[BatchStage, ...]:
    return tuple(BatchStage(name=name) for name in plan.stages)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"input_path": Path("relative.jsonl")}, "absolute prepared input"),
        ({"instance": "   "}, "absolute prepared input"),
        ({"session": "   "}, "absolute prepared input"),
        ({"stages": ("import", "import")}, "distinct plain identifiers"),
        ({"stages": ("Import",)}, "distinct plain identifiers"),
    ],
)
def test_a_plan_without_an_owner_a_real_input_or_plain_stages_is_refused(
    tmp_path: Path, changes: dict[str, Any], message: str
) -> None:
    batch_plan_kwargs = _plan(tmp_path, **changes)
    with pytest.raises(ValidationError, match=message):
        BatchPlan(**batch_plan_kwargs)


def test_attempts_and_stages_must_tell_a_consistent_story() -> None:
    with pytest.raises(ValidationError, match="required failure category"):
        BatchAttempt(status="failed")
    with pytest.raises(ValidationError, match="required failure category"):
        BatchAttempt(status="success", category="timeout")
    running = BatchAttempt(status="running")
    with pytest.raises(ValidationError, match="only the latest"):
        BatchStage(name="import", attempts=(running, running))


def test_a_state_follows_its_plan_and_runs_stages_in_order(tmp_path: Path) -> None:
    plan = BatchPlan(**_plan(tmp_path))
    stages_2 = (BatchStage(name="import"),)
    with pytest.raises(ValidationError, match="differ from the pinned plan"):
        BatchState(plan=plan, stages=stages_2)
    ran = BatchStage(name="store", attempts=(BatchAttempt(status="success"),))
    stages_1 = (BatchStage(name="import"), BatchStage(name="process"), ran)
    with pytest.raises(ValidationError, match="later batch stage ran before"):
        BatchState(plan=plan, stages=stages_1)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"directory_mode": 0o755}, "owner-only"),
        ({"file_mode": 0o644}, "owner-only"),
        ({"temporary_prefix": "pending"}, "reserved local name"),
        ({"lock_file": "state.json"}, "distinct safe basenames"),
        ({"state_file": "../state.json"}, "distinct safe basenames"),
        ({"lock_file": ".tmp-lock"}, "distinct safe basenames"),
    ],
)
def test_a_policy_must_keep_batch_files_private_and_named_safely(
    changes: dict[str, Any], message: str
) -> None:
    values = batch_policy().model_dump(mode="json") | {"temporary_prefix": ".tmp-"} | changes
    values = {**values, "state_file": values["state_file"]}
    with pytest.raises(ValidationError, match=message):
        BatchPolicy.model_validate(values)


def test_a_policy_file_that_is_missing_or_wrong_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SetupError, match="cannot be read or validated"):
        batch_policy(tmp_path / "absent.json")
    wrong = tmp_path / "wrong.json"
    wrong.write_text("{}", encoding="utf-8")
    with pytest.raises(SetupError, match="cannot be read or validated"):
        batch_policy(wrong)


def test_a_journal_needs_a_real_root_and_a_plan_within_the_stage_limit(tmp_path: Path) -> None:
    plan = BatchPlan(**_plan(tmp_path))
    relative_root = Path("relative")
    journal_policy = batch_policy()
    with pytest.raises(SetupError, match="absolute non-root directory"):
        BatchJournal(relative_root, plan, journal_policy)
    slash_root = Path("/")
    journal_policy = batch_policy()
    with pytest.raises(SetupError, match="absolute non-root directory"):
        BatchJournal(slash_root, plan, journal_policy)
    short = batch_policy().model_copy(update={"max_stages": 2})
    with pytest.raises(SetupError, match="stage limit"):
        BatchJournal(tmp_path / "jobs", plan, short)


def test_a_status_query_refuses_what_is_not_a_private_owned_journal(
    journal: BatchJournal, tmp_path: Path
) -> None:
    identity = journal.plan.identity
    policy = journal.policy
    public = tmp_path / "public"
    public.mkdir(mode=0o755)
    public.chmod(0o755)
    with pytest.raises(SetupError, match="not private"):
        BatchJournal.open_existing(public, "fixture", identity, policy)
    with journal.worker():
        pass
    other = journal.root / digest("other")
    (journal.root / digest("fixture")).rename(other)
    with pytest.raises(SetupError, match="owner or job identity differs"):
        BatchJournal.open_existing(journal.root, "other", identity, policy)


def test_a_journal_of_another_plan_or_with_oversized_history_is_never_used(
    journal: BatchJournal,
) -> None:
    with journal.worker():
        pass
    state_file = journal.folder / journal.policy.state_file
    elsewhere = BatchPlan(
        **_plan(journal.plan.input_path.parent, session="another-session")
        | {"input_path": journal.plan.input_path}
    )
    journal.files.save(state_file, _state(elsewhere, *_bare(elsewhere)).encode("utf-8"))
    with pytest.raises(SetupError, match="different input, profile or assistant"):
        journal.inspect()
    failed = BatchAttempt(status="failed", category="timeout")
    history = BatchStage(name="import", attempts=(failed,) * (journal.policy.max_attempts + 1))
    stages = (history, *_bare(journal.plan)[1:])
    journal.files.save(state_file, _state(journal.plan, *stages).encode("utf-8"))
    with pytest.raises(SetupError, match="attempt history exceeds"):
        journal.inspect()
    noisy = BatchAttempt(status="success", metrics={"BadName": 1})
    stages = (BatchStage(name="import", attempts=(noisy,)), *_bare(journal.plan)[1:])
    journal.files.save(state_file, _state(journal.plan, *stages).encode("utf-8"))
    with pytest.raises(SetupError, match="metrics exceed"):
        journal.inspect()


def test_a_journal_folder_reached_through_a_symlink_is_refused(
    journal: BatchJournal, tmp_path: Path
) -> None:
    real = tmp_path / "real-jobs"
    real.mkdir(mode=0o700)
    journal.root.symlink_to(real)
    with pytest.raises(SetupError, match="cannot contain symlinks"):
        journal.inspect()


def test_a_failure_with_unusable_counters_or_category_is_not_recorded(
    journal: BatchJournal,
) -> None:
    with journal.worker() as work:
        assert work.begin() == "import"
        with pytest.raises(SetupError, match="invalid batch failure"):
            work.fail("import", "operation_failed", {"inserted": "many"})
        with pytest.raises(SetupError, match="invalid batch failure"):
            work.fail("import", "exploded")
        work.fail("import", "timeout", {"inserted": 1})
    attempts = journal.inspect().stages[0].attempts
    assert [(a.status, a.category) for a in attempts] == [("failed", "timeout")]


def test_a_result_for_a_stage_that_was_no_longer_running_is_refused(
    journal: BatchJournal,
) -> None:
    with journal.worker() as work:
        assert work.begin() == "import"
        stopped = BatchStage(
            name="import", attempts=(BatchAttempt(status="failed", category="interrupted"),)
        )
        stages = (stopped, *_bare(journal.plan)[1:])
        state_file = journal.folder / journal.policy.state_file
        journal.files.save(state_file, _state(journal.plan, *stages).encode("utf-8"))
        with pytest.raises(SetupError, match="no longer running"):
            work.succeed("import", {"verified": 1})


def test_an_operation_stopped_by_the_operator_is_recorded_as_interrupted(
    journal: BatchJournal,
) -> None:
    def stop() -> dict[str, int]:
        raise KeyboardInterrupt

    operations = {stage: dict for stage in journal.plan.stages}
    operations["import"] = stop
    target = BatchRunner(journal, operations)
    with pytest.raises(KeyboardInterrupt):
        target.run()
    attempts = journal.inspect().stages[0].attempts
    assert [(a.status, a.category) for a in attempts] == [("failed", "interrupted")]
    assert not journal.inspect().stages[1].attempts


def _deployment(tmp_path: Path, **changes: Any) -> Path:
    values: dict[str, Any] = {
        "instance": "fixture",
        "inputs_root": str(tmp_path / "inputs"),
        "jobs_root": str(tmp_path / "jobs"),
        "model_file": str(tmp_path / "model.gguf"),
    } | changes
    path = tmp_path / "batch.json"
    path.write_text(json.dumps(values), encoding="utf-8")
    path.chmod(stat.S_IRUSR | stat.S_IWUSR)
    return path


def test_a_deployment_names_absolute_separate_folders_or_is_refused(tmp_path: Path) -> None:
    config = window_batch_config(_deployment(tmp_path))
    assert config.instance == "fixture"
    assert not hasattr(config, "merge_model_file")  # the service judges repeats, not a batch
    for changes in (
        {"model_file": "relative/model.gguf"},
        {"jobs_root": "/"},
        {"jobs_root": str(tmp_path / "inputs")},
    ):
        deployment_file = _deployment(tmp_path, **changes)
        with pytest.raises(SetupError, match="cannot be read or validated"):
            window_batch_config(deployment_file)
    with pytest.raises(SetupError, match="cannot be read or validated"):
        window_batch_config(tmp_path / "absent.json")
