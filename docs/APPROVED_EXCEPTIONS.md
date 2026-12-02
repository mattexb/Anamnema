# Approved Exceptions

The rule is no suppression: no inline disable comment, no coverage pragma, no finding marked
accepted on the server. A site listed here is the rare exception, where fixing the finding would
make the program worse or change what it does, and the owner approved that specific site. Each
row names the site, the rule, why no fix exists, who approved it and when, and what would lift
it. The lint configuration keys the exception by path (`pyproject.toml`,
`[tool.ruff.lint.per-file-ignores]`), never by a comment in the code.

| Site | Rule | Why no fix exists | Approved | Lifted when |
|---|---|---|---|---|
| `src/anamnema/process_start.py`, every child process and `exec` (`run`, `start`, `become`) | ruff S603, S606 (subprocess and exec without a shell) | Ruff reports every such call unless its arguments are written literally in the code (ruff docs: the rule "is prone to false positives" because it cannot tell whether arguments were validated upstream). Anamnema's commands come from validated configuration (`systemctl`, the keyring tool, its own workers), so no call can be literal. All calls go through this one module, always as an argument list and never through a shell. | Matteo, 2026-12-01 | Ruff recognises validated argument lists, or Anamnema no longer starts other programs. |

## Lines No Test Can Reach

Coverage is 99.79% of lines and branches (2026-12-01); `fail_under` in `pyproject.toml` keeps it
from falling. What remains is listed here with the reason, never hidden with a pragma. A line
leaves this list when a test reaches it or the dead check is removed.

| Site | Why no test reaches it |
|---|---|
| `batch_journal.py:247` | `_finish` runs only for the stage the execution began, and stage names are validated equal to the plan's, so "unknown stage" cannot happen. |
| `brief_ask_cli.py:109` | `_log_place` refuses a session id that is not a plain token earlier in the same command. |
| `briefing_stack.py:164` | `BriefFiles.read` refuses an edited page first; only a race between verification and read reaches it. |
| `capture_worker.py:62` | `chain_lessons`, the only caller, returns before it when the lesson model is missing. |
| `condition_judge.py:191, 284`, branch 265-269 | The worker starts with stdin and stdout as pipes, so "no input" and "no output" cannot occur; the checks narrow the type for pyright. |
| `entity_questions.py:180` | `_why_not_linked` runs only when `refuse` matched no rows, and `refuse` matches every existing entity. |
| `identity_boot.py:157` | The row count and the header count come from the same list. |
| `lesson_graph.py:177, 181` | `write_judgement` and the `LessonWrite` model refuse a blank instance or a negative revision first, and the judgement-size check fires before the per-lesson one. |
| `llama_build.py:78` | The binary always lies inside the listed output directory. |
| `loop_start.py`, branch 27-29 | `RecallDeployment` refuses `loop_reports` without `memory_config`. |
| `memhub_parsing.py:141` | JSON that starts with `{` always decodes to an object. |
| `memory_sources.py:60` | The query filters on instance and id, and `recover_record` already refuses a changed record. |
| `nightly_install.py:175` | The receipt vanishing between `exists()` and the read: a race. |
| `setup_answers.py`, branch 36-exit | The fall-through happens only with an exception in flight, which coverage does not count as an exit; both exception cases are tested. |
| `snapshot_pairing.py:119` | `SnapshotArchive.verify` refuses an invalid or naive `written_at` first. |
| `snapshot_worker.py:90, 114, 211` and two pipe branches | The process always has its pipes; the stdin key is registered only with input; a live process always has its group. |
| `usage.py:59` | `usage_record` calls `_spread` only with non-empty lists. |
| `user_services.py:95` | The receipt cannot be missing after `plan()` and the prepare step. |
| `window_store.py:87` | A window's `_id` is a digest of its boundary and records, so the read-back always equals what was written. |
| `worker_sweep.py:175, 182, 183` | `os.pidfd_open` and `signal.pidfd_send_signal` are absent from this Python build (3.14.6, uv); the syscall fallback runs and is tested with real child processes. |
