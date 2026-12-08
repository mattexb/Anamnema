# Approved Exceptions

The rule is no suppression: no inline disable comment, no coverage pragma, no finding marked
accepted on the server. A site listed here is the rare exception, where fixing the finding would
make the program worse or change what it does, and the owner approved that specific site. Each
row names the site, the rule, why no fix exists, who approved it and when, and what would lift
it. The lint configuration keys the exception by path (`pyproject.toml`,
`[tool.ruff.lint.per-file-ignores]`), never by a comment in the code.

| Site | Rule | Why no fix exists | Approved | Lifted when |
|---|---|---|---|---|
| `src/anamnema/process_start.py`, every child process and `exec` (`run`, `start`, `become`) | ruff S603, S606 (subprocess and exec without a shell) | Ruff reports every such call unless its arguments are written literally in the code (ruff docs: the rule "is prone to false positives" because it cannot tell whether arguments were validated upstream). Anamnema's commands come from validated configuration (`systemctl`, the keyring tool, its own workers), so no call can be literal. All calls go through this one module, always as an argument list and never through a shell. | the owner, 2026-12-01 | Ruff recognises validated argument lists, or Anamnema no longer starts other programs. |

## Lines No Test Can Reach

Coverage is 99.98% of lines and branches (2026-12-02, 2,676 passed); `fail_under` in
`pyproject.toml` (99.9) keeps it from falling. What remains is listed here with the reason, never
hidden with a pragma. A line leaves this list when a test reaches it or the dead check is removed.

| Site | Why no test reaches it |
|---|---|
| `snapshot_worker.py:240`, branches 243->245 and 245->247 | Cleanup after a worker run: `killpg` failing for a process that has not exited (a live process always has its group), and the stdout and stderr pipes being absent (the worker is always started with both as pipes). |
