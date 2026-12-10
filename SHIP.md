# Anamnema Verification And Commits

This project-owned procedure governs work here. Read it fully before staging.
It must not be overwritten by the old source-project template. The published
checkpoint is documentation-only, not a working application release.

## Hard Boundaries

1. The private source project is read-only from here: no edits to its code, tests,
   config, docs, generated files or history. Read/copy reviewed source; neutralize it
   inside Anamnema. Do not use checks or formatters that write into the source tree.
2. A bug or gap found in the source project stops the affected work. Record evidence here
   and discuss the possible fix with Matteo. No source fix, silent workaround or
   automatic carry-back; an Anamnema grant does not authorize source changes.
3. Work reaches `development` only through `kin-commit merge` from a personal
   branch, under Matteo's grant. Nobody commits or pushes directly to any of the
   three lines; `staging` and `main` change only by `kin-commit promote`, as
   "Branch Flow" below sets. No release, tag or
   deployment without Matteo's explicit word.
4. System installation, deployed hook changes and live database/transcript
   mutations require separate authorization. Tests use synthetic records,
   temporary state and explicitly disposable databases.
5. The local plan records decisions and open questions. Discuss unresolved
   installation choices before implementing them. Internal handoff context is
   not part of the public distribution or documentation site.

## Ownership And Branches

Inspect `git status --short --branch` and the complete diff before editing or
staging. Own explicit paths; preserve unrelated work. One writer owns a worktree;
parallel writers need separate worktrees and an agreed integration procedure.

### Branch Flow

The public repository has three lines:

1. **`development`**: where work lands. It may be unfinished or broken, so
   nobody installs from it.
2. **`staging`**: `development` merged when a set of work is ready. It is
   installed and tested on the clean test VM.
3. **`main`**: `staging` merged only after the VM test passes. It is the
   default branch, so a plain clone gets tested software.

The three lines are declared in `git-lines.json`, so
`kin-commit` enforces them: nobody commits or pushes on a line by hand. Work goes on
a personal branch `work/development/<person>`; `kin-commit request-merge` sends it to
the integrator of `development`, who merges it under Matteo's `/kin-commit --merge`
after the gate (`tools/gate.py`, the four checks of CONTRIBUTING.md). `staging` and
`main` move only by fast-forward, `kin-commit promote`; a release is the promote with
`--version`, which bumps `pyproject.toml` with `uv version` and tags `v<version>`. Do
not switch another writer's worktree or invent other shared lines. A handoff gives
exact branch, commit, uncommitted paths, checks/results, unresolved issues and next
action.

No force-push, rewritten shared history, destructive cleanup, broad staging or
hook bypass. A guard refusal is a stopping condition, not a reason to bypass it.

## Gates

Run focused checks while iterating and full relevant gates once at a coherent
checkpoint. Record exact commands/results and unavailable evidence. Required
gate failure or unexpected skipping blocks the corresponding commit/release;
silence does not accept a finding.

Where the gate runs: the coder runs the focused gate once, on the exact candidate
(`tools/gate.py --changed origin/development`): ruff, format and pyright on the touched
files, and the tests of the touched modules with their coverage. A change to
`pyproject.toml`, `uv.lock`, `tools/` or packaged data under `src/` widens it to the full
gate. The candidate is the staged tree in a clean checkout, nothing unstaged and nothing
untracked; only then does a passing run leave a receipt (the tree, its fork point from
`origin/development` and the mode) in git's common folder, shared by the clone's worktrees.
The commit runs no gate. `kin-commit merge` into `development` runs the gate with
`--reuse`: when the merged tree and its fork point match a receipt, the run is not repeated;
when `development` has moved, the tree differs and the gate runs. A clean candidate with no
matching receipt is a cache miss and runs the gate. An uncertain one (anything unstaged or
untracked, or a tree that changed while the gate ran) is refused with its reason, never
passed. Every run that executes first withdraws its own receipt, so a failed or interrupted
run leaves no older pass. One focused gate runs at a time across the clone's worktrees: the
decision, the run and the receipt happen under one lock in git's common folder, and a gate
that finds it held says so and waits. The full gate (`uv run python
tools/gate.py`, about nine minutes) runs once on `development` before
`kin-commit promote --line staging`, which runs no gate of its own, and its result
goes in the release evidence.

### Every Commit

- Review the complete intended diff and exact staged tree, including new files.
- Run `git diff --check` and `git diff --cached --check`.
- Update affected contracts, help, README and flow. Verify
  relative links, source/output hashes and appropriate third-party notices.
- Exclude credentials, personal fixtures, native conversations, identity files,
  databases, logs, local handoff plans and private runtime assumptions. Approved
  signed accounts/artwork do not authorize unrelated personal disclosures.
- Scan files before committing with `gitleaks dir --no-banner .`; scan the
  resulting commit with `gitleaks git --no-banner --log-opts=-1 .`. Missing tools
  or scan failures are reported and block completion, not silently skipped.
- Check every name a user sees or types (commands, units, timers, config files and
  keys, result fields) says what the thing does. A misleading name found after a
  release makes users remove what they installed to get the right one.
- Check everything the change makes the installer put on a machine is documented:
  what it is, how to stop it, change it, run it by hand and remove it, and that
  `anamnema uninstall` removes it.

### Documentation

- Preserve full Apache-2.0 text, contribution/security guidance and truthful
  tested-versus-planned scope. Signed accounts change only with author approval.
- For layout changes, check GitHub-compatible rendering on desktop light/dark
  and mobile: images load, keyboard expansion works, no overlap/page overflow.
- Keep README and standalone flow passages synchronized. Check all stages and
  expanded passages on desktop and mobile when the flow changes.
- Prose-only changes do not require unrelated engine tests. Report that no
  runtime behavior was exercised; docs checks are not engine-readiness evidence.

### Code And Configuration

- Follow applicable engineering standards: small reusable modules, validated
  configuration, visible failures and no secret-bearing output.
- Test the actual changed path, including relevant failures, interruption,
  replay/idempotency, source attribution and ownership. Keep databases disposable;
  no fallback to a real store or source-project credentials.
- At a module checkpoint run its full tests, lint, type and package checks in
  Anamnema's own declared environment. At final integration run all application
  gates once. Passing private-source tests does not prove the neutralized copy.
- The first setup foundation's test/lint/type/build commands are declared in
  [docs/SETUP.md](docs/SETUP.md) and pyproject.toml. Expand them as modules arrive;
  absent commands are unfinished work, never a passing gate.
- Prove imports, packaged resources and child commands resolve without private
  modules, settings or home hosts. A CLI help test alone is not operational proof.

### Installer And Claude

- Prove dry-run makes no writes, package/service changes or hook edits.
- Test prerequisites, unsupported OS/backend, unavailable/locked keyring,
  non-destructive settings merge, partial failure and repeat/resume behavior.
- Exercise installed `anamnema` outside the source checkout and the actual Claude
  lifecycle: delivery, capture, identity/read gates and compaction continuity.
  Mocked hook payloads do not prove native registration or final-message capture.
- Default to localhost. Test the service's own access tokens and record ownership
  independently of any optional proxy. Unsupported paths fail explicitly.

## Commit Procedure

1. Work in pairs: a coordinator opens the task (goal, scope, the check that proves it
   done) and a coder writes it. The coder stages the change, runs the gate once on it and
   sends the evidence: the base commit, the staged tree (`git write-tree`), each command
   with its exit status and the end of its output. The coordinator reviews that exact
   tree against the task without repeating the gate, and answers PASS or FAIL naming the
   base and the tree. A change after PASS is reviewed again.
2. After PASS the coordinator makes the commit: obtain a fresh explicit `kin-commit`
   grant. Check session, expiry, count, push and repository/branch scope; stop on
   refusal, expiry or exhaustion.
   Earlier grants cannot be reused.
3. Stage explicit paths in a separate `git add -- <paths>` call. Never use
   `git add .`, `git add -A` or force-add ignored private plans.
4. Review `git diff --cached` and staged whitespace. Refuse unrelated/private data.
   `HEAD` must still be the reviewed base and `git write-tree` the reviewed tree; a
   mismatch goes back to review.
5. Make one coherent Conventional Commit per granted commit. End its body with:

   ```text
   Signed-by: maintainer
   Commit-mode: direct
   ```

   The signer is a role, never a person's or an assistant's name, and the git author
   is the neutral `Anamnema maintainers` (worktree config); the merge passes
   `--signed-by maintainer`. The gate checks every commit message for private names.

6. Scan the resulting commit. Record hash/subject, gate results, unresolved
   findings and final `git status --short --branch`.
7. Push it to `development` only when the grant allows push; otherwise leave it
   local. A commit is not a release or version.

## Gates Before Merging Into Main

Before `staging` is merged into `main`, demonstrate on `staging`:

1. Native import -> verified archive -> extraction -> storage -> search ->
   original source -> correction -> updated card/briefing, retaining the trace.
2. Failure, interruption, replay, malformed replies, unavailable dependencies
   and mixed-assistant access with isolated data; not only mocked success.
3. Native Claude continuity and complete operation/finishing-chain commands.
4. End-to-end single-machine Linux setup, including the reviewed clean-VM local
   notes-model test. Only tested backend/platform paths count as supported.
5. Full application gates, inspected wheel/archive contents, and installation
   without a private checkout, credentials, hosts or machine runner.
6. Reviewed copy provenance, repeatable transforms and retained third-party
   licences/model terms. Do not overwrite project-owned policy or local records.
7. Current README/flow, measured-versus-estimated hardware information and final
   artifact/history privacy scans. State skipped/unavailable checks honestly.
8. Release evidence naming exact commit/artifact checksums, results, unresolved
   issues and Matteo's decision on any nonblocking issue. Escalate security,
   licensing, personal-data and direction questions before public action.

Only after Matteo approves the VM result is `staging` merged into `main`. Then
verify public URLs, hosted flow, issue form, labels/topics, Discussions and
private reporting. Do not create a release or
compatibility claim before the relevant acceptance evidence exists.
