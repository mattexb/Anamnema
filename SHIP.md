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

Where the full gate runs: a commit on a personal branch gets
only focused checks: ruff, format and pyright on the touched files, and the tests
of the touched modules with their coverage. `kin-commit merge` into `development`
runs the same focused gate on what the branch changed (`tools/gate.py --changed
origin/development`). Preview its scope without starting tests by adding
`--explain`. Source edits select tests through their callers and test helpers.
A console-target-only edit checks the installed launcher and affected tests;
a layer-baseline reduction runs its checker; a file git reports as moved one-to-one
may carry its old path's counts, once and never higher. Dependency, fixture, checker, and
unmapped changes widen to the full gate. The full gate (`uv run python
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

## Working In Pairs

A change made by two sessions has a coordinator and a coder. Each step says who acts
next, what runs now and when to stop.

1. **Task, coordinator.** The goal, the scope, the check that proves it done, and the
   cases that would make a green result wrong: a failure, an interruption, two writers,
   stale state, a wrong scope.
2. **Candidate, coder.** The complete change, release metadata included. Before sending
   it: the fast checks on the touched files (lint, types, the ratchets, focused tests
   with coverage) and a regression test for each listed case, shown failing without the
   fix where that evidence matters; a documentation edit needs no manufactured failure.
   When the changed-file gate would itself run the full suite, say so and review with
   narrow checks. A minute is the target, never a reason to skip a check. Send the base,
   the staged tree (`git write-tree`) and each command with its exit status.
3. **Review, coordinator.** The whole candidate, before the expensive gate. Every known
   finding goes back in one message, and the coder fixes them together; the coordinator
   then reviews the fixes and what they reach. A changed tree is reviewed again,
   unchanged code is not.
4. **Gate, checkpoint owner.** Follow the scope in "Gates" above. At a full-gate
   checkpoint, run it once on the final reviewed tree. Report a failure and its cause
   before any rerun; use a focused test to demonstrate a narrow correction.
5. **Ship, whoever holds the grant.** `HEAD` and the tree still match the review; then the
   commit, and the push when it is granted.
6. **Closeout.** Wall time, gate time and the wait between handoffs, once.

The person who decides gets the verified facts and one plain question; the working
detail stays between the pair.

## Commit Procedure

1. Complete applicable gates and record evidence in project-local notes.
2. Obtain a fresh explicit `kin-commit` grant. Check session, expiry, count,
   push and repository/branch scope; stop on refusal, expiry or exhaustion.
   Earlier grants cannot be reused.
3. Stage explicit paths in a separate `git add -- <paths>` call. Never use
   `git add .`, `git add -A` or force-add ignored private plans.
4. Review `git diff --cached` and staged whitespace. Refuse unrelated/private data.
5. Make one coherent Conventional Commit per granted commit. End its body with:

   ```text
   Signed-by: <commit signer>
   Commit-mode: direct
   ```

   Replace the placeholder with the public name of the person or assistant making
   the commit. For a merge, the integrator passes their own public name to
   `--signed-by`. Keep the neutral Git author `Anamnema maintainers` in the
   worktree config; the trailer identifies the signer. The private-name check
   still applies. For paired work, set `--reply-to` to the coordinator's session
   so the person responsible for integration receives the result.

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
