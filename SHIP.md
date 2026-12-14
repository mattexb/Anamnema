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
3. Develop directly on `development` under the normal commit and push grants.
   Never commit directly to `staging` or `main`. Promote only as described
   below; a development commit does not authorize deployment or public release.
4. System installation, deployed hook changes and live database/transcript
   mutations require separate authorization. Tests use synthetic records,
   temporary state and explicitly disposable databases.
5. The local plan records decisions and open questions. Discuss unresolved
   installation choices before implementing them. Internal handoff context is
   not part of the public distribution or documentation site.

## Ownership And Branches

Inspect `git status --short --branch` and the complete diff before editing or
staging. Coordinate file ownership on `development` and serialize staging and
commits in a shared checkout. Do not open a side branch unless isolation is
strictly necessary. For example, if two sessions must edit the same files at
the same time, one stays on `development`; only the other uses a temporary
branch and worktree. Remove them after integration once no unique work remains.

### Branch Flow

The public repository has three lines:

1. **`development`** is the working branch. Coordinate edits in the existing
   checkout; a fix does not need its own branch or integration merge.
2. **`staging`** is what we install and run. When the work is ready, gate the
   exact development revision, fast-forward staging to it, deploy that revision
   and verify the installed workflow. Do not deploy from development.
3. **`main`** is the public release line. Promote tested staging to main only
   when the clean-VM checks pass and Matteo explicitly approves public release.

Use `kin-commit promote` for the two forward moves; use its version and tag
procedure for a public release. The line declaration and installed guard must
support direct development commits before using that path. If either still
requires a personal branch, report the mismatch; do not bypass the guard.

No force-push, rewritten shared history, destructive cleanup, broad staging or
hook bypass. A guard refusal is a stopping condition, not a reason to bypass it.

## Gates

The whole test suite is never run, for any reason, a release included (Matteo,
2026-12-14). Every gate is scoped to a change. Record exact commands/results and
unavailable evidence. Required gate failure or unexpected skipping blocks the
corresponding commit/release; silence does not accept a finding.

During development, run focused lint, format, type and test checks on the
affected code. Compare against the base of the change, not a development ref
that already contains it. Preview changed-path selection with `--explain`.
Do not repeat a broad run just because a different person takes the handoff.
Source edits select tests through the definitions they change: each changed function,
class or name is followed through the code that uses it, test helpers included, to
the tests. A use inside a command table entry (`"flag": run_flag`) or a statement that
adds that command's parser reaches only the tests that name the command, so a shared
dispatcher does not pull in every sibling command. Code that runs at import reaches
every importer; whatever the reading cannot narrow stays wide.
A packaged file (a template, a config, a guide) selects the tests of the modules that
name it; a changed `conftest.py` selects every test under its folder; a deleted module
nothing imports needs no test. A console-target-only edit checks the installed launcher
and affected tests; a layer-baseline reduction runs its checker; a file git reports as
moved one-to-one may carry its old path's counts, once and never higher.

The gate refuses, before any test runs, a call with no base or a base git cannot
resolve, an input it cannot tie to tests (a dependency or build change, a file nothing
names, a path no rule covers), and a selection that comes to every test file. It names
each unbounded input and the bounded invocation; narrow the change, or add the test
that ties it, and run again. Every run keeps a small evidence record under
`build/gate/`: base, fork point, HEAD, the candidate's content identity (staged,
unstaged, deleted and untracked files alike), the selection with its reasons, each
command and its exit. A run whose inputs change while it runs fails.

Before `kin-commit promote --line staging`, which runs no gate of its own, gate the
exact development revision against the previous staging tip:
`uv run --no-sync python tools/gate.py --changed origin/staging`. Its evidence record
goes in the release evidence. Promotion runs nothing a second time.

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
- At a module checkpoint run the gate scoped to the module's change, in Anamnema's own
  declared environment. Passing private-source tests does not prove the neutralized
  copy.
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
   When the gate refuses an unbounded input, narrow the change or add the test that
   ties it. A minute is the target, never a reason to skip a check. Send the gate's
   evidence record: base, candidate identity and each command with its exit status.
3. **Review, coordinator.** The whole candidate, before the expensive gate. Every known
   finding goes back in one message, and the coder fixes them together; the coordinator
   then reviews the fixes and what they reach. A changed tree is reviewed again,
   unchanged code is not.
4. **Gate, checkpoint owner.** Follow the scope in "Gates" above: run the scoped gate
   once on the final reviewed tree. Report a failure and its cause before any rerun;
   use a focused test to demonstrate a narrow correction.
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
