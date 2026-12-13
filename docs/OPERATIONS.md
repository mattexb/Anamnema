# Operations Contract

The installed `anamnema` command owns import, processing, storage, review,
correction and recovery. `batch-window` owns archive/extract/store; `finish`
owns the separate finishing chain. A single successful stage does not mean the
whole memory batch is finished.

`anamnema doctor` is the first check when something seems wrong: one line per part of
the installed memory, each with the Anamnema command that fixes it. The settings page
(`anamnema settings`) shows the same lines under Health.

## Batch Recovery

The batch driver uses an explicit assistant, session, closed input and
validated deployment/profile. A job pins its input identity and ordered stage
plan. Each stage delegates to the existing application operation rather than
copying its memory algorithms. Status inspection and dry-run must not create
state, contact stores, read credentials or launch a model.

The durable local job journal records the running stage before execution,
then records its verified result before moving forward. One worker owns a job;
network/model work must not hold the short journal lock. A failure stops later
stages. A stop after a stage committed but before its result was journaled
replays that stage through its existing idempotency contract. A running marker
after process death is retryable, not success. Changed input/profile/stage plans
refuse automatic resume. Job completion requires every required stage, including
finishing and derivation, not just successful extraction.

Worker execution has bounded input and output and a whole-invocation deadline.
Descendant cleanup belongs to the systemd service's control group; for Claude
workers, the worker registry removes leftovers at the next session start (see
[CONTINUITY.md](CONTINUITY.md)). Read-only job reports and nonzero failure exits
agree. The driver is local: there is no SSH runner, job endpoint or distributed
queue.

The implemented `BatchJournal` persists this ordering and retained
numeric attempt counters. It requires an immutable prepared input and verifies
that input before starting a stage and accepting its success. It must not be
pointed at a moving native transcript tail. A per-job OS worker lock spans
execution; separate state locks cover only atomic transitions. A stale worker
handle cannot advance state. Attempt/metric/state/input limits are configured.
`PreparedInputs`, `ArchiveWindow`, `WindowStages` and `BatchRunner` connect
the actual archive, extraction and storage engines. The `batch-window` command
can prepare closed windows, run/resume those three stages and inspect their
journals without a live model or input file. Finishing stages and the complete
`finish` command are separate from that window journal. A completed window job explicitly reports
`finish_complete: false`.

### Prepared Window Inputs

Batch preparation pins one already closed conversation window per job,
including its exact captured record order and closure boundary. It must not
close a live tail merely because the file currently ends. A content-addressed
private compressed payload avoids repeatedly copying the full transcript; a
small immutable manifest binds the owner, source identities and payload digest.
The original transcript is never edited.

The archive stage must import and independently verify that exact window before
extraction. Only after that stage's success is journaled may its temporary raw
payload be removed. Later stages reconstruct the pinned records from the owning
archive, never discover them by timestamps or today's source line positions.
An interrupted archive stage retains its input and can replay. Missing/corrupt
payloads or archive records are visible failures, not an empty successful batch.
Tests exercise this with real disposable stores and HTTP fixture models. On a
clean Debian 13 machine, a real notes model reached through an authenticated
loopback tunnel produced six notes, passed storage and replay, the finishing run,
a source-backed correction and the card and briefing refresh.

### Window Commands

```sh
anamnema batch-window prepare --deployment FILE --file TRANSCRIPT --session ID
anamnema batch-window prepare --deployment FILE --file TRANSCRIPT --session ID --closed --apply
anamnema batch-window run --deployment FILE --input INPUT_ID --apply
anamnema batch-window status --deployment FILE --job JOB_ID
```

The deployment identifies one assistant, separate absolute input/job roots, an
explicit local notes-model file and optional complete nonsecret setup/policy
files. No private host or runner is discovered. Prepare defaults to read-only;
only real summary boundaries or explicit session-ended attestation close work.
Apply writes content-addressed private compressed windows, not the whole
transcript on every event. Run defaults to metadata-only preview with no
infrastructure. Actual run uses the existing model, source and graph engines;
the journal binds deployment, model and policy fingerprints. `--resume JOB_ID`
refuses a changed pinned plan. Ordinary failures name the recoverable job ID.

After recorded success, raw prepared payload retirement independently verifies
the owning archive and its exact captured-order reference. The manifest stays.
A later explicit reprocessing can recover that window from the verified archive
and reports `recovered_from_archive`, rather than requiring an old native file.
Corrupt local payloads are refused, never overwritten using that recovery path.
Source line positions may reflect the first archived capture; ordering and
identity always follow pinned record IDs, not today's physical transcript lines.

## Available Capture Recovery

`capture-events status --deployment FILE` inspects pending, terminal and
completed capture work; `FILE` is the installed `capture-deployment.json`.
`capture-events retry --deployment FILE --job ID --reason TEXT --apply` retries a
repaired terminal input; `--accept-config-change` clones it under the current
profile while preserving the original failed request.
`capture-events archive-failure --deployment FILE --job ID --reason TEXT --apply`
sends an exact terminal version to the memory service the deployment's `service_config`
names, which keeps and reads it back; only on the service's exact checksum is that unchanged
local version retired. With the service down the request stays queued. No credential value
enters arguments or reports.

Both retry and archival default to dry-run. Archival is not successful capture
and does not mark the original memory work complete. Failures do not create a
required-read debt or prevent a native session from ending.

## Manual Credentials

`keyring put` and `keyring verify` default to a dry run; with `--apply` the
secret comes from a hidden prompt or `--stdin`. They store and check entries;
they do not unlock a keyring. See the [keyring guide](../src/anamnema/guides/keyring.md).

## Pinned Model Downloads

When an allowed model download is interrupted, the installer keeps the received
bytes privately, under a name tied to the complete resource pin. Repeat the same
install command with download permission to resume from that offset. A server
that ignores the Range request causes a fresh transfer, not an append of the
whole artifact. Only the complete pinned size and SHA-256 can be published;
existing published files are never silently replaced. Transport errors report
their category and retained progress; invalid ranges and corrupt pins are
rejected. See [download recovery](RESOURCE_RECOVERY.md) for the contract and tests.

## The Finishing Chain

```sh
anamnema finish --finish-config FILE --config SETUP --archive-config ARCHIVE --memory-config MEMORY
```

The configured installed command runs entity linking, stale-card rebuilding,
pending naming rounds, the activity links advice notes are owed (`link-concepts --pending`),
unjudged lessons and held-briefing rebuilds. Stage failures
are recorded and independent later stages continue; a failed chain exits nonzero.
A stage reporting partial work or a failed call is failed even if its process
exits zero. `link-concepts` reports `status: partial` and exits 2 when a model
batch fails or leaves notes unjudged, so these failures also reach the chain's
saved and returned `failed` list.
Failed child diagnostics are bounded and retained only in the private run file;
the returned/printed record reports `diagnostic_kept`, not the diagnostic text.
Replacements are delivered through the briefing-refresh prompt hook and retain
required-read debt. The installer sets up the timer `anamnema-finish.timer`:
every three hours, day and night (00:20, 03:20, 06:20 and so on, up to 10 minutes of
random delay), catching up after the machine was off (`finish_timer.json`). No work
waits for a night the machine may not be on, and a capture's own advice notes do not wait
for the chain at all: the capture worker places them in lessons right after the capture.
The chain does not automatically plan new transcript windows: `batch-window` remains an
explicit operation over closed, prepared inputs.

Versions up to 0.2.0 called the chain `nightly`: the command `anamnema nightly`, the option
`--nightly-config`, the timer `anamnema-nightly.timer`, the profile fields `nightly_file` and
`nightly_policy_file`, the recall deployment's `nightly_config` and the timer's receipt
`nightly_units.json`. The old command and option are gone. After upgrading, run
`anamnema install --profile "$C/installation.json" --apply` once: it checks every file first,
refuses a name set twice to different values without writing anything, then renames the old
fields and the receipt in place, and disables and removes the old timer and its service before
installing `anamnema-finish.timer`, so the two never run together. Until then every command that
meets an old name refuses it and says so; `--dry-run` lists the renames and writes nothing. The
lock files keep their old names, so a pass of an older version and one of this version never run
at once.

### Check, stop, change and run it

With the worked example's folders (`$C` is `~/.config/anamnema`):

```sh
systemctl --user list-timers anamnema-finish.timer     # when it ran and runs next
journalctl --user -u anamnema-finish.service -n 50     # what the last runs printed
systemctl --user stop anamnema-finish.timer            # stop it until the next login
systemctl --user disable --now anamnema-finish.timer   # stop it for good
systemctl --user enable --now anamnema-finish.timer    # start it again
systemctl --user start anamnema-finish.service         # run it once now, as the timer does
```

Running it by hand outside systemd takes the same arguments the timer passes:

```sh
anamnema finish --finish-config "$C/finish.json" --config "$C/setup.json" \
  --archive-config "$C/archive.json" --memory-config "$C/memory.json"
```

To change the schedule, copy the packaged `finish_timer.json` next to your configuration,
edit it and name the copy in the profile's `finish_policy_file`, then run `anamnema install
--apply` again. Its fields: `unit_name` (the unit's name without `.timer`), `on_calendar` (a
systemd calendar expression; the default `*-*-* 00/3:20:00` is every three hours at twenty
past), `randomized_delay_seconds` (a random wait added to each start, so machines do not all
start at once), `persistent` (`true` runs a start missed while the machine was off as soon
as it is on again), `timeout_start_seconds` (a run longer than this is stopped),
`command_seconds` and `max_state_bytes` (the installer's own bounds). `anamnema uninstall`
removes the timer and its service with everything else.

## Verification

`anamnema install --apply` ends with its `verify` stage: databases, models,
services, authenticated health, hooks and timer. On a clean Debian 13 machine the
installed system passed ordered processing, replay after interruption, finishing-chain
registration, the real-model finishing run, a source-backed correction and the
card and briefing refresh. Nothing here changes a live service without a
configuration file and an explicit `--apply`.
