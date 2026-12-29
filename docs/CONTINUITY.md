# Claude Continuity

How Anamnema keeps a Claude Code session continuous: capture at the end of each
turn, required reads, compaction snapshots and their archive sync. On a clean
Debian 13 machine with Claude Code 2.1.330, the installed hooks passed identity
reads, final-turn capture, compaction, briefing delivery and cleanup after a
killed session.

## Capture Scheduling

Explicit capture scheduling uses a private, bounded queue separate from the
required-read journal. A Stop payload may precede its final transcript record:
stage only expected sanitized marker values and native source coordinates, never
provisional notes or invented archive identities. A worker waits within configured
bounds for verified last-turn records, then calls the existing capture writer.
PreCompact/SessionEnd capture uses the current stretch as a backstop. Failed or
unflushed requests stay pending with visible errors; no success is inferred from
starting a child. Completion requires verified archive-backed storage/placement.

The queue journal commits atomically under a short lock. One separate worker
lock serializes execution while allowing new events to enqueue; network work
must not hold the queue-journal or continuity-session lock. Death before a
completion record leaves the request pending and replay uses the same note IDs.
Queue ownership, native fields, paths, permissions, capacities, wait/deadline
bounds and result history are explicit configuration. `anamnema install`
registers the hooks and starts the watcher. A capture outage never creates a
required-read Stop gate.

`anamnema capture-events hook --deployment FILE --event stop` previews bounded
native JSON from stdin without queue/store writes. Add `--apply` to enqueue;
`precompact` and `end` select their matching native events. Stop without genuine
markers creates no request or queue directory. The native payload must name an
absolute cwd, any project the session works in, and an allowed transcript root; it
never chooses the assistant or credential selectors. Apply errors emit visible
`systemMessage` context and exit successfully without a blocking decision, keeping
capture separate from explicit read debt. Enqueue success means queued, not stored.

`anamnema capture-events drain --deployment FILE` defaults to read-only status.
Add `--apply` for one foreground drain, or `--apply --watch` to poll for new work
within the configured worker runtime bound. Each due request is attempted at
most once per drain pass. Watch retries transient failures after configured
backoff within that runtime, and polls again on worker-lock contention. Later
requests can proceed past a failed one. Configuration changes or exhausted
attempts move exact requests to a separate terminal-failed list, not pending.
Nonzero failed counts produce a nonzero CLI
exit status. `status --deployment FILE` reports pending job IDs, event names,
attempt counts, safe error categories and bounded completion summaries.

`retry --deployment FILE --job ID --reason TEXT` previews an operator retry;
`--apply` moves a terminal request back to pending after its original sources or
configuration have been repaired. `--accept-config-change --apply` explicitly
clones it with current configuration while retaining the original failed request
and the same pinned event range. No automatic retry silently changes its scope.
Terminal records have their own configured quota and share the journal's byte
limit. If that finite capacity fills, the error is explicit and no exact request
is dropped.

`anamnema capture-events archive-failure --deployment FILE --job ID --reason TEXT`
previews one terminal request without opening the keyring or database. `--apply`
sends its complete input and failure state to the memory service the deployment's
`service_config` names; the service keeps it, for the assistant its bearer belongs to, in
its own capture-failure collection (never a native archive collection), reads the full
document back, and answers with its checksum. Only on that exact checksum is the unchanged
local failed entry removed. The queue lock does not span network work. With the service
down, a refused or different copy, or a changed local entry, the request stays queued as it
was, the command exits 2, and nothing new is queued about its own delivery. A concurrent
pending retry is never removed. Distinct terminal versions of the same retried job have
distinct archive identities. Repeating a completed archive operation does not add another
history entry or claim capture succeeded. A deployment without `service_config` is refused
before anything is sent. This is operational failure preservation, not a
retention/deletion policy for raw conversations.

The foreground hook parses the bounded transcript to pin its event. Its
registration timeout is `hook_timeout_seconds` from the queue policy (10 s); a
regression test runs the real translator on a 300 MiB transcript and requires
each event below `hook_budget_fraction` of that timeout (half by default). On a
clean Debian 13 machine, with a 300 MiB transcript: Stop 1.67 s, PreCompact
1.56 s, End 1.56 s.

A card grows in the dialogue. When the capture deployment
names `growth_judge_config` (a native judge deployment, as for briefings), a captured
`fact(<name>): ...` line is judged, in one call per turn, against the owner's words of
that turn and the lines of the card it names: a fact the owner did not say stays a plain
note; a fact a line already holds is a repeat under that line's first sound note, which
the undo of `anamnema unmerge` removes again; anything else joins the card by its rating,
the other lines untouched, the card staying current and owed a rewrite (the finishing chain
gives it). A name with no card gets one when the judge calls it a person, place, company
or machine (`config/growth.json` `kinds`), not for a person named by one word; a card named
by a first name takes the surname when the judge reads the same person, the old name kept
as a spoken name. A shared or unknown name, or a secret, reaches no card, and a failure
leaves the note stored and plain. `anamnema capture --growth-judge-config FILE` does the
same by hand. The card footer asks for such lines.

The hook starts no child and no service: the watcher
(`anamnema capture-events drain --apply --watch`, installed as a user service)
does the work. `capture_installation` builds all three hook commands and the
matching watcher unit from the same deployment and queue policy, and
`anamnema install` starts and verifies the watcher before it registers the hooks.

Deployment JSON explicitly names `instance`, `state_root`, `cwd`,
`transcript_roots` and the nonsecret setup `config`; optional `archive_config`,
`memory_config`, `search_config`, `speech_config` and `capture_config` select
complete public policies. Credentials remain in the project keyring. An explicit
`--queue-policy` replaces the complete packaged `capture_queue.json` limits and
native-field policy. Pending requests pin the normalized deployment/configuration;
changes are reported, not silently reinterpreted. Operational result history has
a configured count cap, not an archive-retention policy.

At enqueue the stable transcript supplies a pinned start boundary. Stop keeps
that turn open only until the next native user/compaction boundary, allowing its
own final record to flush later; PreCompact/End also pin the last observed record.
Anchors contain source identity and physical line to distinguish exact duplicate
records. The child receives the same structured pin, not a moving last-turn or
current-stretch query. Later prompts and summaries cannot move its range.
Changed/trimmed anchors are a visible refusal, never a guessed fallback. A truly
empty observed stretch is explicitly pinned empty.

Only hashes of expected sanitized marker values enter the request. Transcript
records must supply matching multiplicity before storage. The worker runs the
installed capture CLI with bounded output/deadline and checks its selected-source
digest against preparation before recording completion. A later prompt or changed
source selection cannot be counted as that request's success. Process death
before queue completion leaves pending work; idempotent insertion and placement
handle retry after already-committed graph work. Reserved orphan atomic-write
temporaries are recovered only under the journal lock with an explicit bound.

## State And Ownership

A deployment configuration names one assistant instance, an absolute private
state root and explicit identity files. Claude payloads supply the native
session, never the owning assistant. Instance and session isolate every managed
directory. Source identity files are read only; only managed copies can be
removed. State and content have configured private modes and bounded sizes.
Symlinks and corrupt/foreign state fail visibly. Concurrent invocations refuse
a busy per-session lock; callers may retry rather than overwrite state.

An immutable managed content file is published before one atomic session state
record refers to it. That record holds required reads, the staged snapshot,
its applied flag and the latest acknowledged snapshot reference. The retained
spool is separate from the active journal.
Pending-read acknowledgements and the clearing of an applied snapshot are
committed in one state replacement. An acknowledged snapshot is first published
durably into a separate private per-session spool. The active journal keeps only
its latest acknowledged reference, not an ever-growing list. A stop between spool
publication and journal commit can repeat the same acknowledgement safely.
Temporary files are removed on failure. Cleanup removes only unreferenced managed
content; acknowledged snapshots remain until verified archive sync.
The configured spool item bound is checked before accepting a new staged
snapshot. A full spool refuses staging visibly without creating a Stop gate or
dropping retained snapshots. Legacy journal spools migrate without discarding
content; an over-limit legacy backlog needs archive sync before new staging.

## Required Reads

The first observed SessionStart, including resume or compact, merges identity
into a managed JSONL document with a fresh nonce only on its last line. Context names the file and
acknowledgement marker, not the nonce. An exact acknowledgement line in the last
assistant message settles the read. Repeated starts and resume retain outstanding
tokens and reissue their instructions instead of rotating or forgetting debt.
Already settled reads are not re-created by a repeated event for that session.
No actual read or comprehension is asserted from acknowledgement alone.

`anamnema continuity require --session ID --producer briefings --key SUBJECT
--file FILE --continuity-config FILE` registers an existing derived briefing (or
another explicitly named read producer) without generating it or modifying the
original. The managed copy ends in the same read-token format as identity.
Trailing source `read_token: ` lines are removed only from the managed copy,
including repeated stamps separated by blank lines, before adding its one active
JSON token. A token-only file creates no debt. Other content and unstamped
whitespace remain unchanged. Repeated registration of the same cleaned body for
the same producer/key retains its
outstanding token. A newer derived version supersedes that key's unread copy
atomically with a new token; old proof cannot satisfy the new version. This is
current-derived-document behavior, unlike an applied compaction snapshot, which
cannot be replaced before acknowledgement. Missing sources or a full pending
queue fail before creating debt. Identity is reserved for SessionStart. The
command returns read instructions, not a claim of native announcement or briefing
generation. SessionStart reissues all pending producers; Stop settles them
independently. An explicit registration can create a real read obligation before
the first SessionStart; mere hot registration without such content still cannot.
Existing development copies with both source and managed tokens are superseded
on their next announcement; a source-only token refresh does not rotate an
outstanding managed token. A new announcement after acknowledgement creates a
fresh obligation even if its body is unchanged.

## Compaction

### Producer Port Contract

The producer uses the speech attribution and sanitization
boundary, reset dialogue at the native compaction boundary, preserve explicitly
marked self-corrections, and omit private Recognition enrichment. Excerpts use
the reviewed UTF-8 cut algorithm, newest-first order and configured byte/file
bounds, including joining newlines. Header overhead is separate and bounded.

The producer must run only an explicitly configured fresh worker, outside the
session lock, with bounded output/deadline and private temporary inputs removed
on success or failure. Output must satisfy configured structural/image checks
before staging through the existing journal; applied unread snapshots cannot
be overwritten. Failures leave prior staged content intact. Native payload
translation and archive classification remain separate.

An explicit snapshot-staging operation validates the configured marker and exact
instance/session headers. Staging alone does not require a read: idle compaction
can occur before application. A compact SessionStart marks that snapshot applied
and issues its path and content hash. Stop requires the exact session/hash-bound
acknowledgement before clearing its active reference. A newer precompute replaces
an unapplied snapshot: that content was not shown to the session. Applied unread
content cannot be replaced; identical staging is retryable.
Repeated compact injection after acknowledgement does not invent a new read.
The worker must supply an actual semantic snapshot; missing, failed or malformed
output is never treated as a successful no-op PreCompact hook.

### Producer Commands

`anamnema continuity precompute --continuity-config FILE --session ID
--transcript FILE --trigger manual --worker-config FILE` explicitly runs the
producer and returns a staged-snapshot report. `precompact` takes the same
deployment/policy options, but reads session, transcript, trigger and cwd from
bounded native PreCompact JSON on stdin. Its cwd is the session's project, any
absolute folder; the worker, its folder and its model come only from the worker
deployment, so stdin cannot choose them.
Success emits `{}`; failures are visible and exit nonzero. Neither command
registers hooks or changes native settings.

The worker deployment JSON contains `executable`, `cwd`, `input_root` (absolute
paths), and optional `model`. The input root must be private and outside managed
session state. The latest eligible assistant model wins; otherwise the explicit
model or native CLI default is used. No settings file is inspected to guess it.
`--producer-policy` and `--speech-policy` accept complete public configurations.
Producer policy owns transcript/output/deadline/file bounds and native keys.
Worker arguments must retain the fixed security floor: print-only, Read tool,
hooks disabled, no persistence/browser, no project settings or resume flags.
This is a CLI contract, not an OS sandbox around an arbitrary configured binary.
In particular, inherited user permission rules can grant Read access outside the
input directory. Directory options precede the fixed options, and `--` separates
the final prompt from variadic arguments. JSONL records split only on physical
LF; raw Unicode separators inside JSON strings remain part of that record.

Both worker pipes are drained under a combined byte bound and whole-run deadline;
failure kills/reaps the owned process group and removes private temporary inputs.
Worker output is withheld on failure because it can contain transcript material;
the error reports transport class or exit status. No network/model call holds
the live session lock. The producer stages through the same ownership/quota and
applied-snapshot protections as explicit snapshot staging. The transcript is
bounded and checked for changes before worker use, never modified or trimmed.
Genuine marked correction lines stay in this input; private incident-store
enrichment is absent. Without the worker `registry` configuration, a SIGKILL of
the parent or a power loss bypasses in-process cleanup and leaves the worker and
its input folder; with it, the next session start removes them (below).

On Claude Code 2.1.330 on a clean Debian 13 machine: SessionStart required the
identity read, the assistant read and acknowledged it, and Stop capture reached
the graph. A real `/compact` invoked the producer, the snapshot was applied at
the next SessionStart, and the assistant read and acknowledged it with no debt
left. A source-verified briefing was built, delivered and acknowledged. The
native judge's answer contained no instruction-file marker. With the registry
configured, the worker was killed together with its parent and the next
SessionStart removed its input folder and recovery record; no worker, record or
temporary directory remained. The finishing chain's replacement briefing was delivered by
the `briefing-refresh` hook, with no reads left owed.

### Registered Worker Recovery

Optional `registry` configuration is shared by continuity, snapshot workers and
native judges. It names an absolute private records directory, explicit cleanup
roots and bounded record reads, scan count and lock wait. A unique intent is
written before launch under a registry lock. A separate executable launcher
checks its expected parent identity, arms Linux's parent-death signal, rechecks
the parent, records its own PID/start time and execs the worker. No Python runs
as a `preexec_fn` in a forked threaded process. Start and wait must remain in the
same thread for the worker's lifetime.

Snapshot intents remain until their per-invocation inputs are removed, not just
until the worker is reaped. Judges receive evidence on stdin and register no
cleanup folder; their configured working directory is never deleted. At
SessionStart, the sweep checks uid, private regular-file permissions, boot and
process start time. Live parents are skipped; reused PIDs are never signalled.
Folder removal rejects parent traversal and walks directory descriptors without
following links, including the root and its ancestors. Failed removal retains
the intent for retry and is not reported as success. Errors do not gate the
session, and logs contain counts rather than input text.

This protects registered direct workers on the tested Linux profile. The tiny
interval between creating inputs and recording intent can still leave an
unregistered folder after abrupt death. The sweep ends the worker's whole
session, including processes it started that moved to another process group or
outlived it: the worker leads its own session, its descendants keep its PID as
their session ID, and Linux never reassigns that number while any process
still uses it, so every member of that session is the worker's own. Each
member is signalled through a pidfd and only after its session, owner and
start time are checked again, so a member PID reused after the scan is never
hit; a worker PID now held by another process is never signalled. The record
is released only once the session is verified empty within a bounded wait;
otherwise it stays and the next start retries. Processes that leave the
session with their own setsid are outside this boundary.

## Commands And Failures

`anamnema continuity start --continuity-config FILE` and `stop` consume bounded
Claude event JSON on stdin and return native JSON. The configured event name
must match the invoked command. Start adds context; Stop blocks while explicit
reads remain owed, once per turn: when `stop_hook_active` is true the turn already
continued for that block, so Stop answers with a `systemMessage` naming what is still
unread and lets the turn end. The debt is not dropped: it stays owed and the next turn's
Stop blocks again. A read that cannot happen (a denied permission, a missing file) would
otherwise keep the turn looping and spending tokens without end. A failing gate follows
the same rule, even when its own policy or configuration cannot load: Claude's
`stop_hook_active` is read from the input before either, under a fixed 64 MiB ceiling no
policy may raise, so it blocks once, then reports. Files remain available and actionable.

`anamnema continuity snapshot --continuity-config FILE --session ID --file FILE`
stages an explicitly supplied snapshot without invoking a model or touching a
native transcript. Configuration contains `instance`, `state_root`, and
`identity_files`; `--continuity-policy FILE` can replace the complete packaged
nonsecret policy. No user paths, identity contents or service accounts are
inferred. Native settings are neither read nor changed by these commands.

The critical identity entries live in the store and reach a session through a boot file. `anamnema identity add --instance ID --file PATH --entity NAME --text
TEXT` adds an entry about one live entity; `drop --id UUID --reason TEXT` takes it out, kept
with why; `export` only writes. Every change rewrites the file at once from one read of the
store, so it never lags by a forgotten export. The file is JSONL: a header with schema,
instance, the store revision, the count and the sha256 of the lines, then one entry per line.
An export older than the file never replaces it; the previous good file is kept as
`<file>.prev`, and `<file>.stale` marks a failed export until the next one succeeds. List the
file in `identity_files`: session start checks it against its header and reads the previous
good copy, saying so, when it is damaged, and says when it is stale. The path is the
instance's own and always explicit.

Every handler logs success/error to stderr without content or tokens. Start
errors add visible context. Missing identity sources or a missing staged snapshot
do not invent read debt or persist an error-only Stop gate; an existing required
read or applied snapshot remains owed. Stop before the first observed start has
no inferred debt, allowing registration into already-running sessions. An
identity-source failure does not prevent an available snapshot from being applied.
Corrupt/unavailable managed state still fails visibly rather than being reset.
Retrieval does not run in these handlers and cannot cause a required-read gate.
Retrying start after source repair creates the previously unavailable identity read.
State paths must have no symlink ancestors. Anamnema runs on Linux (Debian 13).

`anamnema recall-hook` runs on UserPromptSubmit: it reads the native JSON on stdin
and brings related notes into the conversation. A message under `min_prompt_words`
words of its own (quoted or pasted text not counted), or one starting with `/` or
`<command-`, brings nothing. With the deployment's
`state_dir`, each session keeps its own state, as in a note already brought
in the session never comes again; a message still on the last subject (its question
vector at least `same_topic_similarity` close to the last one) brings nothing; all
prompts share one budget of `session_characters`, a line going whole or not at all;
and a search that got no answer (the service unreachable or late) is kept, at most
`missed_kept` at once. Every waiting search is tried against the next answered
prompt, its notes shown only while that prompt is still on its subject
(`missed_similarity`), and then leaves the queue; one that fails again stays, up to
`missed_retries` tries, and the prompt's own notes still come.
With `dialogue_messages` and `dialogue_characters` above 0 in `recall_hook.json`, the
search weighs the owner's request (`request_weight`) with the last messages of the
conversation, so a short reply such as "go on" still finds its subject. While the briefings
the session holds fill their share of the context, no notes are pushed. A message from
another session brings no briefing carried over a compaction. A message starting with one of
the `skip_prefixes` (a skill's body, an image notice, a continued session's summary) brings
nothing. With `subject_extras` above 0 in `retrieval.json`, a search adds up to that many
notes found by the question's subject words to its first page, past the same floors.
`anamnema result-hook` runs on PostToolUse and PostToolUseFailure with the same
deployment file: after a failed call it reads the lines of its error and output that
name a failure (`markers`, from the last `result_characters`), after a call that
succeeded only a command's separate stderr, and brings the notes close to them, at
most `max_notes`, sharing the session's state and budget (never a note already
brought; the same failure again brings nothing). The tool's text only chooses the
search; none of it reaches the context. Without `state_dir` it adds nothing.
With `failure_advice` on in `result_hook.json` (off by default), a failure first brings the
lessons of the activities its text names that the session has not met yet, through the
`/v1/advice` route with `failure`; they take places from the notes, and the same failure
again brings neither.
`anamnema briefing-refresh` runs
on the same event and delivers a rebuilt briefing ([BRIEFINGS.md](BRIEFINGS.md)).
`anamnema action-hook` runs on PreToolUse with the same deployment file: for any
tool but a harmless read it brings every admitted lesson that fits the action,
chosen by fit rather than a fixed count and, when the service runs a condition
check, only those whose route condition holds ([MEMORY.md](MEMORY.md)), within a
5-second hook timeout. An outage is a visible notice and never blocks the tool.
In `action_lessons.json`, `near_road` false leaves out lessons that come by nearness alone,
`concept_turns` true gives each concept that fits the action its turn before a second lesson
of any concept, and `query_characters` above 0 searches with at most that much of a command.
`anamnema review-hook` runs on Stop with the same deployment file and the briefing
refresh deployment (`--briefings`). When the assistant's last message
calls a memory line brought in the session stale or wrong (a `stale_words` phrase and a
`stale_memory_words` word in a sentence of its own, not in quotes or code), the notes
closest to what it said are put on a page to settle now. The page also holds the
lines of the last `stale_card_reads` cards brought whose notes are close to what it said; the
cards are read only when the message flags something. The suspect notes of the
briefings the session holds join a to-check list, and an entry is settled once its
note was checked after it was queued, or is gone. Every `review_every_turns` turns of
a session (a review stop), unless a job the session launched is still running or the
turn answers the owner's go, the next `check_batch` entries and up to `review_notes`
rules, failures and principles brought to the session go on a page to check against
their sources. A note waiting on the list is delivered by the recall and failure hooks
marked `IN DOUBT, not checked yet (why)`, so it is not taken for a fact. Each page holds the turn open once, with a pointer to its file and the
housekeeping line; a turn already held open is never held again. `anamnema flag
--note ID --reason TEXT` queues a suspect note, and `--defer` sets
its open entries aside with a reason when its source cannot be read now.
With `oddity_report` on (the default), a review stop
also asks what the memory did oddly since the last one: an outdated note delivered, a card
about the wrong person, a concept firing on the wrong action, a briefing missing the
obvious. `anamnema oddity --kind KIND --what TEXT [--note ID]` appends
each as one JSON line to `oddity_log_file` in the deployment's state folder (append-only:
nothing written is rewritten), and the reply lists them under the line `Memory oddities:`; nothing
odd stays silent. The report shows where the memory does not work yet; turn it off with
`anamnema config set turn_review.json oddity_report false`. `anamnema oddities` counts them by kind and ISO week,
newest first, so a pattern shows over time. Kinds are an open list.
At a review stop, when an unconfirmed proposed concept fired since the last review,
a page lists every unconfirmed proposal (the fired ones first with the action that
fired them, at most `concept_review_limit`); the fired ones shown are owed a decision,
and until each is confirmed, fixed, merged or dropped the turn end is held again, a
turn already held included (a partly answered page had let the turn
go). A decision is read from the store: the proposal gone, confirmed, or changed.
`anamnema window-hook` runs on SessionStart after a compaction (`compact`) with the
same deployment file: the compaction took the brought notes out of the context, so
the session's notes, context spent, last subjects, concept-road counts and the cards
brought start over, while the concept review owed and the searches still missed are kept.
With `start_kinds` in `window_hook.json`, every session start (not only a compaction) brings
the project's best `start_notes` open notes of those kinds, through the service's `/v1/start`
route, ranked by note priority in the project's group. With `placement_kinds` and
`placement_hours`, it also names the notes of those kinds older than that which sit in no
lesson yet.
The first time an entity's name or spoken name appears in the context window, in the
owner's prompt or in the assistant's own action (its `mention_fields`), the prompt and
action hooks bring its card's page one through the service's `/v1/mentions` route, with
one footer saying how to settle a stale line or move one; each line names the day of its newest note.
Names match as whole words; a name of four letters or fewer only in its stored case, and a
bare number never. A name several entities share brings one line asking who is meant; an
unconfirmed entity, or a card whose rebuild is pending, brings nothing until it is ready.
An entity of a type in `uncarded_types` (`entity_linking.json`, empty by default), such as the
assistant itself, never brings a card.
A name the owner writes always brings its card, even in a prompt too short to search;
the assistant's own actions bring at most `mention_cards_per_message` cards at once and
`mention_cards_per_window` in the window. A card that cannot come never fails the hook.
`anamnema install` registers them all. The tool hooks rest `retry_seconds` after the
memory service failed, so an outage costs one wait; a prompt never rests. Each hook
answers in every folder Claude works in: the deployment `cwd` is where the services
and workers run, not the one project the memory serves. The clean VM test of 0.3.0
found recall, capture and compaction silent or blocked in every real project while
the hooks were tied to it.
Inside a sub-agent (the hook input names one with `agent_id`) this hook and `result-hook` stay
silent: a sub-agent starts fresh, with the task it was given and nothing of the memory.

What the memory sent is visible (the turn line, delivery log, `turn`, `loop-check`, `usage`). Every road writes one row per delivery to the session's delivery log
(`<session>.deliveries.jsonl`, 0600, beside the hook state): the prompt's notes with those the
session budget held back (`omitted_for_budget`) and those left out as faded, the lessons shown
before an action, the notes after a failing tool, and each briefing delivered by `brief-ask` or
carry-over. At each turn end the Stop hook prints one line in the owner's chat, in yellow like
the receipts below (its `systemMessage`, never given to the assistant): the notes, lessons, cards and briefings sent
since the line before, the tokens of notes this turn and since the compaction against the
session budget, what was held back or faded, the searches still waiting, and each compaction
rebuild that started or ended; a turn in which the memory sent nothing prints nothing.
Each delivery also shows at once, under the message or tool call that brought it, as that
hook's `systemMessage`: a receipt such as `memory: brought 2 notes, 1 card`, in yellow, counted by kind
from the delivery-log rows and entity cards that one hook run recorded, never the content. Each
row a run writes carries the run's id (`run`) and each card it brings is named in the run's own
list, so two hooks of one session that overlap never count each other's deliveries. A
note or card already brought in the session is not brought again, so it is not counted again;
a run that brought nothing, or a recall that failed, shows no receipt, and a failure keeps its
own notice, with the receipt after it when part of the run did arrive. The subject reminder
that comes with every message is not counted. A client may not show a message from a hook
before a tool runs (Claude Code drops it on an allowed call), so when the call has a
`tool_use_id` the lessons' receipt is held for it (`<session>.receipts.json`, 0600) and shown by
`result-hook` after the call, on success or failure.
Everything the memory says on the owner's screen has that one yellow. A hook's own message,
a failure notice included, is coloured where the command prints its answer. The lines the
assistant writes for the memory (`Memory oddities:` with its items, and `memory housekeeping
performed`) are coloured by `anamnema display-hook --state-dir FOLDER` on Claude Code's
`MessageDisplay` event, which changes only what is drawn: the transcript and the assistant's
copy keep the plain text. The first ordinary line after a list is drawn as usual, text in a code
fence is never coloured, and any problem leaves the original text. It colours the interactive
terminal only, because a `claude -p` or SDK run would carry the colour codes into its result. The
client draws the original text in its verbose view.
`anamnema turn --session ID --deployment RECALL.json [--back N]` shows what stands behind a
line: one message's rows by road, each note with its text. When the recall deployment names
`loop_reports`, the window hook starts `anamnema loop-check` detached for the window the
compaction closed (with the deployment's `memory_config`, which `loop_reports` requires, and its output in a 0600
`<session>.loop-check.log` beside the reports): the checks made, the lesson notes added, and the corrected or lesson notes
delivered after they were made, with outdated or wrong ones delivered listed apart, written as
one record; `loop-check --day D` makes a day's record over every session by hand. A check of a
handwritten note is flagged for a human, since a check does not name who made it. When the
recall deployment names `log_file`, each hook run appends one line (its context size and time,
or why it was skipped or failed), and `anamnema usage --log-file FILE [--day D]` counts a day of
them; extraction windows keep their metrics in the batch journal instead.

See the [official hook protocol](https://code.claude.com/docs/en/hooks) for the
context-only SessionStart and blocking Stop envelopes.

## Snapshot Archive Sync

`anamnema continuity sync --session ID --continuity-config FILE` defaults to a
read-only local preview. It does not obtain credentials, reach the memory service, create
state directories, migrate journals or delete files. `--apply` sends each snapshot to the
memory service (`--service-config`, with `--config` and `--archive-config` for the bearer):
the service keeps it for the assistant its bearer belongs to and reads it back, and then
settles the session's pending snapshots against its archived summaries. The client never
opens the archive. `--snapshot-archive-policy` selects the batch policy. Snapshots use their
own collection in the archive database; they are not native compaction summaries or
extraction dialogue.

Sync copies a bounded set of immutable spool files under short session locks,
releases the lock before network work, and sends each one under its own identity (a
digest of assistant, session and content, which the service recomputes and refuses when it
differs); the service inserts only if absent and reads back exact text, hashes and
assistant/session ownership before it answers. Only files the service answered as verified,
unchanged here, are removed under the session lock. Service outage, mismatch, interruption
or concurrent change retains the local copy. Retry is idempotent;
one verified file can be removed while a later failing file remains retryable.
Malformed local spool files are retained and listed by basename in `refused`;
scanning up to the configured spool capacity lets later valid files fill the
upload batch instead of repeatedly stopping at the same corrupt entry. Session
journal/lock failures and archive outages still fail visibly. A refusal needs
operator repair; it never authorizes deletion of unverified content.
Spool copies preserve the original managed snapshot's modification time for
provenance. Existing development spools may retain only their previously stored
timestamp; no older missing timestamp is invented. After upload, sync also tries
a configured bounded batch of pending snapshot pairs, including when no local
spool files remain. Only an independently verified native summary of the same
assistant/session inside the configured time window can pair. Multiple current
candidates become ambiguous; none stays pending until the session's archived
summaries advance past the window, then becomes unpaired. Wall-clock age never
expires a pending snapshot. Counts/bytes above the configured bounds fail rather
than turn a truncated set into a false unique match. Invalid or timezone-naive
summary dates keep the session's pairing pending; `repair_required` identifies
the owned summary records and `blocked_snapshots` counts the affected batch.
An invalid date cannot safely be assigned to a smaller window; manual archive
repair is required, and UTC is not guessed. Pairing failure returns a separate
`pairing_error` beside completed upload/removal counts, with `pairs` null; it
does not imply that completed removals were rolled back. Pairing describes the
summaries currently archived, not proof that no
later import can contain another candidate. Snapshots remain distinct from the
native summaries they reference.
