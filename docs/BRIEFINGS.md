# Briefing Builds

A briefing build resolves typed owned selectors, verifies attributed archive
sources, prepares bounded sanitized batches and sends each to a fresh tool-free
`NativeJudge` (a Claude Code worker) over stdin. On Claude Code 2.1.330 on a clean
Debian 13 machine, the judge received its prompt on stdin and answered in the
required structure, and no instruction file leaked into its answer; a
source-verified briefing was built, delivered as a required read and
acknowledged ([CONTINUITY.md](CONTINUITY.md)).

`BriefBuilder` uses strict schemas and short labels. Unknown citations drop the
whole claim; failed batches remain unread. Combining partial reads preserves
explicit accounting of lost citations. Unknown selectors, missing answers and
worker errors cannot produce a ready status. A failed or partial build remains
inspectable in an owner-only content-addressed bundle, with all pages and review
details durable before the manifest commits. Bundle read-back verifies ownership,
filenames and checksums independently. Building never corrects or votes on notes.
Source failures are per-note: affected notes remain unread, healthy notes still
reach the model, and even an all-unavailable build saves an inspectable failed
report without calling a model. A note whose source cannot be opened is a gap, like
a note the judge passed over: the review names it, and the briefing is still ready
while all its gaps together stay within `passed_over_share` of the notes read
(0.2 in the packaged `briefing.json`). Above that share it is partial.

The deterministic renderer retains whole claims across pages. Contradictions
and open points stay on the first page even when that exceeds the estimate;
oversized pages are reported. Token counts are estimates, not tokenizer results.
When the first page is over its size target, one condense call rewrites it
denser (`briefing_condense.py`). Each condensed
claim names the draft claims it carries (`d1`, `d2`, ...). Only a claim whose
every citation the draft already had is accepted, and only an accepted claim's
`carries` count: a dropped claim written with a kept claim's text carries
nothing. Every draft claim no accepted claim carries goes to the further pages,
never away, even when a kept claim cites the same note. Notes the condensed page
no longer cites are listed as left out for size. A failed condense is an
integrity problem (partial) and the draft first page is kept. The bundle
metadata says `condensed`.

`BriefStack` reserves a page's estimated tokens before registering its required
read with `Continuity`. A failed announcement leaves a visible reservation;
replay never charges it twice. The hard ceiling refuses before creating read
debt, and the soft ceiling is reported as a warning. Only ready, checksum-verified
pages are deliverable. The managed copy is checksum-bound too, so a changed file
between bundle verification and copying is refused. Dropping a page frees its
future holding budget, keeps its archived files, and cannot discharge an existing
read acknowledgement. Explicitly delivering that same page again reserves it
afresh; an already owed proof remains the same, while a previously acknowledged
page gets a new required-read token. An accepted reservation may replay even if
the current policy ceiling has shrunk; the over-ceiling condition is reported,
and new reservations remain refused. Empty pages are controlled refusals before
state or debt. Token estimates are recalculated from verified page byte sizes
using the current density policy. Stack inspection creates no state. These estimates govern
held pages, not the complete native context token count.

## Commands

`brief-ask --session ID --subject "WORDS" [--under BRIEFING] [--refocus]` turns a subject
in words into a briefing. On an installed machine the instance, the deployment, the
briefing and stack roots and the continuity configuration come from the installation; each
can still be given (`--instance`, `--deployment`, `--briefing-root`, `--stack-root`,
`--continuity-config`). The memory service resolves the subject and composes the briefing on
its own judge, for the assistant its bearer belongs to; only the subject and the selector
keys are sent. The session's stack, its subject and delivery logs and the briefing's files
stay on this machine. The service
turns the words into selectors: the notes at least `min_similarity` close in meaning (at most
`max_notes`, `config/subject.json`), plus the topic groups and concepts holding at least
`min_hits` of them and at most `max_holder_notes` notes, never a facet group. A subject with no
close notes builds nothing and says "nothing stored yet". When a ready briefing the session holds
already accounts for every close note (cites it, or read it and judged it off its subject, citing
at least one), nothing is built and that briefing is named; when it keeps them on a page not
delivered yet, that page is named; `--refocus` builds anyway. Otherwise the briefing is built in
the call and its first page delivered into the session's stack as a required read; `--under`
records the briefing it narrows. Each briefing records the notes each page cites, the notes the
judge itself left out as off its subject (never one it skipped, one lost in combining or one cut
for size), and its parent, which is what the guard reads. Every request is logged in
the deployment's `state_dir` (`<session>.subjects.jsonl`) with the owner's message it came at;
`subject-report --session ID --deployment RECALL.json` counts requests by outcome. With no job runner on one machine, the build runs in the call.

The prompt hook asks the subject question at the owner's first
message of a session, the first after a compaction, and every `reminder_every` messages after it:
one line naming the briefings held (when the recall deployment names its `briefing_root` and
`stack_root`) and the `brief-ask` command. "Same" costs nothing. Each question shown is logged
as an exposure with its message, so `subject-report` counts the questions no request followed.

`brief --request FILE --briefing-root DIR --instance NAME` validates a bounded
JSON request with `subject` and typed `selectors` without opening infrastructure.
Explicit `--apply` has the memory service compose it on its own judge, and the pages are
saved under `--briefing-root` here; the client opens no store. A failed or partial result
returns nonzero and retains its bundle. This is generation, not delivery.

`briefing read` verifies a stored bundle and returns its page path and metadata.
`briefing status` inspects a session stack without creating anything. `deliver`
and `drop` default to read-only previews; explicit `--apply` changes the stack.
Session operations require explicit continuity configuration, stack root and
session identity; the assistant must match that deployment. Delivery returns
the managed required-read instruction, never the nonce itself.

`brief --rebuild BUNDLE` refreshes that immutable bundle's declared subject and
selectors. An unchanged ready note snapshot under the same briefing, speech and
judge policy reuses the verified bundle without another model call. A changed
snapshot is regenerated only past the rebuild threshold
(`config/rebuild.json`): more than `min_changed_notes` notes, or more than
`min_changed_share` of the notes it was built from, added, gone, or added, checked or
rewritten after its build started (each build records when it started). Below the
threshold the bundle stands and the result says what changed (`behind`); the finishing chain
pass records it, and the next prompt in each session holding it says once that it is
behind, with the count. A different briefing, speech or judge policy, a record that
cannot show what it was built from, and a failed or partial build always rebuild; old
bundles remain intact.

Past the read limit (`read_bytes`) a build reads the first notes and is still ready: its
header says so (`partial_warning`), and the notes it could not read are its `tail`, on
no page. When the same subject is asked again (`brief-ask` with the same words, or
notes all within what it was given), the tail is read by a briefing built under it, with
its question; a tail note a held build under it already took is not given twice.

`anamnema finish` rebuilds every bundle a session still holds; a changed ready
rebuild is recorded as that bundle's replacement (`briefing_refresh.py`). On the
next prompt the `briefing-refresh` UserPromptSubmit hook delivers the replacement
page through `BriefStack.deliver` (a new required read) and drops the old page.
It runs on UserPromptSubmit because SessionStart and Stop already hold the
continuity lock; a failure is a visible notice and never blocks the prompt.
`anamnema install` registers that hook and the finishing chain's timer (every three
hours, day and night, `finish_timer.json`); `anamnema finish --finish-config FILE` runs the same
chain by hand.

A compaction rebuilds the held briefings at once. When the
recall deployment names its `finish_config`, the `window-hook` at the compaction's
SessionStart records the session's held set under a generation named by the transcript's size
(a second start for the same compaction starts nothing; an earlier rebuild of the session still
running is marked replaced) and launches `anamnema rebuild-session` detached. Under the finishing
chain's lock, the job goes by groups: each held briefing travels with the held
ones asked under it (`brief-ask --under`). Every member is planned from the subjects first asked
behind it (a briefing keeps them as `origins`, so a rebuild never starts from the last rebuild's
grown selectors), each looked up again on the memory service as the store is now, so notes
added since come in. The job reaches the store only through the service (the finishing chain's
`briefings.service_config`, for the assistant its bearer belongs to); its records, requests and
bundle files stay in this machine's folders. A chain whose briefing stage names no
`service_config` fails the record with that reason.
A group in which nothing moved past the threshold stands, with its unchanged and behind lines. A
briefing with narrower ones is rebuilt as one page that keeps each subject as its own focus
(rebuild.json `question`); when that page is not ready, or leaves a member without one of the
notes found close to its subject, each member is rebuilt alone. A merged page replaces its
members in that session only, delivered once as a new required read; a member rebuilt alone
replaces its old bundle for every session that holds it, as a timed rebuild does. Nothing is
published when a later compaction's rebuild replaced this one or a member is no longer held.
When the subject cannot be looked up (the service or its encoder is down), each subject is rebuilt from
its first selectors and the record says `resolved: false`. The `briefing-refresh` hook says once
that the rebuild is pending, that it failed (also when its job ended without finishing), or
which briefings it left unchanged. The capture queued at PreCompact stores the window's marked
lines, so the rebuild reads what the capture worker
has stored by then.

After a compaction only the briefings on the last subject come back loaded. The compaction keeps the subject the last message was on; when
the recall deployment names its `briefing_root`, `stack_root` and `continuity_config`, the first
prompt after it compares each held briefing's question with that subject (through the service's
`embed_path`): the closest, and any other at least `carry_similarity` close
(`config/carryover.json`), are delivered again as new required reads; each other one stays held
as a title line (`unread_line`). A later message reaches an unread one by meaning, by
`carry_words` words found in that briefing and no other held one, or by a note it cites coming
back; it is then delivered with `reached_line`. Without a subject to compare, or when the encoder
does not answer, every held briefing comes back.

On a clean Debian 13 machine with a real Gemma notes model, a
source-backed correction advanced a card revision, the finishing chain rebuilt the
held briefing, and the prompt-refresh hook delivered the replacement page to the
Claude Code session, which then owed no reads.
