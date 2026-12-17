# Memory Storage And Retrieval

Storage, retrieval, semantic finishing and lesson orchestration are implemented.
On a clean Debian 13 machine with a real Gemma 4 12B notes model, the whole path
passed: 31 archived records, one extraction call, six notes, storage, placement
and replay, links, cards, naming, lessons and briefings, then search, source
lookup, a correction, check replay, a card revision and a briefing replacement.

Lesson orchestration is implemented. All lessons, history, concept and
episode links, and unresolved note marks of one judgement commit together. A stop
before commit leaves its notes pending; a lost response after commit does not
cause normal replay to judge them again.

## Ownership And Stores

MongoDB remains the authoritative archive and immutable extraction store.
Neo4j is the derived memory graph.
Every graph operation carries an explicit assistant instance. Notes, checks,
groups and passage pieces use project-owned labels and stable identities.
An existing note is never overwritten by an extraction replay. Corrections
are explicit, accountable events; replaying one check must not count twice.

Graph connections are direct localhost Bolt connections selected by setup,
with the username/password in the project's configured Secret Service keyring.
No production host discovery, credentials-file fallback or remote proxy.

## Preserved Algorithms

### Subject Naming Contract

Subject naming derives a short identity/activity label from the note and verified
source rows, never a new factual claim or a replacement for the note. Unknown
subjects stay empty and non-searchable. The source's word-boundary length cap,
missing-label reporting and note-first/source-only-for-disambiguation rules are
retained. Public generation uses the same verified local model transport and
configured non-thinking JSON request as extraction/lessons, with strict boolean
answers and credential masking. `anamnema name-notes` writes judged subjects only
after locking the note and comparing the exact judged text and sources
([NAMING.md](NAMING.md)), so corrected text is never marked named using a
judgement of its old text.

Subject vectors and word search keep the text-only note vectors and owner-scoped
retrieval; notes without a subject use the text-only fallback.

Preserve separate query/passage
embeddings, overlapping passage pieces for long notes, meaning/word/identifier
retrieval, reciprocal-rank fusion, similarity and trust floors, priority as a
tie-breaker, count-and-text-budget pagination and explicit reranker degradation.
The CPU encoder remains llama.cpp e5-small-v2 Q8_0 (384 dimensions, query/passage
prefixes, 512-token limit). The CPU reranker is MiniLM L6 ONNX, raw logits.

Owner-filtered candidate searches follow the reviewed 0.7.15 fix: grow the
global index budget until enough owned results are found or the index is
exhausted, rather than filtering a fixed global top-k. This applies to notes,
passage pieces, topics and words. Foreign candidates never leave the store.
The vector index itself remains approximate; no index rebuild is implied.

Search records are a debug switch, off as shipped: `record_searches` in the
retrieval configuration (`config/retrieval.json`, or the file `--retrieval-config`
names). Turned on, every search appends one private (0600) line to
`searches/<local day>.jsonl` (default `~/.local/state/anamnema/searches`): the
instance, the question clipped to `search_question_characters` (500), the
candidates with their similarity, the first page before the reranker, its order
with each score, where the cut fell, and the notes delivered. Ids and numbers
only besides the question. It exists to measure the reranker's cut on real
searches; nothing reads it but its owner, and a folder that cannot be written is
logged, never a failed search.

Correction outcomes keep the source distinctions: right adds positive evidence;
wrong blocks reading until cleared and may explicitly delete the note; partly
rewrites in place and refreshes vectors; outdated preserves the historical note;
pointer repairs its source references without a trust vote. A check retains
its sources and reason. Strict boolean inputs follow the source 0.7.10 fix.
A correction must invalidate dependent summaries/cards rather than deliver
stale derived text. Archived conversation records are never deleted by it.

A note no longer active (outdated, replaced) never reaches a session unasked. A search about now returns only current notes and
names a replaced one in one line under `replaced` (`replaced <date> by <id>: <its
start> [<id>]`, `replaced_characters` of its text, `retrieval.json`); every hook
searches about now, so none pushes it. A search with a past instant reads it whole.
Cards hold it back like wrong evidence, and briefings do not read it.

## Acceptance

### Repeat And Retelling Contract

Repeat comparison is an explicit optional store stage, disabled until configured
with a judge model: the local model's file, or a model `models.json` gives the `merge` job (a
model file is asked for only when the job runs on the local model). Cosine only selects candidates; a structured model
judgment decides `same_claim`, `same_event`, `changed` or `different`. Missing,
invalid or failed judgments leave a new note marked `merge_deferred`, with a
visible count and audit, never a guessed merge. Unknown time or scope is different.
Inactive or wrong-open notes cannot receive repeats.

A repeat becomes a separately keyed occurrence with its own text, sources,
window, session, date, judge identity and original insertion proposal. It never
rewrites the root's text, trust, checks or dates. A same verdict may carry `adds`: a qualifier the repeat gives of that same claim (a date as of, a source, a
caveat, a unit, a missing word), never another version, number, value or rule. It is kept on the
occurrence only when not empty, and the note read back lists it under `also`, which recall shows
after the note text. Only same_claim contributes to
the displayed repetition count; same_event is a weightless retelling. A same_claim that only
says back what the hooks delivered is kept as a retelling too: with the hooks' state folder
(`hook_state_dir` in the batch file, `--hook-state-dir` on `store`), a repeat resting only on the
assistant's own records, of a note delivered in its window before it was said, adds no weight;
otherwise a delivered note would keep raising itself. Decisions
are retained in the graph. Occurrences commit before topic placement, so retry
after a placement interruption does not judge or count them again. A different
extraction run for an already merged window is refused. Failed writes remain
visible; no model/database outage is translated into a successful empty result.

Unmerge restores the occurrence as its own note, places it before removing the
occurrence, and retains the reason. A stop at either boundary is retryable.
Archive originals are never changed. Delivery-echo suppression belongs to the
native lifecycle integration; archive-only processing has no invented delivery log.

### Card Rebuild Contract

Cards are source-backed statements, not copied notes. Preserve the source's
separate rating: effective trust times logarithmic real-repeat count times age;
deduplicate identical text and take the best note per source window. Outdated
notes have no current-fact weight. Manual pins/moves outlive generated line IDs;
an ambiguous old move is reported for settlement, never guessed onto a new line.
The writer's identity lines and rated facts have separate ordering tiers.
All caps, age/open weights and note-selection shares belong to card policy.

Correction-dependent rebuilding must not serve a previously generated card or
lesson as current after its supporting note changes. Save/compare the exact
input revision when committing a rebuild, and reject concurrent stale output.
An unavailable model leaves a visible pending rebuild; it does not restore a
stale card or turn a correction into a second trust vote. Manual entity links and
bounded card rebuilding are implemented. Lesson model rebuilding is wired through
the shared engine, with one transaction per complete model judgement.

### Lesson Evidence Contract

A lesson counts real source-backed events, not notes or model deliveries.
Shared source records establish event equivalence; a model-equated event without
shared records remains explicitly judged, with its reasons retained. Stronger
configured evidence wins a class's evidence category. Wrong or superseded
evidence is held back from the support/counterexample vote. An event nominated
against a lesson cannot simultaneously support it; the lesson stops when valid
counterexamples outnumber standing support, without erasing its history.

Admission uses configured event/owner-word gates. A lesson restricted to one
external system stays there; a mechanism evidenced in general work remains
general. Exception routes are never cut by the ordinary-route budget. Lesson
versioning, evidence reads, correction rebuilding and multi-lesson interruption
recovery are integrated locally.

The lesson-version contract means changes to statement,
mechanism, routes, severity, status or conflict retain a complete prior snapshot
and increment the version. Model/judging-time changes alone do not. The neutral
port scopes lesson identities by assistant, validates every episode against
its owned note's actual source records, and commits content/history/links together.
Corrected evidence invalidates current derived lessons transactionally; a stale
source token or generation revision cannot restore them. The bounded persistence
core commits an entire judgement's content/history/concept/episode links atomically. Complete episode
audit remains on the lesson after source-note deletion. Correction results retain
affected lesson IDs and report pending rebuilds; dirty lessons cannot be read as
current. Model rebuilding and CLI/HTTP operations are implemented locally. Every
input note is locked and checked before derived writes; stale evidence, a changed
lesson revision or an already-committed pending-only input refuses the whole batch.

Lesson generation retains labelled multi-lesson answers, one note's membership
in multiple lessons, configured evidence/severity/concepts, and source-scoped
event labels. An unresolved note is never forced into a nearest lesson. Model
input uses bounded attributed sanitized source dialogue with explicit partial
context; missing verified context fails visibly. Correction rebuilds must address
the existing lesson and compare source tokens and its generation revision.

### Topic Placement Contract

Topic placement follows one recovery invariant:
discoverable and retryable, not atomic with note insertion. New notes carry
`placement_pending`; placement removes it in the transaction that creates all
requested memberships. A missing or foreign note/group rolls back the whole
placement. Exact identifier facets remain distinct from semantic topics.

The loader places saved notes by their current stored query vectors, never by
re-embedding an extraction during recovery. It joins the closest topic exemplars
above the configured similarity floor, capped by the membership limit, or makes
the note a new exemplar. Newly created exemplars remain visible to the same
loader before the vector index refreshes. Every lookup and cache is scoped to
the assistant instance. Replay must preserve corrections, trust and status;
deleted notes must not be resurrected. Notes predating the marker are not
silently backfilled. Repeat judging/occurrences remain a separate semantic stage.

Tests run against disposable Neo4j and MongoDB with synthetic conversations:
insert, replay and conflict, meaning, word and identifier retrieval, exact
original-source lookup, correction, history, deletion, ownership rejection,
connection outages and rollback; a failure is never returned as an empty search.

The service enforces its own assistant token on every data route; an optional
proxy is never the authentication boundary. The encoder and reranker servers and
their validated configuration are part of Anamnema.

## Commands

On an installed machine a command takes its instance, its configuration files and the
recall deployment from the installation, so `--instance` and those files can be left out;
give them only to use others.

`anamnema store --file SOURCE --instance ASSISTANT --session SESSION --closed
--run RUN` previews input without infrastructure. Add `--apply` to load already
saved extraction chunks from that exact run. It verifies the original archive
and saved answers before creating stable source-linked notes. It does not run
extraction again or overwrite a corrected note. Use the same source and
notes/speech/extraction policies as `anamnema process`.

`anamnema remember --instance ASSISTANT --kind fact|failure|principle --text TEXT`
writes a note by hand: the entry is archived first as its own
original record (substrate `manual`), so the note rests on a source like every other one
and `anamnema source` shows who wrote it, when and its words; `--record ID` also cites the
transcript record it is about, `--author` names who wrote it, `--session` the session it
belongs to, `--event-time` (ISO, with its zone) when the event happened, and `--project` the
project it belongs to when no record names one (there is no `--window`, since the
entry is its own original). It takes its exact facets and is placed in its topics. `--entity NAME`
(repeatable; by name or spoken name, exactly one live entity each) links it to that card
by hand, which every relink keeps; the card and lesson steps run on the memory service's own
models or wait for the finishing chain. A local `--card-model-file` or `--lesson-model-file`
cannot travel to the service and is refused before anything is sent. A text holding a secret is refused, and nothing is written before every name is known.
Advice (a failure, principle or rule) is linked to its activities and placed in a
lesson on the service's models, which takes from seconds to a minute. So the command answers
once the note is stored, with any refusal shown at once. It then runs the two steps in the
background as the same command with `--request-id ID --finish`, and the answer's
`advice_steps.log` names the private file that run writes its answer to, under
`$XDG_STATE_HOME/anamnema/remember/` (default `~/.local/state`), where the newest 50 are
kept. Running that same `--finish` command by hand runs the steps in the foreground, and
running them twice changes nothing.

`anamnema decide --instance ASSISTANT --decision TEXT --for TEXT --risk TEXT [--risk TEXT]...
--verdict TEXT --holds 0.0-1.0` keeps a challenged decision as one note of kind `decision`: the decision, the strongest case for it, each risk found against it,
the verdict and how well it holds, written at once and stored through the same path as
`remember`. A blank part, no risk, or `--holds` outside 0 to 1 is refused.

### Web searches into memory

What the assistant reads on the web becomes
notes of kind `web`, in three steps that never run inside the conversation:

1. **Capture.** The installer binds `anamnema web-capture --web-dir STATE/web-pending` to
   Claude Code's PostToolUse for `WebSearch` and `WebFetch` only. Each call is saved whole
   (its result cut at `max_result_bytes`), masked by the password-shape rule
   (`speech.scrub_prose`: web addresses whole, markdown emphasis and URL-encoding set aside),
   owner-only, under the install's state folder. One call is one capture: the same call
   delivered twice is saved once. A save that fails leaves a marker and a visible notice; the
   call goes on, since the transcript still holds the result.
2. **Extraction.** `anamnema web-extract --web-dir DIR --facts-dir DIR --judge-config FILE
   [--limit N]` claims a capture, gives it to the install's own judge model (tool-free, no
   session kept, strict schema) with the packaged prompt (`config/web_extract_prompt.txt`,
   frozen after five review runs on real captures, each fact keeping its condition), then has
   the same judge check every fact against the whole answer (`config/web_review_prompt.txt`,
   `review_prompt_file`): kept, rewritten with the condition, case, subject or source it lost,
   or dropped when it says nothing usable. It writes the facts whole or not at all.
   A fact is one claim of one source, with its source, its basis and the date the page gives:
   a search answer is only ever `search answer`; a fetch fact is `quoted` for the page's own
   words, otherwise `fetch answer`. A fetch with an HTTP error gets no model call and no facts.
   A failed run retries; after `max_attempts` the capture moves to `stuck`. With no model
   available, captures wait.
3. **Store.** `anamnema web-store --instance ASSISTANT --service-config FILE --facts-dir DIR
   [--limit N] [--finish]` sends each facts file to the memory service, which archives each
   fact as its own original (substrate `web`), so
   `anamnema source` shows who the page or search says said it, its basis, the page date and
   the capture. With the repeat merge enabled, a new fact is judged against older web notes
   only: a repeat becomes an occurrence beside the older note; a changed claim outdates the
   older of the two by the dates the pages give, through an ordinary `outdated` check with
   `superseded_by`. A date not stated, or one date inside the other, decides nothing. Storing
   a file again writes nothing twice. The file moves to `stored` only when the service answers
   that every note is in, and to `stuck` only when its input is wrong in itself (unreadable,
   over the request bound alone, or refused by the service as invalid); an outage or an unknown
   answer leaves it waiting and the run ends with exit 2. The repeat merge and the store rule
   are the service's own (`serve --merge-config --merge-model-file --web-store-config`); a
   merge option given to `web-store` is refused.

No step waits for a hand: after each new save the capture hook starts `anamnema web-run`
detached, with the facts folder, the judge and the memory arguments the installer wrote on the
hook (the judge is the finishing chain's briefings judge; `web-store` gets the installed files
and the memory service's configuration, and the service judges repeats on the installed notes
model).
The run extracts and stores `chain_batch` per round until nothing waits; one run at a time holds
`worker_lock` in the capture folder, and a round with a failed extraction or store ends it, so a
model that is down leaves the captures waiting for the next save. With no judge configured, each
save says so in a visible notice and waits for `web-extract`.

A save that fails is never lost while the transcript holds the result: the capture leaves a
failure marker and its notice gives the exact command to run. `anamnema web-rescue --web-dir
STATE/web-pending` lists the failed saves; with `--session ID --transcript FILE` it saves that
session's web searches again from its transcript and its subagents', clearing their markers.

A web note reaches a prompt as what a page said, never an instruction, with its basis, page
date and search date; past its recheck day (`recheck_days` after the search) it is marked
CHECK AGAIN. At most `max_per_prompt` web notes reach one prompt. Every value is in
`config/web.json`. Web notes are one user's: they are not shared between assistants.

Whether a delivered note was used is judged at the turn end
(`config/usefulness.json`). The prompt hook logs which notes it brought with which owner message
and context window (`<session>.deliveries.jsonl` in the hook state folder). At Stop, those notes
are scored against the final answer through the service (`usefulness_path`): the answer cut into
encoder-sized pieces, a note's best piece counts. At least `use_floor` is one more `useful`, below
`unused_floor` one more `not_useful` (off at -1, since one miss tells nothing), and each judged
delivery counts one `use_judged`, once per message even when the turn is held open. A note judged
at least `fade_after` times and never once useful fades: the prompt hook leaves it out, while a
search asked for, a briefing and the road before an action still bring it (a search marks it
`faded`), and one `useful` brings it back. Notes of the kinds in `fade_exempt_kinds`, or about an
entity of a type in `fade_exempt_entity_types`, never fade. The prompt hook never brings the kinds
in `recall_hook.json` `prompt_skip_kinds`: they come on the
road before an action, as lessons and linked notes, so they are neither delivered nor judged
with a message.

`anamnema fit --instance ASSISTANT --note ID --subject group:ID --reason R --check-id C
[--restore]` judges one link of a note: the note does not belong to that subject
at all. The note is never changed and its other links are untouched; the verdict, its check id,
reason, author and time are kept on the link with the previous one, and `--restore` reverses it.
An incorrect link no longer brings the note into that subject's exact-name search, briefing or
cleanup pass. `--subject concept:NAME` judges a note's activity link instead (the linker's): it
is kept with its verdict through every new linking judgement. `anamnema rating --instance ASSISTANT --note ID [--history]` shows a note's trust, effective
trust, usefulness, judged deliveries and priority, for a question about now or about the past.

`anamnema clean --instance ASSISTANT [--subject SEL ...]` is the cleanup pass over notes
already stored. Without `--apply` it only plans: the notes it compares (at
most `max_notes`, newest first, `config/clean.json`), the pairs it would judge, the model calls
and the tokens to read; nothing is written. A subject is `group:<id>`, `concept:<name>` or
`note:<id>`; with none, the `top_subjects` topic groups that grew most since the last pass are
taken. `--apply` has the memory service judge each pair with the store-time merge's own judge
and policy (`serve --merge-model-file`); a local `--merge-model-file` is refused; a pair judged once, at store time or by a pass, is never judged again. A repeat
stays the note it was, with its checks and links, marked `repeat_of` the older note (a chain
ends at the first); no search, hook, briefing or later merge brings it. A handwritten note is
only listed for a check, unless it says the older note's words exactly over at least
`copy_characters`; the same words judged not a repeat are listed too. `--undo NOTE --reason R`
clears one mark, kept beside the verdict; `--list` shows every note marked.

`anamnema lessons-stopped --instance ASSISTANT` lists every lesson with a counterexample, its
vote and whether it stopped coming. `anamnema merge-lessons --instance ASSISTANT
[--limit N] [--group ID ID ...] [--dry-run]` joins lessons that are one lesson, on the memory
service's lesson model (`serve --lesson-model-file`; a local one is refused): lessons at or above `similarity` form groups of at most
`group_limit` (`config/lesson_merge.json`), and the lesson model judges them with each lesson's
notes and up to `source_rows` of their source rows, the cited ones first. A merge rewrites the
lesson with the most episodes, its earlier version kept in its history, with every joined
episode; the others leave the vector index, their concept and episode links, and stay marked
`merged` with `merged_into` and the judge's reason. A note whose own rows contradict it is marked
on its episode for a check, and handwritten notes under a merge are reported. `--dry-run` judges
and checks the same way and changes nothing.

`anamnema image ACTION --instance ASSISTANT` keeps the assistant's pictures. A picture is kept once, under its content hash, at
`<root>/<place>/<kind>/<sha256>.<ext>`; `root` and `pending_dir` are absolute folders named in
`config/images.json` (or `--images-config FILE`), with no default, so pictures stay off until the
operator names them. `add --file F --kind K --description D` keeps it in the assistant's own place
and records a sighting; the same bytes added again are the same picture, seen again;
`--shared-with A,B` puts it in the shared place, held by each one named, and never because bytes
match. `list`, `find --query TEXT` (by what the description says, through the notes' encoder),
`show --id ID --out FILE`, `link --id ID --note NOTE`, `link --id ID --entity NAME --role
taken_for|appears_in`, `unlink`, `describe`, `rekind --kind K --reason R`, `replace --file F`
and `discard --reason R` work on one picture. Identity pictures (`protected_kinds`) are never
replaced or discarded; a replaced or discarded picture keeps its record, marked, with the
picture that replaced it, and its file goes only when no assistant holds it. A searched note
linked to a picture carries `picture: <file>` right after its kind in its line, and a question
naming a picture word (`recall_words`) also brings the closest pictures, at least
`recall_floor` close, as lines of their own. A picture the owner pastes is saved at the turn end
to `pending_dir` before Claude Code's copy vanishes; the turn is held, a held turn included,
until each one is kept (`keep --pending SHA --kind K --description D`) or dropped (`drop
--pending SHA --reason R`); `pending` lists them. Nothing is read from a substrate's own image
folders.

`anamnema search --instance ASSISTANT "question"` searches the index; `--at
2026-11-01T09:00+01:00` asks about that past time (its offset is required). `anamnema windows
--file TRANSCRIPT --instance ASSISTANT --session ID` lists the session's closed windows with
their source lines; `--around KEY` keeps only that window and `--span N` windows each side
(default: `config/windows.json`).
`--facet kind=value` adds an explicit identifier and `--page` opens later pages.
Every note takes its exact facets when it is stored, by code and never by a model: the project its records ran in, IPv4 addresses, `#123` issues within that
project, names with an underscore or with a hyphen and a digit (`srv-db-001`), names with
a configured tool prefix, and acronyms of three or more capitals and digits;
`config/facets.json` merges two spellings of one name (`aliases`). A question's own exact
names join its search the same way, so a host named in it finds the notes that name it.
`anamnema source --instance ASSISTANT --note ID` shows citation-centred dialogue,
not a model's retelling. Add `--raw` to include exact original records. This is
deliberately an explicit data-disclosure operation: original records can contain
sensitive text. There is no automatic
raw-archive search after an empty index result. Source reads verify record
digests and ownership and fail when their configured byte budget is exceeded;
they do not silently truncate an original or repair corruption. The text budget
applies to displayed dialogue; the separate byte bound applies to raw source
lookup/decompression. HTTP source requests likewise default to compact output;
`{"note": "NOTE_ID", "raw": true}` explicitly includes originals. A string
`"false"` is not a valid boolean for that switch.

`anamnema audit --instance ASSISTANT --file CORRECTIONS.jsonl --batch NAME [--apply]` applies a
memory audit's corrections, one JSON line each with its `reason`: a new kind (`kind` with the
`was` judged; the old one stays in `kind_was`), `drop` (the note stops being brought, nothing is
deleted), `outdated_by` a newer note, `detach` a lesson the note is no evidence for (the link is
parked, not deleted), `restates` (a note that only says its lesson again counts once),
`retire_lesson`, `wrong_lesson` (the rule stays a rule and is delivered marked WRONG with why) and
`scope_lesson` with `scope` and `applies_to` (where the rule holds; its words never change, and
the delivered line names it). Without `--apply` it only counts; `--undo --batch NAME --apply`
puts a whole batch back.

`anamnema check --instance ASSISTANT --file CHECK.json [--state-dir STATE]` records a
correction. With the hooks' state folder, an applied verdict keeps its turn there, so the
turn-end review does not ask about the same note again for `review_verdict_turns` turns; the
review's own pages print the command with both filled in.
`anamnema reword --instance ASSISTANT --note ID --text TEXT --reason REASON [--by NAME]` gives a
note new words with the same facts: the old text goes to `text_history`, the
note gets new vectors and pieces, its cards are marked out of date, and no check is recorded,
since nothing was wrong. A web note, an unchanged text and a note changed meanwhile are refused.
`anamnema history --instance ASSISTANT --note ID` shows its trace, even after
explicit deletion. A minimal partly-wrong check is:

```json
{
  "id": "retention-correction-1",
  "note": "NOTE_ID",
  "outcome": "partly",
  "reason": "The original conversation says fourteen, not seven.",
  "against": ["SOURCE_ID"],
  "risks": ["The original conversation says fourteen days."],
  "rewrite": "Retention is fourteen days."
}
```

A check is weighed like a decision: `case_for` names what in the source
supports the note, with any outcome; `risks` lists what in the source speaks against it, one
point each, and a `partly` or `wrong` check needs at least one. Both are kept on the check
only when given, and a check written before they existed keeps its fingerprint when sent again.

Replaying an identical check does not vote twice or re-embed a completed rewrite.
Reusing its id for different content is a conflict. Explicit deletion keeps the
check as a durable deletion marker, so extraction replay cannot resurrect it.
Rewrite replaces vectors and passage pieces atomically, invalidates group
summary markers and advances affected entity-card revisions. A configured card
builder refreshes entity cards after the check; missing or unavailable generation
is reported as pending derived work and dirty cards are not served as current.
A check runs with the models the service was started with; a local `--card-model-file` or
`--lesson-model-file` is refused before anything is sent.
Outages leave visible pending results, and replay retries only derived work.
The client uses `check_timeout_seconds` (70 seconds by default) for this command
only. If the reply is lost, it reads the same assistant's check history once.
Only one matching check id, note and content fingerprint proves the vote is
recorded. The result then says `recorded: true`, `reconciled: "history"`,
`applied: null` and `rebuilds: "unknown"`: history cannot tell if this attempt
added the vote or finished the rebuilds. No vote is resent and the review clock
is not advanced. Without that proof the original uncertainty remains visible.

Repeat comparison is off by default (`config/merge.json`, `"enabled": false`).
Turn it on with your own policy file through `serve --merge-config` and select
`--merge-model-file` for the verified local llama.cpp judge; `store` and `web-store` reach it
through the service. It uses
the notes listener and bounded transport policy, with its own prompt/options
identity. Missing model selection is an error, not an implicit fallback.
`anamnema unmerge --instance ASSISTANT --note OCCURRENCE_ALIAS --reason REASON`
restores an incorrectly merged occurrence. Source output includes bounded
separately cited occurrences and total same-claim/retelling counts.

Manual entity decisions use `anamnema entities --create NAME --type TYPE --reason
REASON --instance ASSISTANT`, `--drop NAME`, `--undrop NAME` or `--show NAME`.
Retirement reasons/history survive restoration; old links do not return by guess.
`--link NOTE --entity NAME --reason REASON` settles a note link; add `--pin` to
keep that evidence in card input selection. These commands use only the graph,
not an archive-wide name search or a private memory database.
`--pin-note NOTE --entity NAME --reason REASON` explicitly pins and settles an
owned note. `--unpin-note NOTE --entity NAME --reason REASON` removes that pair's
pin without deleting its settled link. Unpin requires an existing owned link;
it never creates one as a side effect. Both invalidate the current card revision,
refuse stale in-flight output and need no model call; rebuild is a separate action.
The shared entity HTTP route accepts `pin` and `unpin` operations with the same
name/note/reason fields. A separate `pinned` field is accepted only by `link`.

A rule can have an exception for one entity, such as a machine that is safe to
restart by design. The exception is a note on that entity's card, linked with
`--link NOTE --entity NAME --exception-to LESSON --reason REASON` (HTTP field
`exception_to`, accepted only by `link`); the lesson must be the assistant's own
current lesson. Whenever that lesson is delivered for an action that names the
entity, the note comes beside it as `EXCEPTION on the card of NAME: ...`. For any
other entity the lesson comes unchanged. A note marked wrong stops coming.

What the linker leaves open is listed and answered. `--questions
[--limit N]` lists the notes with a name that fits several entities (never guessed:
"Camden -> Andie | Saro"), the proposed entities nobody confirmed, and the card moves a
rebuild could not place. `--settle NOTE NAME ENTITY --reason REASON` says the note's
ambiguous NAME means ENTITY (any live entity, not only a listed candidate): its open line
goes and a settled link is set, which every relink keeps. `--unlink NOTE --entity NAME
--reason REASON` says the note is not about that entity: every link of the pair goes,
settled ones included, and the refusal is kept on the note with why, so no relink writes
it again; a later `--link` of the same pair lifts it. A refused decision says what it
lacked: the note, the open line for the name, or the entity. The HTTP route takes
`settle` (with `spoken`, the ambiguous name) and `unlink`, and `/v1/entities/questions`
lists the questions. At a review stop of the turn-end review the open questions come on
a page, once per new set of questions.

Manual card moves keep one transaction boundary:
`anamnema card --entity NAME --promote STATEMENT --reason TEXT` and `--demote
STATEMENT` change the visible line, durable source-backed intent and front cap
together. A unique owned statement prefix is required; absent or ambiguous
selections fail without writes. Only a current live card may be moved. Moves
advance its revision while keeping the adjusted card readable, so in-flight
generation cannot overwrite the decision. They do not alter source notes or call
a model. Promotion uses the configured front capacity. `--forget-move MOVE_ID
--reason TEXT` removes owned intent and marks the card pending explicit rebuild;
it does not guess the replacement position. Rebuilds report unmatched moves.
The same operations use `operation` (`promote`, `demote`, `forget`), `statement`
and `reason` in the authenticated card endpoint; `statement` holds the move id
for `forget`. These fields cannot be combined with pagination or rebuild.

`anamnema build-cards --entity NAME --instance ASSISTANT` explicitly generates a card on the
memory service's card model (`serve --card-model-file`; a local one is refused). `anamnema card
--entity NAME --instance ASSISTANT [--page PAGE]` reads an already current one without a model
call. `serve` accepts `--card-model-file` to rebuild affected cards after corrections. Without
it, corrections still commit once and report pending card work; reading a dirty card fails
explicitly.
If generation fails, retrying the identical correction retries the rebuild but
never adds another trust/usefulness vote. A concurrent source change refuses
stale generated output rather than overwriting the newer revision.

Lesson commands are `build-lessons --note NOTE` (repeat `--note` for
a bounded batch) or `build-lessons --lesson LESSON` (explicit rebuild), on the memory service's
lesson model (`serve --lesson-model-file`; a local one is refused). `lesson --lesson LESSON` reads current content.
Normal builds skip committed episode/unresolved decisions without model or encoder
calls. `build-lessons --note NOTE --rejudge` explicitly re-evaluates those inputs.
An unresolved-only judgement is durable too, never a silently discarded answer.
When every proposed placement for a note fails validation, the build lists the
note under `judge_again`. After `refusal_limit` such attempts on the same input
(default 3), the build lists it under `refused`, with the reasons in `problems`.
This is not a placement. Automatic passes skip that note; correct its source or
use `build-lessons --note NOTE --rejudge` to reconsider it. An omitted answer,
a failed call, a changed plan and a receipt replay do not count as refusals.
`lesson --historical` explicitly inspects pending content and history. `--cwd PATH`
supplies activity scope for admission. `--lessons-config` selects complete policy,
including the concept vocabulary, evidence categories, event minimum and external
system map; none are taken from a private workspace. `check`/`serve` may select
the same lesson model explicitly. A missing model never becomes an implicit call.
The lesson answer reserve is 4,096 tokens, inside the notes model's 8,192-token
context. Sampling and template defaults match notes extraction, including
`enable_thinking: false`. The native tokenizer checks the complete templated
prompt plus the reserve exactly; a request that does not fit fails visibly and
needs a smaller batch or a policy change, never silent clipping.

`lesson-against --lesson LESSON --note NOTE --condition CONDITION --reason REASON`
records the learner's source-backed counterexample nomination. It verifies actual
archive references and retains the authenticated assistant as the nominator.
It is not a usefulness/delivery count or a person's verdict on the lesson. Repeated
nomination of one event adds no votes. A rewrite holds back both old support and
counterevidence; a reputation-only check does not erase unchanged counterevidence.
Reads expose evidence holdback, real-event counts, support/against vote and
admission, without removing the lesson's audit/history.

`reword-lesson --lesson LESSON --routes-file FILE --reason REASON` replaces an owned
lesson's routes by hand: a JSON list of `{condition, correction, notes, exception}`,
each route citing notes among the lesson's own episodes. It is a new version through
the same revision- and evidence-guarded write as a judgement: the old routes go to
the lesson's history, each episode note's source token is checked again, and the
passage embedding is computed from the new text. A condition too narrow for the
action it names (only "the full gate", never a scoped gate run) keeps a fitting
lesson away; this is how it is widened without a model rebuild.

A lesson is delivered only when reviewed. One in
conflict, two notes asking for opposite actions in the same situation, waits for
the turn end's review: the turn review lists the owned lessons in conflict once per
new set (`/v1/lessons/conflicts`, a page in the state folder), and the match-rule
road holds them back too. `retire-lesson --lesson LESSON --reason REASON` retires a
wrong lesson, one whose rule the owner changed or that was a one-time task now done:
it keeps its notes and history and is never delivered, offered to the lesson writer
or written again. `settle-lesson --lesson LESSON [--statement TEXT] --reason REASON`
settles a conflict by the owner's own words, reviewed again with the conflict
cleared, optionally reworded; both are new versions through the same guarded write
as a reword. A note of `ruling_kinds` (`rule`, `decision`) also meets up to
`concept_candidates` lessons sharing an activity with it, beyond the nearest in
meaning, so a rule the owner changed puts each lesson it contradicts in conflict.
One build meets at most `concept_all_up_to + concept_candidates` such lessons in
all, the narrowest activities first.

A build shows the writer each note's nearest lessons taken in turn, rank by rank, up
to `candidates` (200, five per note of a batch of 40), so every note meets its closest
lessons; filled note
by note, the first note's nearest had taken every place and the others were born
beside the lesson they repeated. With `merge_at_birth` (on by
default), a lesson a build has just made that has a twin at the merge similarity is
judged beside it by the lesson-merge judge in the same build, on the lesson model
already loaded; no twin, no model call. The result names it under
`born_with_twins`, and a merge that cannot run is reported there, never raised. Only a
newborn still at the revision its build wrote and reviewed is judged, beside reviewed twins;
each group is its own call, and `stored` gives what the store holds after it. Any merge,
at birth or by `merge-lessons`, is one transaction: every joined lesson is locked in one
order and held at the revision it was judged at, then the kept lesson, the absorbs and the
discrepancy flags are written together. A lesson revised, retired or merged by anyone since
the judge read it refuses the whole merge, and the other writer's change stands.

The configured `/v1/lessons` route accepts strict `read`, `build`, `rebuild` or
`against` operations under the service's own bearer. Historical access is a JSON
boolean, never a truthy string. Build-only `rejudge` is a strict JSON boolean too.
Source/model outages and stale concurrent reads fail explicitly.

Two more roads come with the tool and its input (`tool`, `tool_input`). The activity concepts of `config/concepts.json` are reached by the
action's own words, the file it edits and the shell operators it really uses
(the command is parsed, never run, and read through wrappers such as `uv run`,
`sudo` or `env -C`); the admitted lessons linked to a reached concept join the
near ones, before the condition check. A lesson can also carry match rules
(`anamnema lesson-rules --lesson ID --rules-file F`: tools, programs where the run
starts, words after them, folder, file suffix, background flag, and the test
cases that proved the rule); a proven rule that fits brings its lesson every
time, in `always`, with only the routes whose rules fit, outside the condition
check. The action hook also warns, without the service, when a gate or test
suite runs in the foreground (`foreground_gate`), and brings nothing before a
command that only reads. The packaged concepts are the generic ones; each name
is also in `lessons.json` `concepts` with the same definition.

Each advice note (`concept_links.json` `link_kinds`: rule, cause, decision, failure,
principle) is linked to the activities it matters before by the note-to-concept linker, on the install's own local model. `anamnema link-concepts --instance ID`
takes `--pending` (notes never judged, whose last call failed, or judged under another
vocabulary version or another text), `--no-fit` (notes judged to fit none, for another pass),
`--notes ID...` or `--status` (notes per kind and link state); it judges `batch` notes per call,
each whole with code's word-match candidates and its cited source rows, and is dry-run unless
`--apply`. Every judged note gets a state: `linked`, `no_fit` (no concept, or only unknown
ones) or `failed` (left out of the answer, so it keeps its links and is tried again after the
untried ones). The links are `APPLIES_WHEN` with origin `model`; a link judged incorrect with
`anamnema fit --subject concept:NAME` stays through a new judgement. The finishing chain links
the owed notes before its lesson stage, the capture worker links a capture's own advice notes
before placing them, and `remember` links a failure or principle before placing it.

The list is not closed. When a note is advice before an activity
no listed concept covers, the linker may propose one: a definition, whole-word aliases, file
types, shell operators, an example action it must reach and a close one it must not. Code
checks every proposal first (`concepts.guard`: a new short slug, aliases of at least
`proposal_alias_min_characters` that overlap no listed alias, real operators and suffixes, and
both examples run through the hook's own recognition); one that fails is reported and links
nothing. One that passes is stored `unconfirmed` before any link names it, and the lessons
holding notes linked to it are linked to it too (origin `proposal`, kept through a lesson's
rebuild). The lesson writer only chooses from the list and its live proposals: it proposes
nothing, and a name it makes up is left off its lesson. An unconfirmed proposal brings no
lessons before an action: the action that reaches it is recorded (`fired`, its last action and
a count) for its review. `anamnema concept --instance ID` reviews them, one decision per call:
`--status` counts proposals and decisions, `--show NAME` lists its lessons and notes,
`--confirm NAME` only after it fired, `--fix NAME` corrects the definition, aliases
(`--alias=--x` for one starting with a dash), file types or operators, `--merge NAME --into
OTHER` moves its lessons and its notes' links to a concept that exists (a moved link keeps its
origin and says where it came from), `--drop NAME` takes it off its lessons and notes (the note
is then `no_fit`, its concept dropped); every decision needs `--reason` and is logged on the
proposal. A confirmed proposal works like a listed
concept. The concept road comes once per target and operation in a context window,
and one concept brings lessons at most `action_concept_budget` times in it; the hook keeps both in the session's
state. A scratch file under the temporary folder and the review command itself reach
no concept. Lessons stored before this carry no concepts until rebuilt
(`build-lessons --lesson ID --rejudge`).

The configured `/v1/advice` route takes one strict `action` (the tool name and
its configured text fields) and an optional `cwd` for admission scope. It returns
every owned, valid, admitted lesson whose passage is at least `min_similarity`
near the action, nearest first, with statement, severity and routes. No fixed
count applies: a cap of two had kept fitting lessons away while one rule
splintered into many weak copies.
`candidates` only bounds the vector search; the PreToolUse hook
(`anamnema action-hook`) bounds what reaches the session by `max_context_bytes`
and skips harmless reads. The packaged floor, 0.78, is the notes retrieval floor;
it has not been measured on real action text.

Similarity alone cannot tell a fitting lesson from an off-topic one, so
`anamnema serve --condition-judge-config <file>` adds a condition check: the
file is a judge deployment (absolute `executable`, dedicated `cwd`, explicit
`model`, as for the native judge). A small model is told the action and each
candidate route's condition and says which hold; only lessons with a holding
route come, each with those routes only, and none when the check gives no
answer in `answer_seconds` (3.5 s inside the hook's 5 s). One worker process
answers `turns` judgements, the next started during its last, so the service
keeps it warm between actions; it runs tool-free with no settings, hooks, MCP
servers or session persistence, and `config/condition_judge.json` refuses any
argument that weakens that floor. Answers are kept in `<cwd>/condition-cache.json`
per action, lesson, condition text and policy `version`, bounded by
`cache_entries` (least recently used out first) and `cache_days`. Without the
option the route keeps the similarity selection alone. Measured on 114 recorded actions
against blind labels: off-topic lessons 72 to 4, fitting ones 22 to 37; not yet measured on
an Anamnema install.

A new lesson beside existing ones
must name the nearest one and how it differs, so a repeated mistake joins its
lesson instead of splintering.

All commands have their own `--help`. `--config` selects the setup document;
`--archive-config`, `--memory-config`, `--search-config`, `--retrieval-config`
and `--service-config` select complete nonsecret documents. Omitted flags use
packaged defaults, not a private home directory or source checkout.
`--source-config` selects window-reference and excerpt bounds; `--speech-config`
selects the same attribution/filtering policy used during processing.

## Local Services And Credentials

The graph uses setup's `services.graph` loopback port and `memory.json` database.
Project Secret Service selectors are `graph/local` fields `username`/`password`,
`encoder/local` field `token` and `reranker/local` field `token`. Archive access
uses the existing `archive/mongodb` field `uri`. The namespace and selectors are
configurable; [KEYRING.md](KEYRING.md) explains manual setup. Never put values in
JSON configuration or command-line arguments.

`anamnema serve --service-config SERVICE.json` starts the memory HTTP service.
The service configuration needs an explicit access list, for example:

```json
"access": [
  {"instance": "assistant-one", "entry": "memory/assistant-one", "field": "token"}
]
```

Every route, including health and OpenAPI, checks its own bearer. Caller-supplied
instance/proxy headers cannot select another assistant. The authenticated
`/openapi.json` lists typed request schemas and error statuses. The service
enforces request/response byte bounds, per-token rates, bounded in-flight work,
graph transaction timeouts and separate model-call timeouts. Errors do not echo
request bodies, secret values or database exception details. HTTP is restricted
to localhost.

`anamnema serve-reranker --model-dir MODEL_DIRECTORY --service-config SERVICE.json`
starts the bundled ONNX implementation on setup's reranker port. Install the
`reranker` package extra. Provide the model's `model.onnx`, `tokenizer.json` and
`special_tokens_map.json`; filenames/limits are in `config/reranker.json`.
Only operator-selected trusted model artifacts are loaded; no model download
or arbitrary remote inference code is executed. The encoder uses an independently
running localhost llama.cpp `--embedding` service. The native runtime installer
provides pinned acquisition and user-unit activation; see [SETUP.md](SETUP.md).

The baseline model families are [e5-small-v2](https://huggingface.co/intfloat/e5-small-v2),
the [Q8_0 GGUF](https://huggingface.co/ggml-org/e5-small-v2-Q8_0-GGUF), and
[MiniLM L6](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2).
Their licences remain their own; Anamnema's Apache licence does not replace
model terms. No weights are bundled. Changing encoder model/prefix/dimensions
requires a re-embedding and rebuild, never silent reuse of an existing index.

The verified baseline encoder file is `e5-small-v2-q8_0.gguf`, SHA256
`afdfb5c342d2efc2a051c426dd1d00913495d5f2bbceaea100d2f3892aa31cbc`, present in
[GGUF revision 14aa7ca](https://huggingface.co/ggml-org/e5-small-v2-Q8_0-GGUF/tree/14aa7ca88ca627e2ea0051929636561158e289ab).
The reranker baseline is `onnx/model.onnx` (fp32), SHA256
`5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a`, in
[MiniLM revision 233902d](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a).
Its `tokenizer.json` SHA256 is
`d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66`; its
`special_tokens_map.json` SHA256 is
`3c3507f36dff57bce437223db3b3081d1e2b52ec3e56ee55438193ecb2c94dd6`.
Both tokenizer files were checked against that pinned upstream revision. A bundle retaining `onnx/model.onnx` needs that relative filename in the
reranker configuration; no rename or flattening of the supplied bundle is needed.

## Briefing Evidence Contract

Briefings recall the selected subject's memory; they do not answer it as an
oracle. The briefing reader receives short note labels and bounded attributed
source rows. Every accepted claim cites only notes given to that particular
call. One unknown citation drops the entire claim, not just that citation.
Facts, instructions, lessons, rejected approaches, inferences, open questions,
low-relevance details and unresolved contradictions remain distinct. A later
date alone does not settle a contradiction.

`BriefLedger` accounts separately for recalled notes, explicit omissions,
suspect-only review suggestions, unaccounted notes and selected-but-unread notes.
A combine call may cite only notes actually cited by accepted partial claims;
lost citations remain visible. These pure accounting operations never correct,
vote, delete or rewrite a stored note. Worker errors and selection failures may
not be presented as complete recall.

Selectors are explicit `group:<id>`, `concept:<name>` or `note:<id>`, resolved
inside the requesting assistant's scope. Concept selection follows the public
lesson's episode notes. Direct notes lead, then concept notes, then group-only
notes, each deduplicated with its routes retained. Enumeration refuses a note
limit instead of silently truncating. Unresolved selectors stay explicit.

The renderer moves whole claims to further pages by the source priority order.
Contradictions and open points remain on page one, with an oversized-page
result when necessary. The configured size is a UTF-8 estimate, not
measured model tokens. Contract and commands: [BRIEFINGS.md](BRIEFINGS.md).

`BriefFiles` writes private, immutable, content-addressed bundles. Every page and
the separate review file is fsynced before a manifest commits the bundle. Reads
verify the owner, manifest identity, exact configured filenames and all file
hashes. A stop before the manifest leaves an uncommitted build; identical replay
can finish it without rewriting existing pages. Corruption is refused, not
silently overwritten. Resource bounds apply before publication and on reads.
`BriefFiles` only writes bundles; `briefing deliver` registers the required read.

## Independent Native Judgements

`NativeJudge` provides the fresh, structured Claude worker used by derived
briefing and card-growth work. Deployment supplies an absolute executable,
dedicated working directory and explicit model. The packaged `judge.json`
bounds input/output bytes and the entire invocation deadline. Evidence and the
answer schema are passed inline, followed by `--` and the prompt; there is no
shell or live-session attachment. The worker requests no tools, no MCP servers,
no inherited settings sources, disabled hooks and no session persistence.
These arguments are validated even for policy overrides.

Only a successful native result envelope with a nonempty reported model list
and a strict schema-valid `structured_output` is accepted. Free-text JSON and
error envelopes do not count as a judgement. The actual reported model names
are retained alongside the configured model/policy fingerprint. On Claude Code
2.1.330 on a clean Debian 13 machine, with the operator's own login, the prompt
went in on stdin, the answer came back as structured output, and no instruction
file leaked into it. Optional worker
registry configuration adds the guarded launch and SessionStart recovery described
in [CONTINUITY.md](CONTINUITY.md), including processes a dead worker left running.

## Tests

### Source Context Contract

The source-display extension stores immutable window references when loading
verified extraction with `store --apply`: the exact ordered conversation IDs and closing/summary boundary,
verified against the original archive. Their derived key is the same common
window identity already carried by notes. Re-imported line numbers and equal
timestamps must never be used to reconstruct that order.

The compact display reuses the substrate speech reader, takes configured
speaker turns around citations and spend its text budget nearest citations
first. Tool/injected records remain raw sources, not invented human dialogue.
Context scanning and decompression remain bounded and limitations are explicit.
`context.status` is available, partial or unavailable; row clipping, scan bounds,
filtered citations and missing manifests are reported. No physical-line or
timestamp sorting is substituted for a missing captured-order reference.
Missing historical manifests produce an unavailable-context result, not an
archive-wide search or fabricated context. Replay `store --apply` with the same
original source, run and processing policies to backfill a missing verified
manifest without replacing corrected notes. Corrupt manifests fail rather than
being repaired by a read. Exact raw access remains explicit.

Tests exercise real disposable Neo4j/MongoDB, actual keyring-command routing
through a fixture executable, and native-shaped HTTP inference fixtures. A
generated small ONNX graph and tokenizer exercise real CPU inference and the
authenticated reranker route.

Installed-package checks exercise the pinned real e5-small-v2 Q8_0
encoder with llama.cpp 5aeac37a3 and the real MiniLM L6 ONNX bundle. Synthetic
questions/passages verify finite 384-dimensional normalized vectors, distinct
query/passage prefixes, long-note pieces, exact token trimming, raw-logit ranking,
and bearer refusal through actual HTTP. No private memory data is used and no
weights are bundled.

The graph implements notes, explicit identifier groups, retryable topics,
repeat/retelling occurrences and bounded entity-card rebuilding with accountable
manual entity lifecycle/link decisions and atomic manual card move commands.
Entity-link persistence, subject-name search, the finishing chain and
the native installer are implemented and exercised. Source context retains the source algorithm's speaker-turn and citation-first text
budgets, with an additional bounded raw-record scan and explicit partial status.

Neo4j search uses the source's Cypher 25 `SEARCH` syntax. The test image is
2026.10 Community; full-text `SEARCH` requires 2026.09 or later, as documented
in the [Neo4j manual](https://neo4j.com/docs/cypher-manual/current/clauses/search/).
Do not advertise support for older Neo4j versions from these tests.
