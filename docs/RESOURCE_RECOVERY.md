# Pinned Downloads and Finishing-Pass Outcomes

## Downloads

Interrupted transfers retain a private partial file keyed by the complete resource
pin. A later explicit fetch resumes with an HTTP byte Range. A 206 response must
name the requested starting offset, the pinned total length and the remaining
extent. A 200 response restarts from zero rather than appending a full file.
Only the complete pinned size and SHA-256 may be published. Integrity/protocol
failures discard the partial; transport failures retain it for retry and report
their category and progress without remote diagnostics or signed URLs. A complete
partial left before publication can be verified without a network call.
Existing artifact, private-file, lock and atomic-publication rules remain in force.
Retries are explicit: each fetch uses the existing idle and whole-transfer budgets.
HTTP 416 rejects and removes the current partial, so the next explicit fetch
starts at zero. HTTP server errors and timeouts retain progress. If synchronizing
or closing the partial also fails, the original transfer failure remains in the
report, with the cleanup error and a warning that persistence is not guaranteed.

Changing a resource pin creates a different partial filename; old pin-keyed
partials are not automatically deleted, because the folder can contain other
downloads. After confirming no fetch is running, an operator may remove the
unused `.download-*.part` files from that model folder to reclaim space. Removing
a partial only forfeits its saved progress; published artifact filenames are
separate and must not be removed as part of this cleanup.

Range response handling follows RFC 9110 sections 14 and 15.3.7:
https://www.rfc-editor.org/rfc/rfc9110.html

## Finishing pass

A stage fails on a nonzero/missing exit, a runner error, or a structured report
of failed/partial work. A concept-link batch error (even an empty error string)
or a note the model left failed makes link-concepts partial and its CLI exit 2.
Independent finishing-chain stages continue; the saved run and returned failed list name
the failed stage. Existing private diagnostic handling is retained.
Top-level `failed` is reserved for a failure marker/count or a collection of
failed items, not a histogram whose zero-valued counters happen to form a
nonempty mapping. The finishing chain's lesson build propagates model failures
as command errors; the per-lesson `rebuild_pending` failure list belongs to
correction refreshes, not to that build path.

## Verification

Tests cover restart/resume offsets, ignored or invalid ranges, short streams,
timeouts, corrupt pins, complete-partial recovery, private state and unchanged
existing files. A loopback HTTP server exercises urllib's real truncated-body
and Range behavior across a fresh downloader. These fixtures do not establish
remote CDN performance or a complete installation on a fresh machine.

Finishing-pass tests exercise the command's status, CLI exit and saved run's failed
list using disposable graph state and synthetic model replies.
