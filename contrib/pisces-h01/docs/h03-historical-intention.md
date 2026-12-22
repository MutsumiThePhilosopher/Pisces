# H03-beta.1 candidate: explicit historical intention lookup

Review-only candidate based on `49394498522de34fabd484cd88745f992511d8c4` / tree
`d7acff64221df68a3504907a9513c9696cde3eb5`. Synthetic signed Journal and native
Job API checks only. No deployment, provider use, external model, message delivery
or automatic historical attention nomination.

## Interface and semantics

Existing `continuity experience` remains unchanged if its JSON input does not
specify `kind:"intention"`. An explicit historical-intention search uses:

```sh
printf '%s' '{"kind":"intention","query":"attention","limit":4}' | continuity experience
```

This is still the existing native paired, single-user, Pisces Monolith capability.
The caller cannot supply an authorization domain, provider, role, path or raw
attachment ID. The current signed unit supplies its original allowed domains, also
checked against the backend. Optional `thread` is an exact thread UUID selector;
`query` is a Unicode-normalized, case-folded, all-terms substring cue (not semantic
retrieval). `as_of` is the **exclusive** signed sequence upper bound, frozen on the
first page. `before` is an exclusive sequence cursor. Copy returned `next` verbatim
for continuation. Its HMAC binds the pair, scope, filter, as-of, offsets and page
limits. It cannot grant permissions. A stale fragment hash or altered cursor is
rejected. A query may return `match_status:"unknown"`; `partial:true` means to
continue with `next`, including when no record matched within the page. Exact
`page_bytes` is enforced on the serialized result including cursor metadata.

Only explicitly present goal, next_action, questions, open and continuations are
indexed, including changed/cleared fields. Title, page/position, ordinary note and
prior FINAL cannot create an intention. Each historical snapshot contains its own
signed event, sequence, thread, saved version, old field values and their original
setter event/sequence. Source kind `signed_unit_receipt_commit` requires a
matching completed Monolith unit and successful action receipt referenced by the
signed commit. This proves the signed write, not the human author, issuance of a
particular Bash command, or factual correctness. Other explicit signed writes use
`signed_explicit_write`. Note provenance is separate from intention fields; no
note text is returned as intention. Historical snapshot lifecycle, lifecycle as of
the selected sequence, and current thread state are distinct. Current field
relations are unchanged, revised, cleared or reasserted. An archived or cleared
record is never returned as active current work. Historical outputs do not enter
`Job.recalled_experiences`, the source set for impression citations; lookup itself
never revises a current workset or activates a thread.

## Derived index and costs

`View.consume` already verifies native event seal, digest, parent, sequence and
payload before invoking the disposable in-memory index. It retains only receipt,
sequence, field origin, lifecycle and domain coordinates, no text or extra disk
store. Scope partitions move on current thread/workset scope expansion; paired
follow-up or migration records disable that thread's historical lookup. Both the
old event and *current* thread/workset and inherited origin domains are checked
before attachment opening. An exact thread uses binary seek; a general cue scans
at most 96 authorized coordinate records (and at most 96 attachment opens) per
page, including a blank query. Candidate partition seek operates on integer index
metadata only. No full `j.order` traversal on the query path. Long irrelevant
intent histories may require multiple pages; this is bounded exact lexical
pagination, not a full semantic or logarithmic cue search. The index is not a
completeness proof. False absence remains unknown. A corrupted coordinate fails
its proof or scope check; a failed derived update disables this optional lookup
without interrupting authoritative record reduction. Replaying signed history
rebuilds it deterministically; no fallback full scan or parallel fact source.

## Acceptance command

From `contrib/pisces-h01`, `PYTHONPATH=.:tests python -m unittest -v
 test_archived_intention test_impression
 test_counterevidence_replay.CounterevidenceReplay.test_signed_preflight_north
 test_counterevidence_replay.CounterevidenceReplay.test_signed_preflight_south`
(on one line). Tool-stage signed commit acceptance is deliberately distinguished
from a live shellm/model run. The follow-up exclusion test uses the native signed
marker and does not simulate actual delivery. The index retains coordinate metadata
proportional to intent revision count; no production long-history memory/latency
benchmark, model retrieval quality claim, semantic matching, or full H03-beta.1
acceptance is implied. Current-intention and other H03 worktrees remain separate.
