# H03-beta.1 follow-up: older current factual cue coordinates

Independent offline candidate on the exact published fifth review tree
`59e9ad355ed58d104681d3cb1ec2ea25a6c4d00d` (published commit `dc34b3b`,
local reconstruction `648e908c`). No change to the published branch, no real
provider, production identity, external service or automatic cognition launch.

## Reproduced defect

The existing image recall selects 192 recent eligible current worksets and then
passes at most 192 typed records to the two-page memory ranker. A signed older
current note and an independently signed tentative impression with an exact
`xylophane estuary` cue were absent after 193 newer genuine current distractor
notes. The same query and exact source check on the unmodified fifth tree
returned `[]`. The first attempted red run lost transport; the completed retry
is the material red evidence. This is an eligibility/window issue, not model
semantic recall quality.

## Mechanism

The existing disposable `IntentIndex.consume` now also reduces a current-fact
coordinate accelerator from already verified signed events. Only the current
first factual workset material field (note/page/draft/position) and current
impression cue+statement are indexed, using the same normalized 4096-character
prefix as the existing ranker. Old revisions are removed, current domain scope
relocates postings, follow-up records exclude their workset. No historical text,
parallel truth store, raw query term or raw indexed substring is retained in the
accelerator. HMAC anchors for 1-, 2- and 3-character substrings are associated with
signed sequence/ref/thread/kind/domain coordinates. A tampered coordinate is
rejected and the previous recent-only recall remains available. Any accelerator
update fault or resource cap exhaustion disables that optional index without
interrupting signed Journal reduction or the historical-intention index; replay
can rebuild it. Membership count is bounded at 1,048,576 source-anchor
memberships; this is a count, not a guarantee of exact RSS. No production-scale
memory/replay latency benchmark is implied.

The current question chooses the rarest required HMAC anchor across authorized
scope partitions. At most 96 current coordinates emerge, each checked against the
actual signed current workset ref, sequence, exact current thread/workset scope,
follow-up exclusion and **every** normalized full cue term before actual ranking
or encoder use. Nonmatching or superseded claims do not occupy the old reserved
slots. Merge only missing old typed rows ahead of the existing recent records,
deduplicate by current `(ref, kind)`, and keep the existing total of at most 192
typed candidates and two at-most-96 encoder pages. The original current-state
recency collection stays unchanged; no new full history traversal or raw journal
order fallback. The one existing Workspace still elects and validates the same
readers and sources. Only the existing workset factual path can grant an impression
source certificate. A tentative impression remains a claim, not a fact, and no
historical intention is introduced by this change.

Strengthen shared live factual authorization to require both current thread and
workset source domains; a support thread which has become more restricted than
its current workset invalidates a derived claim. This handles live thread-only
scope expansion without requiring any rewrite of the old factual attachment.
Migration behavior otherwise remains the same as the established factual path.

## Scope and limits

This is partial, exact lexical cue recall beyond the recent window. The rarest
anchor may still have >96 current coordinates and rank-later older matches may
be omitted. Truncation to the same 4096-character prefix is intentional; a match
outside that existing prefix remains unknown. Old dense/semantic paraphrase
coverage, full traj/mem indexing, claim truth verification and new link traversal
are not claimed. Existing old impression links can be selected only when their
exact current supporting source is also eligible in the merged candidates.
Index updates retokenize current changed worksets, not all history on each query.
The current index's resource cap may disable old acceleration; the original
recent recall and authoritative Journal still operate.

## Verification

From `contrib/pisces-h01` (one line):

```sh
PYTHONPATH=.:tests python -u -m unittest test_old_fact_cue test_impression test_common_board_recall.CommonBoardRecall.test_query_specific_recall_competes_once_and_is_never_broadcast_out_of_scope -v
```

The acceptance fixtures separate two proofs after the host interrupted the full
193+193-write green attempt: the true 192-window direct signed Journal fixture
uses all 193 genuine newer notes, and a compact four-record-window fixture uses
the identical common Gateway, publication, actual older factual/claim references,
source correction and revocation mechanism. Thus a full 192-window provider wire
remains interrupted / not established. A first compact run passed both actual old
source assertions but failed the hard-cap check because the patched ranker limit
was imported by the lazy index. The independent 96-coordinate cap is explicit;
raw failed logs are retained. No model quality claim or full native/live acceptance.

### Actual run ledger

- Unmodified fifth tree: completed material red, 62.693 s, old exact note and
  claim assertion failed (`[]`). An earlier transport-interrupted red is retained.
- Full green 193 opens + dormant transitions + Gateway: transport interrupted;
  log contains only test start. No full-window wire result is claimed.
- Split green attempt 1: both old-source assertions passed, then a test-only
  lazy-import coupling made the intended independent coordinate cap 2 instead of
  96. The four separate scope/fault-replay and legacy tests passed. Preserve raw
  failed run; cap now independent of ranker configuration.
- Split green attempt 2: true 193-current-fact fixture and compact fixture both
  passed exact old note/claim retrieval, hard 96 bound (5 in compact fixture),
  HMAC coordinate key check, no raw-order traversal and private exclusion. Both
  then errored at the test-only local-variable-shadowing branch before direct
  replay/compact Gateway. The four separate legacy and signed scope/fault-replay
  tests again passed. Retain error log; fixture name corrected, model code
  unchanged after this run.
- Compact wire-only rerun with corrected fixture: PASS, 5.529 s, actual current
  common board publication, exact old note and tentative claim (four-record
  controlled window), factual citations, scope and corrected-source revocation.
  No repeat of the expensive 193 signed-write direct fixture: its assertions
  completed before the fixture error. Its final replay branch was not executed
  in that run; the separate signed scope/fault-replay regression did pass.

Overall: **PARTIAL** relative to full-window wire acceptance. Actual old exact
192-window material recovery and compact common Gateway/withdrawal path are
separately established. The unchanged full 192-window Gateway and the corrected
complete direct testcase are still unrerun after host interruption/fixture errors.
