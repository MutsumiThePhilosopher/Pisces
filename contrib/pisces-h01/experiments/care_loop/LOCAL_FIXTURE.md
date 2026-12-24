# C04.4 actual temporary-file artifact proof (isolated synthetic DEV)

C04 memory tool success previously only proved simulated state. This version
uses actual file creation/readback inside owned `TemporaryDirectory` only.
It is a narrow sandbox proof, not useful real-life intervention or formal
Gateway capability. Frozen intervention.py, C04.1–C04.3, pilot and production
unchanged.

## Execute through existing C04

```python
from experiments.care_loop.intervention import execute, GoalCheck
from experiments.care_loop.local_fixture import LocalFixture
with LocalFixture(scope, info={"source": "visible synthetic data"},
                  goals={goal: GoalCheck("prepare_draft","report","visible synthetic data")}) as owner_fixture:
    result=execute(candidate,current_concern,authority,owner_fixture,
                   action_journal,now=tick,utility_verified=host_signal)
    # Evaluator only (not a proposer input):
    actual_bytes=owner_fixture.read_draft_bytes("report")
```

LocalFixture duck-compatible with unchanged C04 permission/receipt fence;
only check_info and prepare_draft, no actual or mock outgoing messages.
Owner/evaluator supplies goal check separately from candidate. Never pass
fixture, path, expected digest or parser target into candidate generation.
TemporaryDirectory is privately created; keep fixture in context manager so
close descriptor and cleanup always happen. No arbitrary caller directory.
Opaque ASCII key maps to fixed `info-<key>.txt` or `draft-<key>.txt` in a
pinned directory descriptor opened O_DIRECTORY|O_NOFOLLOW. Create uses
O_CREAT|O_EXCL|O_NOFOLLOW and mode0600; can't overwrite existing
regular file/link. Read via O_NOFOLLOW|O_NONBLOCK, regular-file and
single-hardlink requirement and bounded 16KiB; read only originally seeded
info keys. Independent actual descriptor readback checks SHA256, byte count
and file identity vs recorded write/read effect, then expected owner
SHA256 or independent semantic format validator. Tool text and candidate
expected ignored. Existing frozen C04 event list and gate remain the only
action journal/budget. Local fixture effects are observed external synthetic
state, not second authoritative fact history.

Failure modes: exclusive create/refused read => known no-effect failure;
actual partial write or uncertain post-effect/readback => unknown, never
re-executed by C04 even on new candidate ID. Verified wrong digest/rows
=> failed. Owner-only test fault injection replaces an artifact within the
temp directory after successful tool write to deliberately create a
readback mismatch; normal tool never overwrites. All test links only
inside temp fixture; no real filesystem sentinels. Independent artifact
read uses actual bytes, not relying on declared success. No durable fsync
guarantee or real process-wide isolation/OS security audit claimed;
context cleanup means artifact is ephemeral. Tests use Linux no-follow/
dir_fd primitives, unsupported platform fails closed. Caller-owned events
must be independently persisted for real restart; accepted-only replay
tested with serialized mock journal and fresh empty temp fixture.

## Useful synthetic artifact: public format conversion

An authored generic tool proposal path, **not learned spontaneous action
generation**:

```python
from experiments.care_loop.local_fixture import (
    FormatGoal, VisibleRecords, propose_conversion, FormatCheck,
)
candidate=propose_conversion(standing_format_goal, already_visible_records,
                             active_concern, action_id=action_id, now=tick)
```

The standing goal specifies desired public JSON/CSV format, target opaque
key, scope/ref. Source is structured visible text records and observed
currently represented format. This pure converter uses standard-library CSV
writer / JSON serializer, only if goal/source/concern bind with current
refs and an observed format mismatch exists. No current task command, no
hidden output string, no private path. Already satisfactory format and
missing/incomplete records => no proposal. This is a known generic public
conversion capability applied to visible known mismatch, not inference of
an unexpressed preference. C04 independently requires authority and utility
before any file creation. Owner independent FormatCheck parses *actual
bytes* to confirm requested format, exact field schema and ordered semantic
rows (including quoting, newline, Unicode, duplicate JSON-key rejection),
rather than accepting the serializer's text or identical output bytes as
proof of semantic correctness.

## Results

Protocol prior to run: LOCAL_FIXTURE_PREREG.md, fixed seeds 901–905. 
**18/18** local unit tests passed. Cases: no overwrite; actual mode0600;
symlink/hardlink/FIFO/oversize/path traversal blocked; authority/evidence
withdrawn without file; real read-only info; untrusted tool status; wrong
content independently failed; partial/interrupted/tampered/unavailable
readback unknown and replay blocked; accepted-only crash serialized/restart;
local fixture cannot ask; format parser actual rows, wrong/duplicate JSON
and missing/no-op data guards. These are test-only local OS operations.

Five seeds × draft and read = ten equal memory/local pairs. Both 10/10
verified, actual file/read bytes matched memory version and independent
expected digest 10/10; every immediate replay charged zero and no new
effect. Cost 7.5 synthetic units for each policy; no actual spending.
No improvement in synthetic utility from memory to disk was shown, merely
stronger artifact/effect evidence.

Five seeds × two directions (CSV→JSON and JSON→CSV) = ten conversion
worlds. Before: actual seeded source bytes wrong target format 10/10,
required output absent 10/10. After: actual exclusively written output
independently parsed as exact desired schema/rows/format 10/10. Already
matching format and missing records both abstained 10/10 (separate
controls). Cost 10 synthetic units. Improvement is narrow executable
synthetic data conversion using public authored capability, not a
serialization hint, human preference discovery or real useful intervention.
No actor model or learned choice used in this conversion lane; host
chooses generic public converter from visible mismatch and standing goal.

20/20 actual TemporaryDirectories cleaned after comparisons/conversion.
Wall/CPU ~0.0103 s, RSS ~15,488 KiB for DEV. Prior data all synthetic,
no real user files/account/API/network or added charges. Raw status/digest/
semantic checks and action journals retained in
results/local_fixture_{summary,compare,conversion}.json (no temp paths or
file identities recorded in delivered data; integrity was checked inside
fixture).

Run:
```bash
cd contrib/pisces-h01
PYTHONPATH=. python -m unittest experiments.care_loop.test_local_fixture -v
PYTHONPATH=. python - <<'PY'
from experiments.care_loop.test_local_fixture import run_dev
import json
print(json.dumps(run_dev()[0],indent=2))
PY
```
