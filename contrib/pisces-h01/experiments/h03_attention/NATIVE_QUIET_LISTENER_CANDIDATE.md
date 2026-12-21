# Native alpha.4 quiet listener candidate

`native_quiet_listener_candidate.patch` is a review-only Git diff, not enabled
in the checked-in runtime. It adds a default-off, synthetic-only Cognition
constructor option to retain the ordinary inbox and projection loops during
unpaired quiet periods. No polls of the model are needed while there is no
work. New unrelated input is projected without obtaining a model permit;
a relevant input wakes the original dormant thread through ordinary arbitration.

Apply only in a throwaway checkout for review. The existing default exit
behavior, grant cutoff, operator drain, scope and budget constraints remain.
The five tests were run after reconstructing the patch on `59e782f5`:
default quiet, relevant and unrelated input, deadline, operator drain, and
rejection of an external adapter. All five passed. The candidate neither
renews the grant nor starts a production listener.

`test_native_read_park.py` reproduces a remaining alpha.4 gap through the
real native owner: a read-only local task parks after its provider finishes,
while a second independent thread is ready and the generation ledger/queue
are idle. The original owner's broad foreground guard still refuses another
opportunity. The test releases the first read, checks exactly one completed
action, and replays the signed journal. A possible later fix requires explicit
read-park state and separate per-stretch ownership/settlement. This fixture
does not implement overlapping stretches.
