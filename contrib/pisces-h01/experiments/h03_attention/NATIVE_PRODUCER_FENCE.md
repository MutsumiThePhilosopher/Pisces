# Native producer election / exact fence (synthetic candidate)

Base: `59e782f5fc6759d1b3fd913a6de1b5e16cb93b75`. Copy Python files from this directory into `contrib/pisces-h01/experiments/h03_attention/` of an isolated checkout; run from `contrib/pisces-h01`:

    PYTHONPATH=.:tests:experiments/h03_attention python3 -B -m unittest -v test_native_producer_fence test_native_election_fence

`NativeProducers.tick` projects typed real native Inbox/Threads/Workspace
state into one versioned signed Journal election. It recomputes only producers
whose bounded current coordinate set changed. Two consumers share signed
perception and retain local focus; local continuation and off-scope data stay
separate. Producer ticks are explicit; no asynchronous production subscription.

`NativeElectionFence` still reads the previous inbox-only schema. The new
producer election in its own /2 cursor namespace binds exact stream head and
inbox row, current workset ref/version, or Workspace board ref + selected item
version + dependencies/expiry. Only sources actually packed in the envelope
need to remain eligible, but any new common election retires old envelopes.
Actual Gateway prewire/effect checks and actual Ledger receipt admission rely
on the same current signed cursor and source predicate. The receipt check and
presentation append run under the native Journal mutex. No additional state
store, production installation, paid engine or remote service was used.

Legacy H01 world evidence is held separately from the native continuity
Journal. Tests explicitly publish the late correction via native Workspace
recheck or board refresh while leaving the experimental election untouched.
No claim of atomicity with a legacy world-store write that has not yet reached
native Workspace. Likewise stale-wire gating does not withdraw bytes already
sent remotely. Presented input from before a revision stays in the immutable
audit. Fixed priority is an experimental baseline.
