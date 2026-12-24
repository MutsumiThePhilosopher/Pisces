# Run the standalone synthetic care prototype with SafeJournal
From contrib/pisces-h01, using Python 3.12 and local code only:

    python -m experiments.care_loop.harness_safe_cli --synthetic demo

The demo creates an owned private temporary directory and prints its path,
final count/digest, restart checkpoints, and observed synthetic outcomes.
Alternatively pass --root with an existing owned private absolute directory
(mode 0700, no symlinks) and an optional simple --name. Existing journal
files are never overwritten. Nothing contacts actual users, model APIs,
accounts or production Pisces.

Retain the printed final checkpoint independently, then call read-only
replay with the exact root/count/digest:

    python -m experiments.care_loop.harness_safe_cli --synthetic replay --root /tmp/<printed-root> --count 1499 --digest e04eeddd64a1aa4499ef5d74d8a1817cac27336803f806825bbad7fb008b5d46

Use the actual printed root/count/digest, not a checkpoint reconstructed
from untrusted bytes. Replay never executes the cognition or effect loop,
requires the supplied checkpoint, and refuses a truncated or rewritten log.
The demo's temporary journal remains available until the operator removes
the temporary directory. No automatic real-setting resume command exists.

## Evidence
The same recovered legacy demo loop is used via optional journal factory and
restart callback. Default legacy path unchanged; pre-refactor source archived
with exact hash under results/harness_pre_safe_cli.py.txt. Three simulated
restarts actually close writer and reopen using a checkpoint trusted in the
current process (1377, 1441, 1476 records). Final 1499 records, exact legacy
raw journal byte equality, matching per-scope actual synthetic outcomes:
one refusal, zero effects in revoked scope, one direct draft, one question
plus one draft in answered-help scope. Zero unresolved effects on this demo.
Final read-only replay matches exactly and does not mutate bytes. Raw log
and demo/replay outputs in results/safe_cli_journal.jsonl,
safe_cli_demo.json and safe_cli_replay.json.

Focused suite 14/14 passed, including actual forked process crash recovery,
separate-process lock, detached row mutation, malformed transition rejection,
checkpoint tail and rewrite rejection, and safe CLI exact parity. This demo
does not itself kill processes; separate tests cover process death with
trusted parent checkpoint. No physical power-loss, hostile same-UID or
independently durable trusted checkpoint store claim. Research prototype
PARTIAL; real data, actual account effects and formal deployment remain HOLD.
