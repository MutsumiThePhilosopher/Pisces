# H03 compat credential-worker release handshake (review-only)

This candidate is not applied to the published runtime. For independent offline
review, start at the exact 6022d2e1a26c886c936fcb4174528672f59798f1 tree and apply
the adjacent patch. Expected candidate tree: 2410dc09bc120d303b5b1cf372cbcd014cbc92b4.
Isolated commits: 403648fab3419cedac9a1ebc541884fb4a70884a (implementation)
and d15337f3eff46d4ed883055e2ff93207b00ddd88 (close test).

The v3 prototype requires explicit synthetic opt-in, rejects credentials and
non-synthetic grants, and retains v2 as the default. The actual worker OS
subprocess, pipes and timers were exercised with a simulated app-server.
A signed drain after stage/ready resulted in zero turn/start writes; the
matched signed local/outer terminal released synthetic monetary hold but kept
the already booked permit. A released request without a terminal stays
unknown. Forged ready/terminal, mismatched binding and duplicate frames were
rejected. The separate test exercises actual Authority/Remote.reserve,
durable receipts, signed Journal replay, CLOSED proof equality and
managed_period.receipts, including tamper rejection.

Observed offline tests: 10/10 exact v3, earlier combined 34/34 (before final
strict terminal-type refinement, covered by the exact 10), actual channel
settlement 1/1, close and persisted receipt 1/1. No actual provider requests.
The existing full managed namespace test fails on the pinned *old* baseline
94d2c670024983debfaa21b6bff3812d1bf9accb before candidate execution
(controller_exit; zero reserved/submitted). The host's bwrap network
namespace setup separately reports EPERM creating NETLINK_ROUTE. Full
managed bootstrap, actual budget DB/vault checkpoint seal/commit, live
credential service and managed continuation remain unverified. Do not weaken
isolation to run the test or enable live v3 on this evidence.

Suggested isolated verification:
```
git apply --check compat_v3_synthetic_6022d2e.patch
git apply compat_v3_synthetic_6022d2e.patch
cd contrib/pisces-h01
python -m pytest -q tests/test_compat_v3.py tests/test_compat_v3_close.py
```
Apply the patch from the repository root, referring to its absolute downloaded
location if needed. See the candidate's COMPAT_WORKER_RELEASE_CONTRACT.md for
the protocol and complete outstanding tests.
