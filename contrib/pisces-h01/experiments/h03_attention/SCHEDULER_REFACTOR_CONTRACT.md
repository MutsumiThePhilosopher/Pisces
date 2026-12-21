# Pisces H03 scheduling simplification: acceptance contract

Independent review base: public e27d61f tree dbed8fefecfa43073e2d5387e241cd73d70d3089.
Frozen feature comparator: local 8bd138b tree 6bc19ddc2792cb5d6d0d96dad868f52ce48b2fa7;
assemble source patches rather than testing bare public artifact HEAD. No production activation.

AST inventory (If statements and Await nodes, same method on both trees):
- Baseline: stop_reason 17/0; opportunity 19/7; _dispatch 23/14.
- Frozen candidate: stop_reason 17/0; opportunity 22/8; _dispatch 31/18; side_opportunity 6/2; finish_side 3/2. These are diagnostics, not pass criteria by themselves.

## Design
One pure next-decision function consumes a versioned snapshot of owner controls, grant, available owner rounds, actual provider ledger/admission state, pending input/work, current thread/lease, focus and rest/deadline. It returns END(reason), WAIT(trigger/deadline), or RUN(selected thread and basis). Speculative selection does not mutate the arbiter. Re-read facts after asynchronous preparation, and commit against current owner/generation. Keep provider ledger reservation and final wire release separate from front/side scheduling. Explicitly classify whether an admitted round actually launched, closed without launch, or is unresolved, without pretending file journal and process start are one atomic operation.

Drain and force select a coherent stop reason. No new reservation or actual provider generation release after authoritative drain under the common ownership fence; already released work can produce factual presentation/settlement. Never assume a missing terminal is free/no call. Keep independent role permissions, ledger, explicit unknown reconciliation, and signed ownership. Derive tool/rest/transfer blockers from actual facts, rather than adding persistent thread states for each.

## Regression matrix
Compare independent review stock e27d61f, fully assembled frozen 8bd138b, and simplified candidate under equivalent local fixture and same resource conditions.
1. Drain before owner admission and after focus write before actual launch; no unaccounted phantom round. Distinguish admitted-but-not-launched from launched.
2. Drain between queue/admission and compute reserve; no new compute reservation after drain.
3. Drain after reserve but before final egress: no external generation release, no speculative refund; recorded accounting appropriate to established evidence.
4. Drain after actual egress before delayed ACK: factual presentation and terminal settle (or unknown remains), no duplicate/retry.
5. Disabled role with another eligible thread: no idle until grant expiry; WAIT only for an actual event/deadline; wake on relevant change.
6. Unanswered private message does not monopolize unrelated runnable threads; four comparable opportunities serve both, and urgent/human authority remains.
7. Force supersedes drain consistently in returned status and journal.
8. Existing automatic two-clock A/B/A over two owner rounds, same A main focus until appropriate completion, side unknown blocks provider reentry, no double debit.
9. Existing typed private B subsequent ordinary continuation and exact source revision/TTL retraction, preserved raw ordinary evidence.
10. Default mode and old journal histories/restart/authorization remain compatible. Unknown, private scope, anti-double-reply, and observed side-effect constraints unchanged.
11. Keep local cognition viable when eligible but provider budget unavailable without issuing a provider request; no artificial new scheduler state or timer for archive or attention.
12. Cross-process cancellation or competing ownership at both commit boundaries: verified recovery from signed facts. If not tested, report explicitly.

Output actual deterministic interleaving tests, exact candidate tree, commands/results incl failures, and measured reduction in repeated policy evaluation. Do not treat a smaller AST count or fixture model as full acceptance.

Pre-refactor combined test checkpoint: 8bd138b exact tree 6bc19ddc2792cb5d6d0d96dad868f52ce48b2fa7. The first targeted 14-case run on separate native child/draft/budget/natural overlap returned 13 passed, 1 failed in 95.14s. Failure: auto child unknown fixture at test_auto_native_read_loan.py:59 observed a live A read marker just after B native_status closed, where the expectation was inactive following unknown. Preserve this failure and rerun serially; final unknown reconciliation and no onward A2 matter as independent invariants. Do not claim the frozen cumulative tree has full regression pass.

Serial rerun of that exact case at 8bd138b: 1 passed in 12.87s. The earlier timing-sensitive failure remains part of the acceptance matrix.

## User clarification, 10:22 Beijing: status transitions via whitelist
Use one explicit allowlist at each authoritative lifecycle boundary. For the ordinary thread: runnable / dormant / archived, with tool blocking / migration / rest / permission derived from records, not a multiplication of thread states. Runtime/slice phases, provider unit accounting and tool action records are distinct and retain their existing necessary invariants. No arbitrary exceptions, model prose or tool response can request a direct lifecycle transition. Each authorized transition carries reason and exact previous generation; reject illegal edges without altering the signed records.

Recoverable parse, validation, tool/local failure: report at operation or slice with a typed outcome, release only resources known released, continue normal END/WAIT/RUN policy for other eligible work. Do not convert arbitrary errors to global force/drain. Explicit terminal/blocked conditions retain authorization changes, requested stop, grant limits, unreconciled possible external effects, unavailable/corrupt authoritative persistence when it is unsafe to proceed. Preserve exact diagnostics and unknown accounting; never silently treat errors as success or automatically retry non-idempotent operations. Add negative tests for illegal state edges and recoverable local failure while another thread remains eligible, plus positive test that an actually unknown effect blocks the appropriate authority. Keep defaults/old replay compatible.
