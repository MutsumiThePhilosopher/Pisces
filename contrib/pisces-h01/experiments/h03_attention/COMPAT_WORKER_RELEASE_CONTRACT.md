# Candidate contract: defer compatibility worker release until preparation is ready

Status: design + reproduced current limitation, not a production patch or a
new protocol approval. Base: `4c66935169822c6f7e94b1af30253666e0837e91`.

## Actual v2 boundary

`providers/compat.py:Ephemeral.run` now checks owner authorization before
writing the complete frame to the worker. It then closes worker stdin.
`deploy/chatgpt-probe:provider` and its networkless simulation read a single
JSON line. `compat.serve` validates the packet, runs `Client.prepare`, then
calls `Client.run` without another parent handshake. In `codex_rpc.Client.call`,
`turn/start` is considered started before stdout/presentation ACK; further
worker local work cannot retroactively be stopped by a disconnected parent.

`tests/test_compat_worker_boundary.py` passes on this base to demonstrate this
limitation. The real Gateway writes one complete v2 frame to a fake process
pipe, then signs drain. The actual worker function is invoked with that frame
and prepares the actual RPC Client against a fake stdio. Capture:
initialize, initialized, model/list, thread/start, **turn/start**. With no turn
ACK the worker emits present + unknown terminal, and the real local ledger
retains unknown. The test does not pretend a real remote inference happened.
It establishes exactly what the worker's generation instruction can do after
a frame was delegated.

## Proposed v3 (opt-in negotiated trusted worker version)

Keep the existing authenticated isolated local transport and grant. No new
server, budget or application-level state machine. Change the one-worker,
one-frame protocol to one-worker, one staging frame and one release frame.
A protocol generation different from v2 must be independently pinned in the
installed worker/parent contract before the parent's data handoff; do not
auto-fallback to v2 if readiness, version or schema checks fail.

1. Parent sends one bounded `pisces.compat/3` staging frame using the exact
   existing validated payload and deadline under ordinary admission and
   authority. Keeps stdin open. Input size is unchanged.
2. Worker validates full packet and grant, runs existing read-only preparation,
   including explicit model/effort/tools checks. It then emits ONE bounded
   `ready` carrying the exact binding and digest of the intended turn.
   Binding: request, grant, epoch, generation, role fence, payload hash,
   immutable worker protocol version and exact SHA of staged input; turn digest
   includes the existing instructions, text, model, effort. Protocol frames
   originate from the worker harness, not the app-server's message/delta
   content. This stage must not invoke RPC `turn/start`.
3. Parent accepts readiness only on the same authenticated single-request
   pipe, matching all its own values. Recheck any managed-source challenge
   after preparation, recheck the normal authority and existing
   `generation_release(activity)` at the last synchronous write boundary,
   then write exactly one bounded matching release record and close stdin.
   The release record is an authorization on that trusted channel, not a
   bearer credential and not a model-generated string. The existing owner
   check immediately precedes write without an await. No subsequent release
   on the same pipe, no retry on another pipe. Before that write, generation
   permission is withheld. After *attempt* to write release, ambiguity is
   treated as release, even if drain/cancel/EOF occurs before ACK.
4. In the drain-before-release case, use an explicit bounded matching
   `withhold` record, then close the write side. Worker accepts only the
   exact bound record and reports a distinct bound no-turn confirmation from
   its harness (submitted=0, no activity/usage, remote/harness end true,
   digest of accepted withhold), after stopping its unused app-server.
   The parent must have positively observed its owner-generated
   `GenerationDrain` witness and no release attempt, and validate this
   exact confirmation, before mapping to existing `changed_before_send,
   calls=0`. An attempted release, missing/malformed/foreign/duplicated
   confirm, transport failure or false terminal must preserve the hold.
   Do not let the parent's generic exception branch fabricate a withhold.
   Other revocation types keep their existing conservative semantics.
5. Worker must use a bounded read under the same original idle/period
   deadline; no resetting the quiet window on ready. Worker accepts exactly
   one of release/withhold and never reads another grant. Only a matching,
   valid release allows its immediate actual `Client.run/turn/start` call.
   EOF, timeout or a malformed frame before release yields no turn. Missing
   positive proof on the parent still remains unresolved. Any already released
   turn follows existing immutable presentation, metering, late ACK and
   unknown terminal rules; no late refunds. A terminal's normal fields remain
   identical to v2 after release.

The permission linearization is the matching release frame's synchronous
write attempt. It does not promise stopping a worker already granted release
but not yet scheduled to write turn/start. That is the same necessary
distinction as the existing DeepSeek S-frame and AppRPC delayed ACK.
The new v3 only narrows the irrevocable boundary to after preparation, instead
of the initial complete request frame.

No second global scheduler state or general-purpose RPC. Parent request-local
phase evidence consists of readiness, release write attempted, existing
owner drain marker, and positive matching no-turn acknowledgement. Worker
local phase is one of staged, ready, released/withheld. Existing budget and
source control stay independently authoritative. Old v2 installs keep old
semantics with the v2-specific limitation (no zero-effect proof after frame).
A rollout needs version compatibility evidence in both directions and explicit
operator agreement. This is an unimplemented candidate, not approval.

## Before implementation: deterministic offline acceptance

| Case | Required outcome |
|---|---|
| Existing v2 actual worker witness | one turn/start after parent drain following frame release; hold retained |
| v3 normal path | actual worker write trace has setup, one matching ready, then one turn/start, matching terminal |
| drain after frame, before worker ready | exact signed owner withhold after readiness and before any release; no turn/start; positive proof settles local and outer zero only |
| drain after ready while source refresh/write gate waits | no release attempted, no turn/start; exact withhold proof only |
| changed source during preparation | prior source-control semantics preserved; no positive drain refund without actual respective evidence |
| expired/revoked/force before release | withheld, no turn/start; preserve true owner stop and conservative accounting |
| missing/forged readiness, mismatched request/epoch/generation/hash/fence/version | no release, no fabricated zero receipt, no fallback |
| forged matching text or worker/model output mimicking ready/withheld | rejected; only harness protocol frame and exact owner witness can attest zero |
| malformed release, wrong binding, duplicate or reordered control frame | worker does not generate without its one valid bound grant; no second turn |
| parent dies/EOF before release | zero worker turn, no automatic outer refund without positive exact closure proof |
| parent writes release then loses ACK | no retry, hold remains unknown |
| signed drain after release | normal already-authorized generation can settle with exact positive usage |
| late presentation/terminal and known metered refusal | same existing billing and terminal rules |
| deadline spent during setup | no generation; no new idle interval |
| pre-v3/v3 incompatible peer | reject before staging or running generation, not v2 fallback |
| actual outer run_one and durable book/hash | both sides same exact withdrawal receipt and booked slot not refunded, no duplicate proof |
| standalone local and outer managed tests | exercise actual worker and adapter code; replace only subprocess/stdio and test fixtures; no model/QQ/network |

## Separate issue: local-only booked slot before mirror invocation

Source chain: `Gateway._dispatch` commits local `Ledger.reserve` first, checks
draining before calling `mirror`, and catches adapter-less exceptions as
`rejected/before_dispatch` without metering. The existing deterministic
`test_drain_after_local_reserve_before_mirror_never_creates_outer_reservation`
establishes exact zero mirror invocations and zero provider calls, but local
slot conservatively remains unknown. `Authority.reserve` cannot simply be
called despite drain: it rejects new admission and creates independent monetary
holds. A local refund cannot synthesize its receipt, and a missing ACK from
an attempted mirror is a different fact altogether.

The hard close invariant currently spans:
* `period_controller`: native budget.calls_used must equal local units;
  closed.proof includes each local unit receipt hash.
* `Authority.serve`: closed.proof must exactly equal independent outer totals
  and length equals p.used; `managed_period` also checks report.used==p.used.
* `managed_period.receipts/commit`: each external proof requires its actual
  indexed reservation and receipt file; sealed replay matches ordered external
  proofs plus any explicitly recovered local-only evidence.
* `period_recovery.copied`: existing stopped-copy, no-network recovery accepts
  certain specific before_dispatch cases only after extensive mirror, unit,
  action, mail, checkpoint and authority checks. It retains denied local slot
  in a separate `refused_local` count and subtracts it from successor budget.
  It is not an ordinary graceful drain mechanism and its narrow recovery
  conditions must not be removed to make the new case pass.

Minimal future contract for ordinary known-no-mirror gap: distinguish
`local slots booked` from `outer admitted slots`. The local owner must
durably attest the exact request's positively known never-invoked mirror
boundary before attempting any mirror or provider work, not infer it from
`before_dispatch` or absence of ACK. The outer owner independently proves
the same request never appears in its reservation/seen set in exact quiescent
draining epoch. A versioned closed frame carries ordered external proof
prefix and separately identified single trailing local-retired proof.
Both counts, receipt hash, grant/epoch/generation/fence/payload and signed local
marker must independently validate; no mirrored/attempted request, action or
mail can attach to that tail. The local booked slot remains budget-consumed;
external monetary hold never existed. Require local replay + native mirror DB
prefix and checkpoint seal against both lists. Do not route a true missing
terminal into this tail, and do not invent outer reservations after drain.
Versioned close/archives/continuation consumers must be updated as one
operation. Necessary tests: empty prefix + one local tail, previous completed
prefix + tail, actual mirror attempt/lost ACK rejection, same ID outer
reservation rejection, altered slot/hash/epoch/generation/order rejection,
crash before/after signature/close, legacy replay, false/missing marker,
subsequent budget not replenished, independently provable zero effect. Until
then current conservative unknown behavior remains deliberate.
