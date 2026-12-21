# H03 DeepSeek generation release after drain — narrow offline candidate

Base: published Owl/longhead merge 707b4286c7dedfaceaa1652eb6fc25fe53201d9a. No live model, identity, deployment or new authorization.

The scheduler's earlier decisions cannot substitute for the actual writer's check because intervening awaits may deliver a drain, revocation or source revision. Distinguish independent authority boundaries:

| Boundary | Necessary facts / effect |
|---|---|
| Foreground scheduling / queue admission | Current owner authorization, eligible thread, deadline/rest, budget and pending work; selection owns only a native slice, not a provider request. |
| Signed compute reservation | Current grant, role fence, quote, no pending debit, latest revision; reserve exactly one ledger unit. Speculative queue ranking does not spend it. Recheck drain under existing journal mutex. |
| Pre-adapter creation / outer reservation handshake | Check current drain after async preparation/mirroring. If no mirror/task, exact local zero-call receipt; if outer reserved, require its positive withdrawal proof; if no outer proof, do not counterfeit it. Local-only managed reservation mismatch remains documented in PRE_ADAPTER_DRAIN.md. |
| Actual generation release | Existing source/scope/body/role checks, current owner drain, same request and fence. A prior reservation or an adapter task alone proves no external generation has run. The secure HTTP worker must receive bound S before making POST. |
| Actual release / delayed presentation / terminal | Actual writer release may precede local ACK. Accept authenticated factual settlement even after drain; incomplete or ambiguous late terminal remains unknown. No new permit and no automatic retry or refund. |

These are distinct irreversible facts, not different cognitive scheduler states. Only one small shared release helper is added: generation_release(activity) runs at specifically audited DeepSeek release fences; it rechecks the original control/fence and current activity owner, raises a typed pre-writer condition, and stores one ephemeral request-bound witness (request, grant, epoch, generation, role fence and payload hash). No new thread state or persistent control field is added. An ordinary provider error string or even a typed exception without the exact owner witness is not proof. The DeepSeek adapter additionally requires its independent submitted flag remain false before returning the existing changed_before_send, calls=0 receipt. A booked local slot stays counted; the positive zero proof only settles its unused hold. The outer authority accepts that zero result only with existing source withdrawal or exact owner writer witness, bound generation, no presentation, no usage, no activity, and both terminal ends.

Audited release sites: DeepSeek's fence runs in secure_http.Pipe.exchange and period_flash.Service.exchange after R/ready and immediately before S generation release. R/TLS readiness and M/B staging are not external inference. The Remote DeepSeek submit check can invoke the established signed outer withdrawal before submit. The outer actual writer independently checks its own authoritative drain even after submit.

Offline tests cover direct actual DeepSeek adapter, local Pipe framing with no S after R-ready/drain, actual Remote/Authority socketpair and mixed quote with simulated prior reservation, authoritative outer control marker, positive zero proof, delayed ACK and confirmed usage after real simulated release, unknown after released lost tail retaining hold, force, forged text or mismatched witness, forged or wrong-generation outer zero receipt. The synthetic outer fixture exercises run_one/withdraw and exact receipt hash, not the full production owner bootstrap or live credential worker.

Not solved: Codex AppRPC/Compat generation fences are separate transport paths, and completely independent local-only drain after a remote submit when no outer control notification or source challenge exists has not been verified. The managed external owner ordinarily establishes drain first and sends its control frame. Do not generalize this DeepSeek offline proof to full all-provider drain safety. Native admitted-but-not-launched accounting and unified END/WAIT/RUN policy also require separate regressions; no pure function can collapse actual journal commit and asynchronous provider wire writes into one atomic state.

No production restart. Preserve earlier negative tests and actual unknown accounting. No live credential or request used.

## Terra / Codex continuation

The same owner fact is consulted at the two distinct Codex delegation boundaries:
the ephemeral compatibility worker receives its complete, validated request frame
only after the final gate; AppRPC checks inside its actual write lock immediately
before writing `turn/start`. The latter does not gate setup RPCs as generation
(they contain no new turn), nor does it retroactively revoke an already released
turn. The dispatched/submitted flags remain adapter-owned and independent of
the request-local drain witness.

For compatibility mode, writing the complete frame irrevocably releases control
to the credential worker. Its later internal `turn/start` is outside this
owner's immediate control. A new worker-side revocation protocol would require
a separate authenticated handshake; this change neither claims that no remote
generation took place after a frame was released nor refunds an unmetered
terminal. AppRPC's send callback records presentation after the synchronous
write; a lost ACK after that write remains ambiguous, with the existing hold.

Outer socket submission is also fenced for Codex before actual submit. After
submit, a matching request-local witness (or existing exact source withdrawal)
and successful signed outer settlement are required for zero-use classification.
The same request/epoch/fence/generation/manifest binding is checked for both
providers; terminal reason text alone cannot release a Terra hold. An admitted
permit still counts against the period's request budget.

The offline tests replace only the process pipe, process-creation boundary or
App Server conversation preparation. Gateway, Journal, compat serialization,
AppRPC write lock and request serialization, and the outer run_one settlement
remain real. The two red tests each observed one forbidden actual adapter write;
the fixes withhold the write. Additional tests retain known metered delayed
presentation, unknown after released AppRPC loss, and reject forged/wrong-
generation outer proofs. No real worker, provider, credentials or production
identity were started by the new tests.
