# Drain after local reservation, before adapter creation

Scope: isolated synthetic tests, no production deployment. Base: 86a7cac48a0afb366eb297cedd4729a2286427c6.

The earlier admission fence protects requests not yet reserved. A later drain can arrive after the signed local reservation and before an adapter task is created. This patch checks that boundary separately, following the existing owner/ledger rules.

| Observed state | Result on drain |
|---|---|
| Local reservation, no mirror configured, no adapter task | Local owner knows zero egress: existing bound changed_before_send proof, calls=0, accounting withdrawn; the booked local permit remains counted. |
| Mirror configured but drain arrives before invocation | Do not create an outer reservation. No mirror or adapter was invoked; preserve the existing conservative before_dispatch accounting because the managed close protocol lacks a local-only proof/count. |
| Mirror invoked but no acknowledged outer reservation | Do not dispatch. Retain unknown accounting and owner reconciliation; no local proof can attest the outer state. |
| Bound outer reservation acknowledged; adapter task not created | Existing Remote.withdraw/Authority.withdraw over fixed socket, require exact positive zero-call proof, otherwise fail closed. |
| Actual egress already occurred; presentation ACK delayed or visible | Factual presentation and terminal may settle. No refund merely because drain arrived. |
| Adapter task already started but actual writer not yet released | Separate outstanding transport-fence problem. No claim of complete drain safety from this patch. |

Managed accounting gap: period_controller.py currently requires local budget calls_used == all local ledger units and puts every local receipt hash in the CLOSED proof. period_channel.Authority.serve requires that proof equal the independently recorded outer totals; managed_period.py also requires the local report's used count equal the outer p.used. A pre-mirror local reservation can have no native mirror or outer record. Calling it a local withdrawn receipt does not create the missing authenticated outer proof or repair counts. The existing before_dispatch state remains reviewable: period_recovery.py requires independent controller/mirror evidence. A future distinct local-only retirement would require corresponding changes and tests to both close/permit protocols. This patch deliberately does not invent an outer receipt or change counting.

Deterministic tests in test_dual_gateway.SingleSlot cover post-reserve/pre-adapter drain, configured mirror not invoked, attempted mirror without ACK, actual Remote.withdraw/Authority.withdraw socketpair proof (prior outer reservation simulated and bound to same packet), delayed presentation after simulated wire release, and already presented operation with queued refusal. They also retain the earlier drain-before-reserve, authority, budget and unknown debit controls. Synthetic adapter/wire fixtures never contact a real provider. The prior raw red case demonstrated one simulated model call after the signed drain. The tests verify no new provider call, correct request/receipt IDs, accounting and replay; zero proven egress does not restore the spent local permit slot.
