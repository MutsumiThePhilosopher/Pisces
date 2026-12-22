# Foreground scoped role revocation at admission

Base: `8a6486f887309f498fe4739afaa213f382b83122`.
Local experimental correction, not a deployment or a broad scheduler rewrite.

Actual public base reproduced two failures: the real signed
`g.control("stop","monolith")` races after foreground arbitration.
The monolith never starts, but `controls.check("monolith")` raises and
the global controller-error catch issues global force. A separate responder
which still has authority loses its opportunity. Actual global force is a
separate, correct stop. The prior foreground-count prototype `a8204dc`
also reproduced these two failures before the host reset; it did not fix this
role-versus-global distinction. The same original three tests were recovered
and rerun against exact public base and exact core candidate after reset.

The candidate centralizes the two foreground ownership checks in one helper:
a declined monolith opportunity requires actual disabled-monolith state,
role-specific status, and independently valid global status.
A label or exception alone never waives real global force, owner guard loss,
expiry or other revocation. A scoped stop before arbitration creates no
lease. If it races after a signed arbitration, release only that selected
foreground focus in an existing signed runtime.clock transition and retain
actual local counters. Re-enter the existing stop_reason decision without
waiting; independent responder policy is unchanged. No new scheduler state,
clock, provider routing, billing or recovery mechanism. The earlier
foreground-count/drain prototype remains separately scoped.

Tests use actual Gateway, signed Journal, role controls and a simulated
effect-free native host; independent responder exercises the actual Gateway
and ledger using an offline fake adapter. No real model, external service,
production identity or daemon.

- Exact public core tests: two failures (controller_error instead of
  monolith_stopped / independent responder's intentional later stop);
  actual force passes.
- Recovered core candidate: all three pass.
- Final six tests: all three above, pre-arbitration async race (no signed
  focus selected), actual global owner guard loss concurrent with role
  revoke (operator_stop preserved), and counterfeit role label without
  disabled state (fail closed/global force unchanged). Six pass; signed
  replay verified, no pending ledger. For role-only cases no global force
  event, selected lease released or never selected; independent synthetic
  responder produces one usable, settled result.

The host reset prevented preservation of earlier raw a8204dc logs; that
comparison is prior observed evidence, not a new rerun after restoration.
The exact public red/green and final six logs were saved in persistent
storage. Full native namespace/managed archive is not exercised. The
structural scheduler remains larger than ideal; this change separates the
actual authority facts without inventing another lifecycle state.

The exact companion patch yields local final tree
b5117ef4f5cbbeace0d0ab0c11ba905dbd543c34 (957c96c7370f757e8fac33f2b89a386107a914ad).
Reconstructed and verified after cloud reset; final six 6/6 in 11.579s.
The public branch stores the patch only, not the candidate runtime.
