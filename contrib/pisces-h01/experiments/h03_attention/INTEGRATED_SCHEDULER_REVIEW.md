# Integrated scheduler review candidate

Exact public base c11f63c5e10e22f09e045aef61ec70d97df7b1fc.
The adjacent patch yields candidate 82258079bc9f70c84ed7e0c617e342949c37bfef,
tree 76441e45007b8ddcc0813529256b9b4ef75647a8.

Integrates the three earlier separately tested foreground-admission facts,
role-scoped revocation and scheduler deduplication candidates, resolving the
final gate and main-loop control overlap. The ordinary drain/role outcome
uses one disposition and returns to existing stop_reason logic. Three prior
constructions of a released foreground focus (normal runtime.clock, scoped
revocation, runtime.closed) now use one shared _released_focus constructor,
preserving real started/ended counters and individual signed event timings.
Gateway, provider, budgets and action authority remain unchanged. No new
lifecycle state or persisted field.

All 14 focused cases passed together (26.793s): three foreground admission,
six role revocation, five consolidation including the 65,536 stable Boolean
comparison and matched dynamic counts. Weight computations and mailbox
readiness reads remain reduced from two to one. These are synthetic tests,
not 65,536 independent environments. An additional six cross-regressions
were started but the host reconnected and no verified result was obtained;
do not treat them as passed. Full native/managed integration remains open.

AST opportunity if19 ->22, await7 ->8; stop_reason if16 ->16 and await0;
run if10 ->11, shutdown if6 ->7; helper foreground_authorized one if.
This removes duplicate policy/transition construction, not net branch
count; two previously separate correctness fixes add explicit checks.
No production deployment or real model calls.
Patch SHA256 f4f35d9f633698a48d7d89a5f6cfd0bf30a15d71a5e7d01c33983e0453aa0a8c;
test log SHA256 ef7d1f57c0a2d974e6287a2244424fea92a6cffdfa9e24611eb749502f63af1e.

The patch in this checkout omits the Git mail footer and normalizes empty
context lines. The original in `f582162` has SHA256
`083020653a5fae71abcec7a063072dd57ac2576c432290341d0f2e9557dbd8e2`. Both versions produce the same
tree on the base named above. Apply this candidate only to that base.
