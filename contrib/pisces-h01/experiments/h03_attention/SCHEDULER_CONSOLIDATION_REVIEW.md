# Small scheduler simplification: measured duplicate work

Exact publicly released base 39f73943ea3ca7c7dc026da23c663dcbf77678f6.
The adjacent patch yields isolated candidate 532ffa9ac28cdd2510d5b4e15186bd71eb41ff74,
tree ae447be95d4fee2db10752809df51f9a245cdb25. The production file changed is
cognitiond.py; Gateway is unchanged. This candidate is based on the public
source, without applying the prior foreground/role-stop review patches.

- A quiet check needs eligible candidates, not their weights. Reuse the same
  eligibility enumeration, compute fresh priority weights only when electing
  an actual foreground activity; do not cache authorization across await.
- One unified DM opportunity consumes a single mailbox readiness observation
  plus the existing outbound busy facts; consolidated hard round condition
  and one fewer room call site. No new scheduler state or persistence field.
- Gateway status checks are mutually exclusive, not redundant; unchanged.

Actual matched local dynamic observations (signed Journal, mock host, no real models):
quiet + real opportunity weight calls 2 -> 1 (quiet alone 1 -> 0);
one unified mail opportunity ready calls 2 -> 1. Both candidates actually
start and finish one foreground activity; Gateway role status 1 -> 1.
Tests: 5/5 candidate pass in 6.718s; exact base dynamic group 1 pass/2 expected
fails in 7.685s. A stable-snapshot 65,536-combination truth table compares
old and new stop_reason plus separate real control precedence checks; not
65,536 independent environments, and no proof of all async interleavings.

AST opportunity 19 if / 7 await before and after; stop_reason 16 if / 0 await
before and after. Room call sites in stop_reason 3 -> 2; full candidates
call 1 -> 0; shared outbound readiness one helper. This is modest genuine
deduplication; not full state-machine simplification or formal deployment.

Patch hash 191f90ad92e609a187689c937c45276dc384dc713cb43ffe2467baa131d8f3b5;
green log 761ae1e3dcabd985c3890ca8536cad5990b2e552c39ef40802634f25ad8c4d00,
base log 6147c952fc0499213ca9b71ae86a2c7d6590d0cae02d37a24be7d01e96434e94.

The patch in this checkout omits the Git mail footer and normalizes empty
context lines. The original in `c11f63c` has SHA256
`a706eae03e7c77594e90aeaa0fe33ededf1c277910ad3910a7d299403b036402`. Both versions produce the same
tree on the base named above. Apply this candidate only to that base.
