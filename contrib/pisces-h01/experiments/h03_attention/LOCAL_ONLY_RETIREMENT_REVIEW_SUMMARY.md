# Local booked permit before mirror — review-only

The adjacent patch is an isolated review candidate from exact base
6022d2e1a26c886c936fcb4174528672f59798f1; expected candidate tree
b3c117b43036c2056944cf72b3ccd1dbf8e430a7, local commit
652e85cfec10358f297dfb330514818ff3200951. It adds tests and a pure contract
validator only; it does not change runtime accounting or deploy anything.

Two genuine offline counterexamples distinguish (A) signed local
reservation then drain, no mirror invocation, native and outer zero, local
one, existing CLOSED mismatch; (B) actual native/outer reservation with lost
ACK, native and outer one, same local before_dispatch/unknown receipt as A.
Thus error text/no ACK is never sufficient proof of absence.

The proposed contract retains consumed local permit, matches mirrored proof
prefix against actual outer and native counts, and permits a separate
local-only retired suffix only with an exact typed signed reservation,
signed drain and terminal order and independent proof of absence. No
manufactured outer reservation or fabricated refund. The validator passes six
tests including 23 malformed or conflicting proof mutations; the actual
counterexamples also pass as characterization tests. Full authenticated
archive, continuation and sealed native reconciliation remains unimplemented.
The detailed candidate documentation enumerates every affected consumer and
strict rejection paths. No model request or production deployment.
