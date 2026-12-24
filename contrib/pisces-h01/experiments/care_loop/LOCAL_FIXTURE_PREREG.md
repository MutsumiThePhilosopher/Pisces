# C04.4 isolated local-file artifact proof (before new evaluation)

No live user files, real account, network or arbitrary paths/shell. Context
manager owns fresh TemporaryDirectory, fixed ASCII opaque filenames,
directory-relative descriptors, O_NOFOLLOW and O_EXCL/0600 writes, single
regular file reads bounded to 16KiB. No overwrite by normal tool. Existing
frozen C04 execute owns authorization, idempotency and unknown quarantine.
Local fixture implements only check_info and prepare_draft; true ask/send
remain unavailable here. Independent owner-authored expected digest, actual
fd readback, receipt digest/inode and goal operation/key must agree; unknown
on unverifiable/changed readback, failed on verified wrong target/content.
Closed root descriptor and temporary directory cleaned at context exit.

Comparison: five seeded synthetic report drafts, memory Fixture and
LocalFixture receive same visible derived text, standing goal, authority,
candidate and independent expected content. Check actual bytes, independently
verified status, repeat and no extra effect on replay; separately seed
read-only info, compare fixed data readout. Adversarial unit cases: revoked
permission/ref, arbitrary path, symlink, hardlink, existing target, partial
write, wrong content, post-effect interruption, accepted-only crash/replay,
readback tamper and unavailable. Owner-only fault injection may alter bytes
within the test directory to test readback mismatch; normal write path never
overwrites. No external filesystem sentinel; all test links point only
inside test-owned temp directories.

Additional artifact-value diagnostic: five seeded visible synthetic
structured record sets with opaque values including CSV quoting/escaping or
Unicode. Two formats, JSON↔CSV mismatch, standing authorized desired output
format and public conversion capability. Generic authored serializer reads
only visible columns/rows + desired format and produces candidate text;
no evaluator/goal-check bytes passed to proposer, no current task command.
Before output wrong format/absent desired artifact, after actual file created,
independent parser (separate evaluator-owned expected rows and schema)
verifies exact semantic rows and required format. Matching format => abstain,
missing columns/data or unauthorized goal => no output. This demonstrates
narrow synthetic improvement, not spontaneous LLM proposal/real life help.
Report actual bytes/digests, parser correctness, costs and cleanup. No
production modifications or fees.
