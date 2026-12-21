# Joint native candidate: common archive, inquiry, compute and read-park

This is a review-only increment to the first combined candidate. On a fresh checkout of 59e782f, apply all `combined_native_59e782f_part*.patch` from 5ef19d2 first. That yields tree `a80c08f015dc8e7d302932001e8d217ee2f067b2` (the local b32287d review tree). Do not apply the separately published crash patch yet; this increment includes the same crash test. Then concatenate `joint_native_b32287d_part*.patch` and check/apply as one patch. Resulting tree `cdf9376faf4d017c180c3e71b57b6da8e03eca49`.

This round joins scoped archive recall, signed native world/body carrier metadata, exact duplicate suppression, and inquiry as a sixth native candidate class including outcome-sensitive feedback. It includes joint quiet-listener/rest-restart controls, crash accounting, resource selection controls, and an opt-in ReadPark marker bound to a physical single memory read. The read marker does not open a side slot.

The combined tree before the last two additive test files (9de7824) passed 53 pytest cases and 5 subtests in 104.41s; two fork deprecation warnings. That suite includes true native runtime, compiler, archive, shared inquiry, feedback, quiet/rest, dedup, resource, and read-park paths in isolated synthetic fixtures. No actual model was called. Other gaps identified: signed common recall has not yet proven that typed impressions can consolidate and cold-recall under the same scope; the current marker needs a separately reviewed reservation/dispatch lifecycle before concurrent semantic work; no authentic dual-model/caching/quality or real-world test evidence. This patch stays disabled by default and is not deployed.

Additional two test files: native archive + world/soma + dedup on/off (receipt and revocation, fixture world candidate), and matched synthetic budget/routing with independent exact answer score and raw accounting controls.

Additional targeted pytest run on final tree: 4 passed in 30.61 seconds.
