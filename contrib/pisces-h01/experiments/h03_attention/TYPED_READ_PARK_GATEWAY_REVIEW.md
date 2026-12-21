# H03-alpha.4 typed-read parking review

Review only, on the previously published consolidated scheduler plus recall-candidate fix. Apply the continuous scheduler patch and recall-candidate patch in their documented order first, then apply `typed_read_park_7b015eb_review.mbox` with git am. Pinned source candidate: 7b015eb2a0824efb564830559d046b4456737661. Final audit tree: 9efbd28ef884a2232d7d29097f45eeb4de62002c. Mail series SHA256: 16ef3c6bca3ba70026bedb383fe5d8bcfc277f706d846ada8d55f0a02e74ae7a.

Three synthetic cases passed (17.764s). During a physically held typed memory read, sensory projection and an independently authorized responder progressed. The second ordinary monolith was still denied a lease. Known responder receipt allowed the original read to be consumed exactly once; unknown receipt blocked the next provider request; source revision canceled the stale read without exposing its result. Real signed accounting, broker, gateway, and typed read were exercised with local synthetic provider wires. The trusted launcher fixtures do not start the native dispatcher. Native namespace preflight failed, so full native dispatcher acceptance is NOT_RUN. No deployed runtime change, no real service call.

The mail series adds the reproducible tests and a narrowly scoped future authority contract. It does not implement ordinary-thread A/B/A preemption yet.


## Reproducing the review

The copy of `typed_read_park_7b015eb_review.mbox` in this checkout omits the Git mail footer and normalizes empty context lines. Its SHA256 is `16ef3c6bca3ba70026bedb383fe5d8bcfc277f706d846ada8d55f0a02e74ae7a`. The original at `1e46b01` has SHA256 `eb3a4ae75d1d6812a75c015213b874b35b09ef2ca8e0c1201ff0ab2b0ff40a1b`. Both copies produce the same Git tree on the base above.
