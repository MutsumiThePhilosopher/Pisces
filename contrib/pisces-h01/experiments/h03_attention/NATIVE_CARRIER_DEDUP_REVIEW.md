# Exact native/shared workspace carrier correction

Review-only patch `native_carrier_dedup_2eae73f_review.patch`, SHA256 331fd8e90391fa43af858381583e35a715633a92a31b9974b4003b60c7f769e5. Apply after bounded recall pages. Original test candidate b4f5d1a3c42ec2602c24650c626d10c970ce914f / tree b79c17f707820cfb44c70eced432a77825193fad includes prior park diagnostics; independently applying this patch to the standalone paged recall tree ce2f4b476d8911d327c18f08127a2c85c5009f99 yields 775e1d2835883266edb117d1d0b2f001b84e9557.

Four matched synthetic Gateway tests pass (15.503 s). Identical already-presented card body removed from shared carrier only with exact id/ref/hash, body and work/source roots. Baseline/candidate refs, domains, shown, readset, first reply and candidate rows equal; ordinary consumption exactly once, withdrawn stale board zero. Same-label distinct sources both retained, missing image presentation falls back to ordinary shared carrier. Four tamper controls and warm-state replay verified. Raw packet length 5672 -> 5482 bytes (-190, 3.35%) in the exact fixture; no token cost or real-world semantic effect asserted. Real native dispatch and actual model not run. Existing signed scope and source current checks preserved; no extra scheduler or lifecycle.

## Reproducing the review

The local copy of `native_carrier_dedup_2eae73f_review.patch` omits Git mail footers where present and normalizes blank context lines. Its SHA256 is `331fd8e90391fa43af858381583e35a715633a92a31b9974b4003b60c7f769e5`. The original in `c65fdab` has SHA256 `37a339b1e09b73b293896e15876127c173ca04ebfd7ce575a074d0441fa3ec52`. Both copies yielded tree `775e1d2835883266edb117d1d0b2f001b84e9557` from tree `ce2f4b476d8911d327c18f08127a2c85c5009f99` in independent Git indexes.
