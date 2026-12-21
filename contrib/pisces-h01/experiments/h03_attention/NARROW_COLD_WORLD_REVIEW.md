# Retain still-elected world evidence across narrow cold reconstruction

Review-only patch after continuation retention. `narrow_cold_world_5ed49de_review.patch` SHA256 deccdccff3e2199e30b6d08b714d5d58f779a96b06123ed3924dc1057923b80f. Original tested candidate 036f065dd84adb0777c5bade6ae93dfd0b023b2b/tree b2429f6eb6cb9d94f42697999251d63f8b273f08. Applying independently to e0e19d1b9a3ee110f9bc3392b2c83a8903edd26d yields 9c0911b58415c833fc45afa293cbc849f3eb5b89 without previous diagnostics.

A narrow actual synthetic DeepSeek HTTP packet lost an earlier selected still-current world card after transcript drop (matched old failure 5.088 s). Candidate 4/4 pass in 19.453 s, narrow/wide cold restoration and narrow/wide source change replacement. No permission or TTL changes; current still-elected card can be considered regardless of provider target. Original first narrow fixture incorrectly expected wide-only kind; negative preserved in private checkpoint. Selected state and validated source remain authoritative, not provider cache. Real production model/dispatcher not run and no deployment.

## Reproducing the review

The local copy of `narrow_cold_world_5ed49de_review.patch` omits Git mail footers where present and normalizes blank context lines. Its SHA256 is `deccdccff3e2199e30b6d08b714d5d58f779a96b06123ed3924dc1057923b80f`. The original in `c65fdab` has SHA256 `c08c97b4a2599dfe02efc54ee137f01f9e41d4acd908da51e8debec765036df0`. Both copies yielded tree `9c0911b58415c833fc45afa293cbc849f3eb5b89` from tree `e0e19d1b9a3ee110f9bc3392b2c83a8903edd26d` in independent Git indexes.
