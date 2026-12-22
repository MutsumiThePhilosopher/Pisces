# Common recall and explicit saved-intention proof — limited opt-in review

After the stable H03 integrated candidate and common board series on exact ff6d95d4b3dc7130b2b5e9281caf4d4c410d48f3/tree775a9c6a102ff3362b163cf501b4c078a17cd66e, apply `common_recall_ff6d95d_review.patch` then `common_saved_intention_2556096_review.patch`. Verified independent clean index application reproduces 6bd06502698405a62c1cd89b4b7d0556c8c3cc99 and 0e069526e12e331e57bf5d1efce09e7fe13583d7 respectively. SHA256 1437e244a47d91e3b185c991898fa0b027261ba0cf3112c70182d5bd24c1bc6f and 18f032609219d8d65a0943c76143d5ac59eaef4546d6b72670c97f2f87631ced.

Recall stage 6/6 actual local synthetic tests, 26.388s: query-local source-bound nominations merge identical candidates once before existing common election; two matching consumers share card and each actually consumes, unrelated consumer receives neither content nor credit, candidate can lose to perception then enter on next generation, revision invalidates old proof, corrected source citation. Actual local stdio and HTTP adapter fixtures, no real model. Existing bounded candidate caps and scope guards remain.

Saved-intention stage 1/1 (4.173s): a saved explicit goal, question, next action and position survived owner restart but old duplicate rule suppressed common nomination. Reopen exact saved intention across signed owner epochs; same-epoch duplicate suppression is unchanged. Actual cold packet includes original source-bound intent, document position alone produces no fabricated intent. This does not prove original model self-captures intentions, or recovers intentions that were never saved.

Opt-in synthetic architecture only; ordinary default runtime unchanged, stable handoff unchanged, no actual deployment.

## Independent reproduction

The copy of `common_recall_ff6d95d_review.patch` here normalizes blank context lines and removes Git mail footers where present. Its SHA256 is `1437e244a47d91e3b185c991898fa0b027261ba0cf3112c70182d5bd24c1bc6f`. The original in `0395d6e` has SHA256 `011adfe1a72a09e9cc941bd9cb5a867c3dcd76e973d12ac99a88606870a00a67`. From tree `775a9c6a102ff3362b163cf501b4c078a17cd66e` both copies yielded tree `6bd06502698405a62c1cd89b4b7d0556c8c3cc99`.

The copy of `common_saved_intention_2556096_review.patch` here normalizes blank context lines and removes Git mail footers where present. Its SHA256 is `18f032609219d8d65a0943c76143d5ac59eaef4546d6b72670c97f2f87631ced`. The original in `0395d6e` has SHA256 `f06bf130facdeb9163e2c51209279c66973b680ca98e41b97af1ce28db21a6a6`. From tree `6bd06502698405a62c1cd89b4b7d0556c8c3cc99` both copies yielded tree `0e069526e12e331e57bf5d1efce09e7fe13583d7`.

Use the original intention-only patch solely to reproduce the earlier result. The later mail series starts at the recall tree and already contains this change. The consolidated patch in COMMON_ELECTION_REVIEW.md starts at the integrated H03 tree and supersedes both series.
