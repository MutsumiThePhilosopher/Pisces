# Follow-up: signed synthetic review generation fence (candidate only)

Base: recovered synthetic native candidate patch (SHA f98d24ed...); apply this
incremental diff only after that patch in a separate source copy. It has NOT
been applied to the formal repository. Default-off legacy carrier retained;
production remains HOLD.

## Negative result before strict generation binding

Actual native signed temporary synthetic review-control stream rev1 positive,
rev2 edited withdrawal, rev3 edited regrant during fake Codex pending response.
Host callback checks current signed stream head but supplies same reviewed
content on regrant. Existing candidate proof depends on native owner epoch and
grant but not the within-epoch host review generation.

Observed old row alive/pending Gateway valid:
before=(true,true), revoked=(false,false), regranted=(true,true);
old pending result usable=true, native action count zero.
The source evidence itself was not revoked, only explicit synthetic review
authority. This shows a concrete fixture authorization resurrection, not a
real user-facing loss. First attempted revisions with final phase violated
native "final_segment" and never committed; corrected using edited as required
by existing Inbox revision protocol. Negative probe remains in legacy mode
even with strict patch present.

## Strict optional fixture fix

Gateway(...,care_review_epoch=True,care_reviews=...); only the prior
informed_test synthetic non-external native workspace configuration, additionally
requires image_recall disabled. Review adds authority_ref, the exact current
signed synthetic.care-review observer event on a deterministic goal-specific
stream. Check event owner epoch/grant, scope/thread/subject/goal, allowed=true,
generation=native monotonically increasing Inbox revision, exact typed payload,
actual current stream and permission dependency resource. Signed review ref
is a publication parent and part of proof identity, not a model-visible
source_ref; strict fixture Inbox.visible hides reserved control observations.
Native pending dependency version extends existing readset; no extra ledger.
Host callback is still trusted fixture input, never real model permission.

Positive test: old reviewed card and pending packet valid before revoke; after
signed revoke and new signed regrant they remain invalid WITHOUT refresh.
Old result unusable, then fresh board generation/packet succeeds. Full new
Journal/Gateway/native owner epoch preserves previous signed history but refuses
old authority even if callback still returns it; fresh signed rev4 tied to
new grant/epoch restores valid card. Independent actual native fake-wire calls,
no real action. Legacy candidate and ordinary workspace tests unchanged.

Limitations: this is informed_test-only synthetic permission observer, not
production signed owner authorization. No proof of real-world authority,
cross-process/cross-provider atomicity, callback resource isolation, thread
migration, shared/paired scopes, hidden-source recall outside this strict mode,
or real effect execution. Regrant always requires fresh selection and native
validity, but this candidate is not a deployment or a new permission system.

Reproduce in sibling copy after recovered native_candidate_patch:
patch -p1 < generation.patch
PYTHONPATH=.:tests PYTHONDONTWRITEBYTECODE=1 python -m unittest experiments.care_loop.test_review_generation experiments.care_loop.test_review_generation_probe.ReviewGenerationProbe experiments.care_loop.test_native_workspace_candidate test_common_board_native test_cognition_attention -v

Frozen test result: **11/11 PASS, 33.172s** (strict pending+restart 1,
legacy generation negative 1, prior candidate 1, ordinary native common
board 4, native attention 4). The negative PASS is successful reproduction,
not absence of vulnerability. Incremental patch dry-run check PASS.
SHA256 96dc17b0e5d2ea3e0fe076a1948285ea0076918d298063f2e997826246f69298.
