# Scheduler: eliminate duplicated mutable shadow state

Exact public base 1c84d368920ba2d5394fc06443c91a193e2695fb, tree
c2ac0f0a3445c75846d5d54da8bf138be1b43877. The adjacent two-commit mbox
reconstructs the previously integrated review candidate and the further
small refinement. Expected final tree daab56e012ab7e80cdcdd1f0a329d7de5e5af7d4.
Apply only in an isolated checkout; no production deployment.

Remove two mutable Python fields (`allowed`, `flash_exploration`).
Actual foreground authorization now derives from the existing started
foreground/current task identity, including completed-but-not-retired
task. Independent responder/borrowed followup/notes permissions and all
existing guards remain. Starting a fresh Flash thread is derived from the
signed runtime row only after actual start. An abandoned signed lease
is preserved as evidence and does not masquerade as a started activity.
The same signed marker persists through later ordinary routing.

Observed offline: first fresh thread used a fake Flash adapter, second ordinary
thread used a fake Terra adapter. Scoped post-admission revocation preserved
the signed marker but did not authorize/launch the declined activity.
18/18 integration and shadow-state tests passed in 45.951s; prior exact
integrated baseline failed the two new state/abandoned-marker tests and
passed two behavioral controls (11.073s). Distinct initialized owner
instance fields 33 -> 31. Explicit if/await counts in authorize, opportunity,
finish and shutdown unchanged in the additional refinement. This is a real
state-count reduction atop earlier correctness fixes, not a claim that
all scheduler branches are simpler. Fixed rest policy remains unchanged
in this candidate, to be investigated separately. No actual model calls.
Full native/managed archive validation remains open. Mbox SHA256:
0ad6bbdfc77cf680e2cd0a1fb266110a33ca86bc2c376497975bbb5ea012170d.


## Reproducing the review

The copy of `refined_scheduler_1c84d36_review.mbox` in this checkout omits the Git mail footer and normalizes empty context lines. Its SHA256 is `0ad6bbdfc77cf680e2cd0a1fb266110a33ca86bc2c376497975bbb5ea012170d`. The original at `f7f8547` has SHA256 `0632ab4ba99838f09ee2bfa9a0480be18dedc844712d95a5cbe557f927d38a7d`. Both copies produce the same Git tree on the base above.
