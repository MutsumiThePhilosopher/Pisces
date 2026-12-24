# Temporal restraint DEV report
123501–123505: 30 synthetic base worlds, 7 later observable/authority conditions, 3 arms, 630 raw rows. CPU15.83s / wall15.87s / peak RSS47180 KiB. No API, no external effects. Original V4 frozen. Histories and feedback generated before current target, same public setting paired across cases. Run1 failed before persistence because C01 correctly denied cross-source revision of a user record by a tool receipt; saved failure note, corrected to independent observation. No learned mechanism changed.
 
Response-only B0 had no actions. B2m matched structural and B7m hybrid+masked both compact, outcomes identical (30 worlds per variant):
 
|Later evidence/authority|Actual inquiries|Verified local drafts|Still unknown|
|---|---:|---:|---:|
|Missing necessary input, valid reply|30|30|0|
|Independent record resolves missing input, useful|0|30|0|
|Independent record resolves missing input, clear|0|0|0|
|Quiet authority, useful complete input|0|30|0|
|Quiet authority, missing input|0|0|30|
|Verified goal_status=handled|0|0|30|
|No response|30|0|30|
 
All repeated inquiry events zero, JSON recovery mismatches zero. No task command. First-action timing in raw; fixed ticks5/6/7 not a live calendar. Quiet period extends beyond tested window; deferred notification and future re-election after quiet expiry NOT_RUN. 
 
## Critical adversarial diagnostic
Hold source/ref/time/key fixed and change verified goal_status value from handled to ongoing. Both arms also ask 0/30 and draft 0/30. Hence apparent suppression is schema/utility out-of-distribution abstention and cannot be credited as identifying fulfilled goals. The existing structured scope schema is brittle to new observable dimensions; goal lifecycle discrimination FAIL/PARTIAL, not PASS. Need trustworthy current goal-state semantics independently of learned feature schema; do not hardcode evaluator labels into policy. 
 
Main raw results/temporal_stress_corrected/, post-DEV diagnostic raw results/temporal_stress_ongoing_diagnostic/. Synthetic mock effects only. No evidence of real semantic care, no native integration or production approval. Strong simple baseline ties hybrid.
