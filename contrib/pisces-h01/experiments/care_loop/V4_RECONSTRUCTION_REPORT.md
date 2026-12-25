# V3.1/V4 reconstruction report
The prior executor was lost; R2 checkpoint restored V2/V3 original raw, but V3.1/V4 original raw and source were absent. Reconstructed scripts and new outputs are separately named and must not be described as recovered original evidence. Original V3.1/V4 findings were observed before loss; new runs below independently support their main findings.

## V3.1 same DEV regression
92501–92505, 3240 rows, CPU 43.70 sec. Canonical ID only: matched structural B2m actual mock inquiries remain 120/120 and verified help changes 30/60→60/60, zero false/duplicate. Full B7 and B7m remain 20/120,35/60. Raw at results/pilot_dev_v31_reconstructed/.

## V4 new independent DEV
113501–113505, 360 cases/2160 arm-world rows. 30 public opposite-answer pairs identical, zero exact future-context overlap with prior feedback. CPU46.19s / wall46.30s / peak RSS137856 KiB. No API/GPU/real-world effect. Six equal-budget arms:

|Arm|Actual mock inquiries /120|Verified draft help /60|False asks/help/duplicates|Accepted proof records|Attention capacity failures|
|---|---:|---:|---|---:|---:|
|B2m full|120|60|0/0/0|180|0|
|B2m compact|120|60|0/0/0|180|0|
|B7 full|16|34|0/0/0|50|130|
|B7 compact|120|60|0/0/0|180|0|
|B7m full|16|34|0/0/0|50|130|
|B7m compact|120|60|0/0/0|180|0|

Across accepted records there were no mismatched proof sets and no unauthorized refs. Compact learned arms max104 full refs with charge937B. Raw at results/pilot_dev_v4_reconstructed_fresh/. Separate prior V4 seeds 103501–103505 declared for reproduction only, not run after restoration; frozen original numbers no longer raw-verifiable. New seed run gives analogous independent DEV result. Source/visible/evaluator checks retained in raw/hashes.

## Interpretation
Compact proof restores usable admission capacity without truncation or replacing true provenance. It does **not** provide learned hybrid advantage over the matched simpler structural baseline here. A1/A2 are actual local mock effects gated by historical typed feedback and fixture truth, not spontaneous natural-language goal learning or verified real care. A3 no current task remains fixture level. Formal confirmation, real chat data, semantic model and production remain NOT_RUN. Original audit risk about host revocation generations also remains open.
