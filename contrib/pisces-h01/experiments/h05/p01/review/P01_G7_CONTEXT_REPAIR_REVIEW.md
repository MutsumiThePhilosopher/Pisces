# Fresh independent custom G7 context correction
Registry `p01/prereg/CONTEXT_FAST_FROZEN.json` SHA db9dc43d4e38e91e8edbe474f205ed459c620b86a9edf2c3f82399ee73f9e442. Nine candidate profiles corrected/original/equal-byte GRU, seeds617/641/689. All nine weights, training manifests and listed source hashes verified before opening fresh independent commitment 8cb8ba21f7b4cf6e5aaa1a026b7070fd7cc9e2ae9364ce6b5ce3cddb1ffba4e3. 5×512 worlds per candidate, same world/query/labels/strata across all. Slow weight hash fixed. Actual effective P off, clear, support frozen and donor swap; off=clear (sole activated state), swap=whole-state swap, not independent extra mechanisms. Original prior failed candidate preserved. Raw compressed full probabilities/predictions stored under registry evaluation outputs, every case SHA verified. Summary `results/G7_CONTEXT_REPAIR_INDEPENDENT.json` SHA 0190b1c974e526a91ffeb2cda1786adce64894c3ba1786c939974f0e009d9dad.

**Custom G7 primary PASS** (association with8 distractors, not official Sakana mechanism):
- Corrected new seen 99.821% (99.902/99.951/99.609), original81.071%, GRU25.765%. Corrected vs original +18.750pp CI [+17.367,+20.150]; vs GRU +74.056pp CI [+72.395,+75.667].
- Old knowledge before100%, after99.137%, loss−0.863pp CI [-1.107,-0.635], each seed -0.537/-0.635/-1.416pp, within -5pp. Original same fresh set loss−21.436pp, retention gain +20.573pp CI [+19.027,+22.087].
- Direct effective P-off deficit99.821pp, support gain99.756pp, swap donor direction99.821pp, actual swap target loss99.821pp. All seed signs and paired confidence thresholds met; reliability mean >80%.

| Other fixed strata | corrected new | old fast new | GRU new | corrected old retention Δ |
|---|---:|---:|---:|---:|
| association0 |100.00%|92.61%|31.53%|−0.10pp|
| association32 |94.53%|61.30%|20.25%|−7.88pp|
| affine in-family known support |99.87%|85.61%|19.89%|−0.23pp|
| affine in-family unseen target |97.92%|10.12%|19.17%|−0.23pp|
| affine combination heldout known support |99.97%|84.08%|24.41%|+5.11pp|
| affine combination heldout new_unseen |0.03%|8.72%|5.83%|+5.11pp|

The preregistered primary d8 passes, but at 32 distractors prior knowledge loss exceeds5pp, and unseen affine composition collapses catastrophically. Do not generalize to arbitrary online learning, rule extrapolation, or strict PS. Official CMM/Plastic CTM execution NOT_RUN. Correction training ~527 CPU-s (≈33% more than original fast, same 15,935 params/1024B/updates), independent all nine evaluation ~93 CPU-s; no GPU/API. The original G7 failure remains in separate report.

Separate strict isolation: 15/15 representative readouts have exact native logits and all boundary/hash checks PASS (3 candidates × 5 fixed strata). Behavior correct9/15: association old/new_seen each3/3, affine combo old0/3 and new_unseen0/3, new_seen3/3. Persistent1024 B, declared active2468 B. Source/weight/raw/plan hashes verified by `closed/g7_context/aggregate.py`; summary `closed/g7_context/AGGREGATE.json` SHA 51d40ca1b34077d85c17246c19c5fb0780fdcf24569a2cdbc8e3a900046ad748. Native trusted-bootstrap coverage remains PARTIAL. Gate pass does not reverse affine transfer failure.
