# Static pooled and no-state learned controls
Fixed six candidates: static64 pooled continuous vector plus count (260B), learned stateless64 (0B), three frozen seeds each, same exact earlier G12-Torch commitment and worlds; original matrix8 comparison (256B) reused exact raw from same independent holdout, not reevaluated based on outcomes. 13 conditions ×512 worlds per seed. Registry SHA b19acae818307e4ad342fdd7332d01ef724175f364548e9cc2e3fd7768ded63f. Raw JSONL gzip under `results/confirm_static_stateless`, manifest `RAW_SHA256SUMS`. Summary SHA 59d5d6f21cb715c7feeba1f27b6c6a8a867fca8d2afee0856ce7b7a20c8560f7.

| Conditions | Learned static64 | Learned no-state | matrix8 |
|---|---:|---:|---:|
| F01 clean |100.000%|25.521%|100.000%|
| F01 gap8 |49.544%|28.776%|100.000%|
| F02-4 |53.776%|24.089%|99.886%|
| F03 |46.729%|23.063%|99.170%|
| F04 baseline |49.512%|24.919%|98.991%|
| F04+32 |36.963%|24.919%|97.298%|
| F02 eight entities |43.734%|24.463%|95.508%|
| F04 long |34.570%|28.190%|96.729%|

Matrix F02-4 vs static +46.110pp CI[44.808,47.428]; vs no-state +75.798pp CI[74.023,77.539]. Static distractor loss −12.549pp CI[−14.355,−10.791], matrix −1.693pp. No-state near chance; its output invariant to F04 distractors is expected because history cannot reach model. Actual learned pooled static versus causal dense write state comparison useful on limited public feature distribution, not full semantics. Static 260 B differs by counter from exact 256B, no equal parameter/MAC claim. Full candidate freeze before scores, no model tuning on old holdout afterward.
