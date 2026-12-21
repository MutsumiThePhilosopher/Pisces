# Equal-state 256B independent G12
Nine exact pre-frozen candidate weights, 3 seeds each, same original Torch G12 commitment and exact world IDs/labels as earlier blind run. 512 worlds per 13 conditions, all state encodings complete before constructing shared queries. Each model separately initialized; no cross-model interaction. Exact new evaluator verified field-for-field with original scorer on public 8-world F02/F03/F04 probe. All raw gzip JSONL, per-candidate checksums `results/confirm_equal_state/RAW_SHA256SUMS`. Registry SHA 8b21a7d9464838d6ec50b5c79e671e1512933b8f81b39f5b2630ba50d0aadb43. Run ~66.26s wall / 67.71 CPU s; peak RSS300580KiB.

| Condition | Matrix 8x8 (256B) | GRU64 (256B) | LSTM32 (256B) |
|---|---:|---:|---:|
| F02-4 |99.886%|54.395%|54.199%|
| F03 revision/missing |99.170%|46.549%|46.663%|
| F04 32 distractors |97.298%|49.447%|49.870%|
| F02 8-entity OOD |95.508%|43.604%|43.913%|
| F04 length OOD |96.729%|49.333%|49.414%|

Matrix−GRU F02-4 +45.492pp CI[44.255,46.745], matrix−LSTM+45.687pp CI[44.417,46.956]; F04-32 +47.852pp/+47.428pp. Matrix 32 vs0 interference −1.693pp CI[−2.083,−1.302]. Learned dense matrix content-addressing is a useful inductive bias on this constrained public structured synthetic history distribution. Equal persistent byte state, not equal parameter count, compute, latency, hyperparameter optimization or open semantic input. No claim of general superiority for other task families or trained model scales. Original 1KiB B5 gate independent. Summary SHA 6f1a3aa89b0496217538e46a270d39f6a1c52875db8304ab7ce5515dfb5019be.
