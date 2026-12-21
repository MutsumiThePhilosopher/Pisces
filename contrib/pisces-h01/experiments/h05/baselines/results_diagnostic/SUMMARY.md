# Frozen diagnostic (new simpler delay-only task)
Independent seeds 11,23,47; each 4096 training worlds ×50 epochs, 256 validation
and 512 test; no original main benchmark worlds. Same GRU64 architecture.
| seed | fixed0 | fixed4 | zero | frozen after 2 | same-query pair both right | train seconds |
|---|---:|---:|---:|---:|---:|---:|
|11|52.93%|53.71%|25.59%|22.85%|34.57%|9.53|
|23|58.79%|58.20%|26.76%|22.27%|39.06%|9.66|
|47|53.52%|52.73%|29.10%|23.24%|36.91%|9.27|
Pre-registered >=70% binding threshold FAIL. Partial genuine history use, not reliable
binding or proof of latent internal compute. All raw results and checkpoint hashes retained.
