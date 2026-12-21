# Frozen main benchmark results

All values below means across the 3 independently trained seeds, each evaluated on the same 128 held-out worlds per family. Four-way chance 25%; no oracle-best tick selection.

| model | parameters | state B | MACs @0/@4 | mean train seconds | max process RSS MiB |
|---|---:|---:|---:|---:|---:|
| gru | 27588 | 256 | 369856/450496 | 2.54 | 366.3 |
| lstm | 14596 | 256 | 173120/210496 | 1.66 | 366.3 |
| static | 9732 | 260 | 54208/54208 | 0.70 | 366.5 |
| stateless | 7044 | 256 | 6976/6976 | 0.23 | 366.5 |
| gru_ff4 | 108988 | 256 | 450516/450516 | 2.35 | 371.6 |

RSS is running process high-water (all models in one sequential process), not per-model isolated peak. One CPU thread. MACs analytical, exclude nonlinearities and data movement; timings (actual, single episode, 16 evaluations) in raw files. Equal-MAC FF has a similar operation budget to GRU4 but more weights, not simultaneously parameter matched.

| family / model | 0 tick | 1 tick | 2 tick | 4 tick | 8 tick | zero | frozen after 4 | shuffled |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| delay / gru | 44.01% | 44.79% | 43.23% | 42.97% | 41.93% | 23.70% | 26.04% | 23.96% |
| delay / lstm | 46.09% | 46.09% | 44.79% | 43.75% | 41.67% | 24.48% | 24.22% | 24.22% |
| delay / static | 36.46% | 36.46% | 36.46% | 36.46% | 36.46% | 25.26% | 27.08% | 24.74% |
| delay / stateless | 26.04% | 26.04% | 26.04% | 26.04% | 26.04% | 26.04% | 26.04% | 26.04% |
| delay / gru_ff4 | 39.06% | 39.06% | 39.06% | 39.06% | 39.06% | 23.70% | 28.39% | 24.22% |
| relation / gru | 35.42% | 38.54% | 40.10% | 41.41% | 40.10% | 27.86% | 25.00% | 27.08% |
| relation / lstm | 41.93% | 41.67% | 41.67% | 39.58% | 39.58% | 29.43% | 25.00% | 28.91% |
| relation / static | 32.81% | 32.81% | 32.81% | 32.81% | 32.81% | 26.56% | 25.78% | 28.12% |
| relation / stateless | 24.48% | 24.48% | 24.48% | 24.48% | 24.48% | 24.48% | 24.48% | 24.48% |
| relation / gru_ff4 | 35.16% | 35.16% | 35.16% | 35.16% | 35.16% | 23.96% | 29.69% | 24.74% |
| dynamic / gru | 23.44% | 22.14% | 22.14% | 22.66% | 23.70% | 21.88% | 29.43% | 23.70% |
| dynamic / lstm | 19.79% | 20.57% | 20.83% | 20.57% | 21.09% | 24.48% | 29.43% | 22.92% |
| dynamic / static | 28.12% | 28.12% | 28.12% | 28.12% | 28.12% | 21.35% | 28.91% | 23.18% |
| dynamic / stateless | 23.70% | 23.70% | 23.70% | 23.70% | 23.70% | 23.70% | 23.70% | 23.70% |
| dynamic / gru_ff4 | 23.18% | 23.18% | 23.18% | 23.18% | 23.18% | 20.31% | 28.91% | 25.52% |
| twohop / gru | 38.54% | 38.28% | 38.80% | 40.10% | 40.36% | 26.04% | 29.69% | 25.26% |
| twohop / lstm | 42.71% | 42.19% | 42.45% | 42.71% | 41.15% | 26.82% | 29.43% | 27.86% |
| twohop / static | 40.62% | 40.62% | 40.62% | 40.62% | 40.62% | 25.26% | 32.55% | 26.82% |
| twohop / stateless | 28.12% | 28.12% | 28.12% | 28.12% | 28.12% | 28.12% | 28.12% | 28.12% |
| twohop / gru_ff4 | 35.68% | 35.68% | 35.68% | 35.68% | 35.68% | 25.78% | 30.73% | 25.26% |

## Fixed comparisons and bootstrapped descriptive intervals

| comparison | family | delta points | seed deltas | 95% paired bootstrap interval |
|---|---|---:|---|---|
| gru | delay | -1.04 | -1.56, 0.00, -1.56 | -5.47, 3.13 |
| gru | relation | 5.99 | 10.94, 3.12, 3.91 | 0.00, 11.73 |
| gru | dynamic | -0.78 | 0.00, -2.34, 0.00 | -5.73, 3.65 |
| gru | twohop | 1.56 | 0.78, 3.12, 0.78 | -3.39, 6.77 |
| lstm | delay | -2.34 | 2.34, -7.81, -1.56 | -9.38, 3.39 |
| lstm | relation | -2.34 | -0.78, -3.12, -3.12 | -7.03, 1.82 |
| lstm | dynamic | 0.78 | 0.78, 3.12, -1.56 | -3.91, 5.48 |
| lstm | twohop | 0.00 | -0.78, 2.34, -1.56 | -4.43, 4.69 |
| gru_vs_equal_mac_ff | delay | 3.91 | 3.12, -1.56, 10.16 | -4.95, 13.28 |
| gru_vs_equal_mac_ff | relation | 6.25 | 3.91, 5.47, 9.38 | -1.57, 14.06 |
| gru_vs_equal_mac_ff | dynamic | -0.52 | 1.56, -2.34, -0.78 | -7.81, 6.77 |
| gru_vs_equal_mac_ff | twohop | 4.43 | 0.78, 4.69, 7.81 | -4.17, 12.50 |

## History causal controls

| model | same current query / distinct history both accurate | changed prediction | cf accurate |
|---|---:|---:|---:|
| gru | 16.47% | 68.36% | 34.96% |
| lstm | 20.12% | 68.62% | 36.33% |
| static | 15.36% | 62.83% | 32.55% |
| stateless | 0.00% | 0.00% | 24.54% |
| gru_ff4 | 11.20% | 55.34% | 32.68% |

Counterfactual shifts all visible state assignments by +1 mod4, literal same query and valid history. No-state baseline cannot get both right. Base histories, counterfactual labels and outputs logged as individual predictions.

## Secondary fixed-clock and interference controls (post-registration, no tuning)
Externally held elapsed=4 while varying tick count. Learned core uses integer/clamped elapsed buckets, so different tick counts still change per-tick dt; this doesn't establish exact elapsed integration. Learned no-input ticks mutate state; freeze and clock-only controls. Extra unrelated facts pertain to distinct hash-bucket names, generated without consulting target or query and preserving true answer.

| family / model | fixed elapsed 4 ticks0 | ticks4 | ticks8 | clock-only4 | +4 unrelated | +16 unrelated | +32 unrelated |
|---|---:|---:|---:|---:|---:|---:|---:|
| delay / gru | 44.01% | 42.97% | 41.93% | 26.04% | 31.77% | 26.30% | 21.88% |
| delay / lstm | 46.09% | 43.75% | 41.67% | 23.96% | 35.68% | 25.26% | 21.88% |
| delay / static | 36.46% | 36.46% | 36.46% | 25.26% | 34.64% | 31.51% | 36.98% |
| relation / gru | 35.42% | 41.41% | 40.10% | 31.51% | 35.16% | 28.12% | 29.95% |
| relation / lstm | 41.93% | 39.58% | 39.58% | 31.25% | 33.59% | 29.95% | 30.21% |
| relation / static | 32.81% | 32.81% | 32.81% | 26.56% | 31.25% | 29.95% | 31.25% |
| dynamic / gru | 23.44% | 22.66% | 23.70% | 23.18% | 27.08% | 26.30% | 29.95% |
| dynamic / lstm | 19.79% | 20.57% | 21.09% | 25.52% | 28.91% | 25.00% | 24.22% |
| dynamic / static | 28.12% | 28.12% | 28.12% | 21.35% | 29.69% | 27.60% | 30.99% |
| twohop / gru | 38.54% | 40.10% | 40.36% | 22.92% | 33.07% | 25.78% | 26.56% |
| twohop / lstm | 42.71% | 42.71% | 41.15% | 24.22% | 32.81% | 26.56% | 26.04% |
| twohop / static | 40.62% | 40.62% | 40.62% | 25.26% | 39.84% | 30.47% | 31.77% |

## Two-hop distinguishing subset
Only **83 / 128** test worlds have different one-hop versus two-hop label; accuracy on other worlds cannot distinguish these computations. Also, hop=2 feature was deliberately unseen in training (zero-shot new-query feature), imposing input-dimension extrapolation; not broad cross-environment migration.

| model | original ticks0 | original ticks4 | original ticks8 |
|---|---:|---:|---:|
| gru | 32.13% | 31.73% | 32.13% |
| lstm | 36.55% | 36.95% | 36.55% |
| static | 38.15% | 38.15% | 38.15% |
| stateless | 31.33% | 31.33% | 31.33% |
| gru_ff4 | 32.53% | 32.53% | 32.53% |

## Conclusion
**FAIL** preregistered latent multi-step gain: mean GRU two-hop 38.54% at 0, 40.10% at 4, 40.36% at 8; no +5pp improvement vs 0 and FF control. One-hop relation gains 5.99pp at 4, but same task family, and confidence interval/transfer limits retained. LSTM two-hop fixed4 does not improve over 0. Dynamic prediction at ~chance across models: FAIL, not reason to increase internal ticks or add architecture names.
**PARTIAL** actual state memory: state interventions/paired histories change outputs and correctness; recurrent state yields above chance delay accuracy but reliability is low. Gradient to history write including earliest event is nonzero (raw first_step_gradient_norms, per_event_gradient_l2_after_train_at_4_ticks), proving connected optimization rather than adequate recall. No claims of PS-06/08/09 completion.
静态结构化编码不是自然语言模型；未测试否定、真实改写语义、开放语言、严格真实听力和无源码代码规划。Baseline frozen-weight state writing is not Plastic CTM or long-term matrix learning. N05/N06 upstream mechanisms tracked separately. Stated isolation relies on separate runner; this module alone is not enforcement proof.
