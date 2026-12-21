# H05-P0 architecture recommendation — final recorded evidence
Status: research report; main baseline, baseline diagnostic, CTM350 + 1200 exploratory, CMM/Plastic exploratory + confirmation, and learned-core process results below are complete. Separate registered and exploratory protocols retain original scores. No live Pisces changes, no GPU, no remote models, no new charge. Existing a1561f2 is only a development anchor; full H03/H02 acceptance remains unavailable.

## Result in brief
**Continue isolated CPU work with the smallest model sufficient for each target. Do not promote CTM, CMM or Plastic CTM into H05-alpha yet.** All initial main suites provide evidence of actual recurrent history influence, but neither useful additional computation on correctly discriminating unseen tasks nor separate long-term matrix and fast-weight benefits cleared the preregistered criteria. Some CMM/Plastic heldout OOD splits did outperform their equal-state controls; this alone did not establish direct B/P causal use. A stable fixed-size state and demonstrable OS post-seal isolation are real engineering achievements. They make the failures informative, not production readiness.

### Shared baseline (15 primary model runs, 5 architectures × seeds 11/23/47; 18 epochs)
| Model | Mean acc 0 ticks | 4 ticks | 8 ticks | paired same-query distinct histories both correct | state B | params |
|---|---:|---:|---:|---:|---:|---:|
| GRU | 35.35% | 36.78% | 36.52% | 16.47% | 256 | 27588 |
| LSTM | 37.63% | 36.65% | 35.87% | 20.12% | 256 | 14596 |
| static pooled | 34.51% | 34.51% | 34.51% | 15.36% | 260 | 9732 |
| no-state | 25.59% | 25.59% | 25.59% | 0% | 256 allocated inert | 7044 |
| GRU+wide no-latent-tick head | 33.27% | 33.27% | 33.27% | 11.20% | 256 | 108988 |

Four-way chance nominal 25%. Same test worlds across models. GRU4 vs cleared state 36.78% vs 24.87%, shuffled 25.00%, frozen after four events 27.54%. LSTM matched state bytes but different parameters and operations; both actual gradients reach oldest history write. Readout exact checkpoint roundtrip. Synthetic causal memory mechanism is supported, accuracy remains poor. Do not replace the fixed raw protocols with scores from easier tasks.

Pre-registered N03 complex gate required +5 pp on held-out TWOHOP vs 0 ticks and equal-compute FF. GRU twohop 38.54→40.10% (4 ticks, +1.56pp, paired descriptive 95% interval −3.39..+6.77), 40.36% at 8; wide FF four-tick MAC matching 35.68%, difference +4.43pp. LSTM 42.71% at 0 and 4 (41.15% at 8); static 40.62%. On 83/128 worlds where true two-hop differs from one-hop, GRU 32.13→31.73→32.13%, static 38.15%. Independent fixed external elapsed diagnostic does not restore advantage. This is a FAIL for the registered extra-computation claim. One-hop relation +5.99pp does not transfer to discriminating twohop. Dynamic predictions near chance (GRU4 22.66%, LSTM4 20.57%, static 28.12%), FAIL for dynamic skill; not a learned world model. Added 32 unrelated events drops delay GRU to 21.88% and LSTM 21.88%; memory interference severe.

Cost: 22.43s total training wall durations across 15 jobs; maximum running-process high-water RSS 380544 KiB (includes all earlier sequential jobs); per-model inference and MAC estimates separately logged. GRU+4 MAC 450496 vs expanded FF450516 (108988 params vs GRU27588). These controls approximate computation, not exact latency or simultaneous parameter match.
Files: baselines/results/{manifest.json,SUMMARY.md,supplemental.json,*-s*.json,*-s*.npz}; baselines/PREREG.md. Independent easier delay diagnostic (3 more seeds, 4096 train worlds, 50 epochs) at fixed0 yields 52.93%,58.79%,53.52%; paired both-correct34.57%,39.06%,36.91%. It fails separate preregistered ≥70% and >30pp over zero rule on the mean; does not repair main results. Files: baselines/results_diagnostic/SUMMARY.md and raw JSON, DIAG_PREREG.md.

### CTM reduced parity (12 runs, actual pinned upstream, 350 optimizer steps)
| Variant | mean heldout all-bit final | tail final | parameters |
|---|---:|---:|---:|
| CTM32 | 59.49% | 49.86% | 10382 |
| FF132 approx profile-FLOP match |65.83%|50.06%|146948 |
| FF32 approx parameter match |62.59%|49.89%|10048 |
| LSTM34 approx parameter match |59.93%|49.83%|10292 |

CTM initial all-bit 52.53% and final 59.49%, but tail mean change −0.59pp (individual −0.20,+0.59,−2.17 pp) fails preregistered all-seed positive/+5pp target; exact sequence 0 for all CTM seeds. OOD final all-bit 60.14%, tail 48.84%, no robust gain. Repeated stimulus remains visible in original design and cannot support N-closed or PS-06/08. Profile-counted FLOPs approximate; time and state/params differ. 37.47s summed original training wall; peak Linux process RSS 415132 KiB. 1200-step diagnostic repeats already inspected test split and is not a new blind test; don't replace registered 350 criterion. Full original D1024, length64, up to100 internal ticks, 200k optimizer steps on H100 not replicated. 
**1200-step extension (completed):** CTM64.28% all-bit,49.10% tail,0.065% exact; LSTM63.98/50.16/0.130%; FF32 69.80/49.33/0.065%; FF132 75.91/52.24/0.716%. CTM tail last-first −1.48pp (all three negative) despite higher shallow accuracy. 128.0s summed extension train time, all 24/24 trained checkpoints restored and scores/episode-level arrays independently verified across both series. No new blind holdout.
Files: upstream_ctm/PREREGISTRATION.md, results/aggregate.json and raw per-seed JSON, NPZ, verify_raw.log and verify_raw_1200.log; separate EXPLORATORY_EXTENSION.md and results_1200/.

### CMM/Plastic exploratory (15 trained runs, 5 × seeds 17/43/89; 240 steps)
| Variant | IID full correct | bytes/world state | params |
|---|---:|---:|---:|
| CMM full |50.26%|640|2788|
| CTM extended, state-byte matched |52.34%|640|1156|
| Plastic CTM full |50.26%|3328|1477|
| nonplastic CTM ext, state-byte matched |51.82%|3328|3157|
| nonplastic same size baseline |49.22%|448|997|

Direct query-specific ablations: CMM clear LTM 50.39%, swapped LTM 50.39%, no read 50.78%. Historical persistent no-write 41.28%; write ablation reveals path contribution but does not isolate query's LTM read because intra-event update still accesses LTM. Plastic clear P 50.00%, swap P 49.48%, no query P 50.00%; all-step injection off 47.27%; freeze P during multiple blank ticks 46.48% vs full multi 47.14%. Small effects and match failures mean no direct advanced-mechanism selection. Complete-state clear/swap mostly near chance; whole-state use present. Both run actual upstream cells with restricted custom four-class synthetic recall, not original tasks. Neither new-rule adaptation/old-task retention nor the generality of N/P competence shown. 
36.03s summed training wall; peak RSS370656 KiB. Two smoke groups are not included. Resource details and upstream licensing/paper constraints in upstream_memory/UPSTREAM_LOCK.md, raw/{cmm,plastic}*.json and exploratory_summary.json. **Independent confirmation (completed): 15 additional runs, new seeds 101/233/509 and different world stream prefixes, 1000 steps and 512 independent worlds per split.** 184,320 per-query oracle/prediction rows audited, both full cells pass whole-recurrent-state history mechanism criterion on all four splits; neither clears the preregistered advanced-architecture witness.

| Split | CMM full / equal-byte CTM | CMM clear B / no-read | Plastic full / equal-byte CTM | Plastic clear P / no query P | plain-width CTM |
|---|---:|---:|---:|---:|---:|
| IID |51.89/51.43|51.63/51.50|50.85/51.11|50.78/50.78|50.91|
| Delay OOD |46.81/41.60|46.55/46.55|47.40/38.67|49.02/49.02|44.34|
| Revision heldout |49.54/48.37|49.48/49.41|47.79/46.88|47.20/47.20|48.24|
| Revision+delay+noisy OOD |45.64/39.39|44.60/44.53|43.55/38.09|44.34/44.34|45.05|

Therefore there is a real local comparison gain (+6.25pp CMM, +5.46pp Plastic on hardest split, and +5.21/+8.73pp in delay OOD); the direct query LTM/P clear/read/disable effects do not reach the required ≥5pp loss. CMM swap B hardest45.70%, no persistent write40.17%, which is not direct read. Plastic swap P hardest43.42%, clear/off query actually improves slightly; no learned direct-query P contribution established. Plastic additionally underperforms same-width plain baseline on hardest split (43.55 vs45.05). The screening JSON reports both complex_candidate_witness=[] and NOT RECOMMENDED. Don't conclude all mechanisms universally fail; tested settings and task family only. 
Confirmation summed training wall150.27s, max process RSS370156 KiB; full CMM16.84s/seed, equal-byte CTM6.29s; plastic10.27s, extended9.36s, plain7.33s. Different parameter counts; state-byte matching exact, not strict equal FLOPs. Two independent processes restore exact logits (CMM640B; Plastic3328B), but this probe uses Python audit canary only, not full OS N09 enforcement. Files: upstream_memory/CONFIRMATION_PRE_REGISTRATION.md, confirmation_summary.{csv,json}, confirm/*.json, *.pairs.npz, snapshot_results/restore.log, counterfactual_results.json. CMM original Copy-100 measured GPU peak 22330.1 MiB in published conditions; does not imply our CPU RSS equals GPU memory need. No physical GPU measured; real microbatch/BPTT peak and GPU trial cost are NOT_RUN.

### N-closed harness engineering
Actual learned GRU seeds 11/23/47 × four task families: 12/12 checks passed, 5/12 classifications correct (tiny probe, not test accuracy proof). Each seal ack precedes synthetic history generation; true 256-byte state under 1024 cap, fresh worker only receives pinned model/approved deps + numeric state + query generated after restore ack, no post-seal unexpected reads/network, logits same as parent within tolerance; v2 numeric schema/profile hash rerun 18.50s total, max child RSS 290252 KiB, 256B state/777B wire, median readout 0.239ms vs median process 1.487s (initial run before profile hash 16.59s). Three additional exact same-query distinct-history pairs across 3 train seeds result in changed class for 3/3 and both correct 2/3 (six additional workers, tiny sample). Separate synthetic bootstrap-read canary now rejected by PermissionError; native open/socket/dup return EPERM after libseccomp TSYNC deny-default. Narrow trusted-core isolation PASS; whole-process native bootstrap syscall audit unavailable, so strict general N09 PARTIAL. Distinguish controlled negative probe socket attempts from unexpected activity. H-mixed fixture is local, no live API. Source: harness/SUMMARY.json, harness/results/manifest.json, harness/pairs/manifest.json, complete raw logs, review/INDEPENDENT_REVIEW.md; 5/5 harness and 8/8 baseline unit tests separately passed, CTM 3/3 tests passed; official PS-08 speech and no-source programming NOT_RUN. No blanket N09 claim for upstream probe experiments.

## Recommended next experiment, only with operator approval
1. **P0 data/representation repair first:** increase diversity and reliability, not train a bigger opaque stack. Learn name/entity binding on independently generated worlds, random 1–10 distractor entities (including collision checks), correction, negation, numerical/time ordering and compositional query families. Keep closed perceiver readouts small; first characterize frozen semantic encoder, then replace hand-coded slots when proven. Introduce withheld query combinations with all primitive tokens observed in training, then a genuinely new rule family. Keep task-specific truth logic solely in evaluator and preserve train/val/test disjointness. Compare direct and (0,1,2,4,8,16) ticks; fixed elapsed separately, same state budget, FLOPs, param ranges and actual wall. Declare target before blind test. Prefer simplest successful GRU/LSTM or static memory baseline, not technology names.
2. **CTM:** upstream parity smoke/reduced mechanism genuine, tail gate failed. If continued, test a task requiring additional inferential steps whose labels cannot be read from persistent raw stimulus or shallow prefix, held-out profiles, frozen/shuffled recurrence and stopping calibrated on valid set. Use original code where possible, scale steps only on separate held-out confirmation. Keep exact original scope separate.
3. **CMM:** only recommend LTM if fixed read-specific clear/no-read/swap causes a reproducible task deficit AND full architecture wins equal-state comparator, not just general history write or changed tensors. Revision/delay/interference control and old-state restoration. Consider a simpler trainable matrix as baseline before importing expensive mechanism.
4. **Plastic:** fixed weights after training, independent new association/rule exposure and retention of previously learned rule; fast weights must improve subsequent outcomes beyond whole recurrent state and equal-byte nonplastic control. Direct query clear/swap/freeze plus cross-process state transport; don't infer adaptation from entire-step interruption.
5. Preserve no-production, no API, no GPU posture. H05-alpha.1 only after actual causal baseline, N capability, H02/H03 interface acceptance and explicit decision; nothing advances based on implementation presence. H03 itself and PS-06/08/09 broad requirements remain unverified. 

