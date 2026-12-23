# Pisces

[中文](README.zh-CN.md) | English

> **Current development branch:** [`maintenance/checked-handoff`](https://github.com/MutsumiThePhilosopher/Pisces/tree/maintenance/checked-handoff) · validated source snapshot [`17032d7`](https://github.com/MutsumiThePhilosopher/Pisces/commit/17032d777e9412b23ada44d8d596d79c992ee8be) (2026-12-23). This is the integrated H01/H02/H03 runtime with H04/H06-CWM components, including V4.6. The integration run reported 1,203 passing offline tests; live operation is pending. The GitHub default branch `main` serves as this project index and preserves the early prototype. Start with the [current source checkout](#41-current-h-series-runtime) below.

**A cognitive architecture research project for persistent artificial agency.**

What happens to an intelligent agent after a conversation ends? Can it remember past experiences, take an interest in things it does not yet understand, revise its beliefs in response to new observations, and continue developing its own train of thought during periods without external input?

Pisces turns these questions into computational mechanisms that can be implemented, observed, tested, and challenged. It begins with a persistent cognitive agent inhabiting a digital environment and investigates how perception, memory, prediction, attention, intrinsic motivation, action, and learning interact. Its long-term objective is a form of general artificial life with a continuous history, autonomous activity, and the ability to adapt.

Pisces is currently a research prototype. Its H series builds on the persistent runtime and trajectory mechanisms of [Headlong](https://github.com/laude-institute/headlong). In parallel, H05 explores local neural states that could support cognitive activity without a language-model call at every step or repeated access to the original text of past experiences.

## 1. Research questions

A conventional request-driven agent starts when given a task and ends its computation once that task has been addressed. Pisces places each such episode within a much longer history of activity.

| Research direction | Question |
|---|---|
| Temporal continuity | Can interaction, background thinking, action, and perception share a long-term history that survives interruptions and restarts? |
| Memory and belief | Can an agent form different judgments from different past experiences, distinguish what others reported from what it verified firsthand, and revise old beliefs as evidence changes? |
| World models | Can it predict what will happen next, learn from prediction errors, and choose informative observations under uncertainty? |
| Attention and the global workspace | When perceptions, memories, unfinished thoughts, and intentions compete for limited computation, what should determine the next step? |
| Interoception and intrinsic motivation | Can an agent register its resources, capacities, unresolved questions, and feedback from previous activity, and gradually form preferences about exploring, resting, persisting, or changing direction? |
| Non-textual cognition | Can continuously maintained neural states retain experience and support useful internal computation without new external input or intermediate language generation? |
| Intersubjectivity and action learning | Can an agent get to know others over time, adapt its behavior to observed consequences, and transfer experience to unfamiliar digital environments? |

These questions cover the main domains of the original PS-01 through PS-28 requirements. The H01 [implementation and evidence tracking matrix](https://github.com/MutsumiThePhilosopher/Pisces/blob/maintenance/checked-handoff/contrib/pisces-h01/docs/tracking.md) documents the existing mechanisms and the tests still required for each objective.

## 2. Architecture

The H series retains Headlong's native trajectory and tool system, and builds continuous cognition, resource-bounded scheduling, memory, and evidence management on that foundation. Neural continuity is currently studied in an isolated research environment.

The diagram illustrates the division of responsibilities along this research path. Solid lines represent existing H-series engineering paths; dashed lines represent prospective H05 integration points that remain to be validated. Section 3 distinguishes the implementation status of individual branches.

```mermaid
flowchart TD
    E["External events · perception · conversation"] --> J["traj / Journal<br/>Append-only experience and evidence"]
    J --> B["Experience, beliefs, predictions, memory index"]
    J --> C["Observable resources and cognitive activity"]
    B --> W["Bounded workspace<br/>Candidates, competition, presentation, broadcast"]
    C --> W
    W --> S["Cognitive scheduling · permissions · budget"]
    S --> T["Monolith / native thinker"]
    T --> P["Language-model adapters<br/>Terra / Flash and other backends"]
    P --> T
    T --> A["Action proposals and bounded tool execution"]
    A --> R["Execution receipts, observation, feedback"]
    R --> J
    J -.-> N["H05 local neural state<br/>Learned memory · recursive computation · fast weights"]
    N -.-> B
    N -.-> W
    C -.-> N
```

### History, cognition, and runtime boundaries

- **A single history.** Headlong's `traj` records experiences in append-only JSONL trajectories. The H series connects the Journal, worksets, evidence revisions, and action outcomes to this history; indexes and projections can be reconstructed from it. An action proposal, a model output, and confirmation of an actual effect are distinct events.
- **Continuous cognition.** The native Monolith advances cognitive activity. Incoming messages, tool execution, replies, and subsequent cognition can be coordinated through different paths. A message can become part of an ongoing activity without discarding the work already in progress.
- **World and experience.** Structured representations cover entities, relations, time, sources, predictions, and observations. Reports, inferences, direct observations, and unknowns are distinguished. Prediction errors become questions that can be investigated later.
- **A bounded workspace.** Cognitive candidates from different sources compete for limited presentation capacity. Source references, versions, and evidence of actual presentation are retained, while candidates not selected can await a later opportunity. The H03 shared workspace is a discrete cognitive architecture; learned neural attention remains a research direction.
- **Multiple model backends and context.** H01 dual and H03 can coordinate different model backends and sessions around a single identity. Expression, reading, thinking, computation, and outbound communication have separate accounting and permission boundaries. A context window is a resource budget: cache prefixes, source scope, and the input actually accepted by the provider matter as well.
- **Local neural continuity.** H05 investigates bounded, learnable neural states, persistent updates, input-free advancement, and fast-weight plasticity. Its experiments ask what neural state can retain and whether additional internal computation changes behavior for the better. The existing runtime continues to govern actual actions, identities, messages, and factual records.

## 3. Development roadmap and versions

The integrated H-series branch is the current development entry point. The other branches retain independent experiments and earlier milestones.

| Version / branch | Research theme and status |
|---|---|
| **[`maintenance/checked-handoff`](https://github.com/MutsumiThePhilosopher/Pisces/tree/maintenance/checked-handoff)** | **Current H-series integration.** H02 internal dynamics, H03 cognitive workspace and dual-model runtime, H04/H06-CWM source-bound observation, belief, prediction, evidence revision, and experience adoption. The integration acceptance recorded 1,203/1,203 offline passes and an independent release-package check; live validation remains pending. |
| [`owl/h04-h06-cwm-v4.6`](https://github.com/MutsumiThePhilosopher/Pisces/tree/owl/h04-h06-cwm-v4.6) | Original CWM V4.6 offline research candidate: 27/27 archived fixture cases, source-bound observations and forecasts, explicit adoption of verified experiences, typed inquiry criteria. Integrated into the current branch; the isolated original is retained for reproduction. |
| [`owl/h03-h02-source-rc`](https://github.com/MutsumiThePhilosopher/Pisces/tree/owl/h03-h02-source-rc) | H02/H03 source release candidate: continuous internal dynamics, intrinsic motivation, attention, shared workspace and recovery. Its offline acceptance is preserved independently. |
| [`pisces/h01`](https://github.com/MutsumiThePhilosopher/Pisces/tree/pisces/h01), [`pisces/h01-dual`](https://github.com/MutsumiThePhilosopher/Pisces/tree/pisces/h01-dual), [`owl/h01-dual-integration`](https://github.com/MutsumiThePhilosopher/Pisces/tree/owl/h01-dual-integration) | Headlong-based continuous experience, dual-backend cognition, context and memory foundations. |
| [`H03-alpha.1`](https://github.com/MutsumiThePhilosopher/Pisces/tree/H03-alpha.1), [`codex/h03-alpha.2`](https://github.com/MutsumiThePhilosopher/Pisces/tree/codex/h03-alpha.2), [`owl/h03-alpha.3`](https://github.com/MutsumiThePhilosopher/Pisces/tree/owl/h03-alpha.3) | Historical shared-workspace, unified cognition and attention development milestones. |
| [`owl/h05-p0`](https://github.com/MutsumiThePhilosopher/Pisces/tree/owl/h05-p0/contrib/pisces-h01/experiments/h05), [`owl/h05-p0.1`](https://github.com/MutsumiThePhilosopher/Pisces/tree/owl/h05-p0.1/contrib/pisces-h01/experiments/h05/p01) | Isolated local neural-continuity research: bounded memory, learning, latent deliberation and fast-weight experiments. Public evidence remains separate from the service runtime. |
| [`main`](https://github.com/MutsumiThePhilosopher/Pisces/tree/main) | Repository landing page and archived early digital perception and experience-learning prototype in `contrib/pisces/`. |

H04/H06-CWM brings observations, provenance, conflicting reports, prediction settlement, and accepted experience into the cognitive path. The next major capability is open semantic world learning: acquire new concepts and relations from ordinary experience, revise them as evidence changes, and apply them to unfamiliar real tasks. H05 separately investigates learned neural state and non-textual cognition.

### H05: selected research results

H05-P0 ran reduced experiments on simple recurrent models, Continuous Thought Machines (CTM), and CMM / Plastic CTM mechanisms. It established controls for state capacity, process isolation, and ablations. Poor performance on complex memory and deliberation motivated a redesigned learning foundation in P0.1.

P0.1 uses publicly specified structured event features, synthetic worlds, CPU training, independently preregistered seeds, and bounded neural states. Its primary independent comparisons use three training seeds and 512 independent worlds per condition (shared across seeds); smaller diagnostic, upstream, and feasibility runs have their own protocols. Questions are generated after historical state encoding. Closed readouts use a separate process supplied with the current question and numeric state.

| P0.1 experiment | Result |
|---|---|
| Content-addressed memory (G1/G2) | The 1 KiB learned matrix passed the controlled basic-memory and interference gates. In the 256 B comparison, four-entity memory accuracy was 99.89%, versus 54.39% and 54.20% for the GRU and LSTM with equal persistent state capacity. |
| State-conditioned updating (D01) | The first repair failed to meet the gate across all training seeds. After combining role-aware addressing and state-conditioned writes, the three seeds scored 99.51%, 99.90%, and 99.61%. Accuracy on genuinely changed targets was 99.56%, versus 22.88% for the resource-matched x-only control. Existing attributes were retained at 99.84% after inserting relation events. |
| Fast-weight learning (custom G7 primary condition) | The initial candidate showed substantial learning of new associations but lost approximately 20.36 percentage points on old memories. After correction, new association accuracy reached 99.82% and old-memory degradation fell to approximately 0.86 percentage points. Disabling effective fast weights sharply reduced accuracy. Important weaknesses remain with 32 interfering events and unseen rule combinations. |
| Query-conditioned recursive computation and input-free internal advancement (G3/G4/G5) | The initial independent confirmation did not meet the preregistered improvement gates. Computation and state changes were real, but did not achieve the required advantage over matched-compute alternatives on complex combinations. |

G7 here refers to the primary condition of the custom fast-weight experiment; the official CMM / Plastic CTM experiments were not rerun in P0.1. Memory, state evolution, useful deliberation, and intrinsic motivation are distinct research objectives. Real long-term experiences, open-ended semantics, non-textual impressions, effective continuous deliberation, and actual H02/H03 integration still require independent validation.

Research code, data-generation protocols, pinned parameters, and result indexes are documented in the [H05-P0 README](https://github.com/MutsumiThePhilosopher/Pisces/blob/owl/h05-p0/contrib/pisces-h01/experiments/h05/README.md) and the [H05-P0.1 research directory](https://github.com/MutsumiThePhilosopher/Pisces/tree/owl/h05-p0.1/contrib/pisces-h01/experiments/h05/p01).

## 4. Getting started

For an initial introduction, run the offline tests in a clean directory. These do not require accounts, online inference services, personal chat records, or a GPU.

### 4.1 Current H-series runtime

Clone the current development branch. To reproduce the December 23 acceptance snapshot, check out `17032d7` explicitly:

```bash
git clone --branch maintenance/checked-handoff --single-branch \
  https://github.com/MutsumiThePhilosopher/Pisces.git Pisces-H
cd Pisces-H
# For the fixed acceptance snapshot:
git checkout --detach 17032d777e9412b23ada44d8d596d79c992ee8be
git rev-parse HEAD
cd contrib/pisces-h01
admin/headlong-h01-lab preflight
parent=$(mktemp -d)
examples/offline.sh "$parent/trial"
export HEADLONG_H01_CONTROL="$parent/trial/private"
bin/pisces-h01 status
bin/pisces-h01 doctor
```

The offline example uses a synthetic identity and a model stand-in to exercise a complete loop of hypothesis, prediction, observation, native cognition, and reconstructible projections. It finishes with the budget paused and extensions disabled.

Recommended requirements: Linux, an ordinary user account, Python 3.12, Git, Bash, SQLite 3.38+ (with JSON support), jq, Perl, GNU coreutils, util-linux, Bubblewrap, libseccomp2, openssl, and working unprivileged user and network namespaces. See the [operations guide](https://github.com/MutsumiThePhilosopher/Pisces/blob/maintenance/checked-handoff/contrib/pisces-h01/docs/operations.md) for precise dependencies, limitations, and rollback procedures.

Run the independent regressions from the same directory:

```bash
export H01_EVIDENCE="$(mktemp -d)"
export PYTHONPATH=.:tests
python3 -B tests/reap.py python3 -B -m unittest -v \
  test_h03_shared_mind test_h03_compare test_h03_unified test_h03_mailbox \
  test_h03_period test_period_epoch test_period_pair test_readout_epoch
```

For full test paths, evidence files, and runtime requirements, see the [verification record](https://github.com/MutsumiThePhilosopher/Pisces/blob/maintenance/checked-handoff/contrib/pisces-h01/docs/verification.md) and [unified cognition and expression](https://github.com/MutsumiThePhilosopher/Pisces/blob/maintenance/checked-handoff/contrib/pisces-h01/docs/h03-alpha.2-unified-agency.md). Real model backends and messaging channels are enabled separately within an explicitly authorized test identity. Do not let two controllers operate the same official identity simultaneously.

See the [CWM V4.6 research record](https://github.com/MutsumiThePhilosopher/Pisces/blob/maintenance/checked-handoff/contrib/pisces-h01/experiments/cwm-v4.6/README.md) and [dual-backend runtime guide](https://github.com/MutsumiThePhilosopher/Pisces/blob/maintenance/checked-handoff/contrib/pisces-h01/docs/dual.md) for mechanisms and reproduction conditions.

### 4.2 Archived early prototype (`main`)

Linux and Python 3.12:

```bash
git clone --branch main --single-branch https://github.com/MutsumiThePhilosopher/Pisces.git Pisces-early
cd Pisces-early
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
cd contrib/pisces
python3 -m unittest -v test_panel test_notice_score test_fresh_study test_independent
```

These tests cover sound-location association, image preprocessing for window titles, duplicate notifications, empty histories, and competing schedules. Test inputs are generated locally by default.

On Linux with unprivileged user namespaces, you can also check schedule changes, restart, revocation, and retrospective recall:

```bash
# From contrib/pisces/ on main
python3 reap.py unshare --user --map-root-user --net \
  python3 -m unittest -v test_calendar_round test_autobiography \
  test_replay.ReplayTests.test_reschedule_hard_restart_late_result_and_revoke
```

This requires Bash, jq, flock, Bubblewrap, and util-linux. Full audio, vision, or browser experiments have additional dependencies. Tests requiring unavailable private histories or external samples explicitly skip those cases.

### 4.3 Local neural research (H05)

```bash
git clone --branch owl/h05-p0 --single-branch \
  https://github.com/MutsumiThePhilosopher/Pisces.git Pisces-H05
cd Pisces-H05/contrib/pisces-h01/experiments/h05
```

Follow the [README](https://github.com/MutsumiThePhilosopher/Pisces/blob/owl/h05-p0/contrib/pisces-h01/experiments/h05/README.md) and CPU dependency manifest in this directory to prepare a dedicated environment, run baselines, and exercise closed readouts. The experiments use Linux, Python 3.12, NumPy, PyTorch CPU, and libseccomp for strict process isolation. P0 and P0.1 record their configurations and results separately; use a disposable copy for reproduction to preserve the original evidence.

For the newer learning-foundation studies, use the separately published [P0.1 research branch](https://github.com/MutsumiThePhilosopher/Pisces/tree/owl/h05-p0.1/contrib/pisces-h01/experiments/h05/p01) and its own pinned dependencies, protocols, and reproduction instructions.

## 5. Repository guide

Choose the entry point corresponding to the branch you are studying.

| Directory or file | Purpose |
|---|---|
| [`contrib/pisces/`](https://github.com/MutsumiThePhilosopher/Pisces/tree/main/contrib/pisces) | Early experiments in digital perception, prediction, experience learning, observation, and action |
| [`bin/`](https://github.com/MutsumiThePhilosopher/Pisces/tree/maintenance/checked-handoff/bin), [`thinkers/`](https://github.com/MutsumiThePhilosopher/Pisces/tree/maintenance/checked-handoff/thinkers) | Native Headlong trajectory, context, thought loop, memory, model, and tool mechanisms |
| [`contrib/pisces-h01/pisces_h01/`](https://github.com/MutsumiThePhilosopher/Pisces/tree/maintenance/checked-handoff/contrib/pisces-h01/pisces_h01) | Events, world representations, beliefs, predictions, resources, experience, and continuous cognition |
| [`continuity/`](https://github.com/MutsumiThePhilosopher/Pisces/tree/maintenance/checked-handoff/contrib/pisces-h01/pisces_h01/continuity) | Workspace, cognitive scheduling, sessions and model backends, incoming and outgoing messages, permissions, and receipts |
| [`contrib/pisces-h01/docs/`](https://github.com/MutsumiThePhilosopher/Pisces/tree/maintenance/checked-handoff/contrib/pisces-h01/docs) | H-series operations guides, verification records, design descriptions, and requirements tracing |
| [`contrib/pisces-h01/tests/`](https://github.com/MutsumiThePhilosopher/Pisces/tree/maintenance/checked-handoff/contrib/pisces-h01/tests) | Runtime regressions, model stand-ins, recovery, permissions, workspace, and context comparisons |
| [`contrib/pisces-h01/experiments/h05/`](https://github.com/MutsumiThePhilosopher/Pisces/tree/owl/h05-p0/contrib/pisces-h01/experiments/h05) | H05 isolated CPU studies, pinned data, training, ablation, and closed readout |
| [`contrib/pisces-h01/experiments/h05/p01/`](https://github.com/MutsumiThePhilosopher/Pisces/tree/owl/h05-p0.1/contrib/pisces-h01/experiments/h05/p01) | P0.1 learning-foundation mechanisms, independent protocols, and research evidence |
| [`design/`](https://github.com/MutsumiThePhilosopher/Pisces/tree/maintenance/checked-handoff/design), [`CHARTER.md`](https://github.com/MutsumiThePhilosopher/Pisces/blob/maintenance/checked-handoff/CHARTER.md) | Upstream Headlong architecture and engineering rules |

## 6. Evaluating progress

Pisces aims to express research claims as experiments that counterexamples could falsify. Each experiment should document:

- Fixed code and model versions, training dependencies, random seeds, data sources, and conditions for each comparison.
- Inputs and results that actually reach the readout or action path, so internal metrics do not substitute for behavior.
- Differences with the same current question and different histories, erased or exchanged states, and resource-matched controls.
- Combinations, rules, and tasks outside the training set, including explicit failures and tests not run.
- Actual resource usage, reproducible code, and the provenance and availability of raw evidence.

The public repository primarily contains code, test protocols, publishable summaries, and reference material. Some large checkpoints, individual raw results, and real-runtime records are retained separately for reasons of size or privacy. An experiment not executed is marked `NOT_RUN`; partial implementation is marked `PARTIAL`; failure to meet a specified threshold is marked `FAIL`. A passing mechanism must be described alongside its data distribution, runtime boundary, and the requirement it supports. This allows local results to accumulate into evidence about long-term, open-ended behavior.

## 7. Next steps

1. Validate the integrated H02/H03/H04/H06 observation, workspace, prediction, and experience feedback paths in independently authorized real operation.
2. Develop open semantic world learning: discover new concepts and relations from actual experience, revise old knowledge, and transfer to new tasks. Compare with same-budget raw-episode and retrieval baselines.
3. Simplify runtime scheduling with explicit transitions and local fault containment; measure workspace competition, intrinsic motivation, and cognitive continuation across periods.
4. Continue H05 learned-memory and latent-deliberation experiments under matched-state and matched-compute controls. Evaluate integration once independent capability gates are met.

## 8. Contributing and acknowledgments

Architecture discussions, counterexamples, and reproducible experiment proposals are welcome in [Issues](https://github.com/MutsumiThePhilosopher/Pisces/issues). Improvements can be submitted through [Pull Requests](https://github.com/MutsumiThePhilosopher/Pisces/pulls). Please specify the base branch and commit, expected behavior, and test results; preserve existing evidence and avoid introducing unrelated changes into an experimental branch.

Pisces builds on the work of [Headlong](https://github.com/laude-institute/headlong). The default branch retains some native components from the [pinned Headlong revision 5948e8e](https://github.com/laude-institute/headlong/tree/5948e8eb9f56a50a0db58ffb427a06090552fd47/bin) and its [Apache-2.0 license](https://github.com/MutsumiThePhilosopher/Pisces/blob/main/bin/LICENSE). The full upstream tree in the H series retains its [root Apache-2.0 license](https://github.com/MutsumiThePhilosopher/Pisces/blob/maintenance/checked-handoff/LICENSE); the licensing and attribution of each relevant file apply. The default branch currently has no separate root license, and the project maintainer has yet to clarify a unified license for Pisces-specific additions. External papers, data, models, and research code retain their respective licenses, as documented in the corresponding experiment manifests.

H05 draws on Sakana AI's [Continuous Thought Machines](https://github.com/SakanaAI/continuous-thought-machines), [Continuous Memory Machines](https://github.com/SakanaAI/continuous-memory-machines), and [Plastic RNNs](https://github.com/SakanaAI/plastic-rnns), as well as research on recurrent networks, content-addressed memory, fast weights, and continual learning. Pisces-specific experiments and upstream reproductions are recorded separately. We thank the open research community for the foundations on which this work builds.

---

**Run research code under an independent test identity, in a controlled workspace, with a bounded budget.** Personal trajectories, chat records, credentials, and unauthorized source material are not distributed with the project.
