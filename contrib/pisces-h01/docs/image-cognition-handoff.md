# H01 image-architecture candidate

The flag `Scheduling(image_cognition=True)` selects the integrated experiment.
It is off by default, preserves earlier grant fingerprints when off, and in
this release only an isolated, signed synthetic grant and non-external adapters
may enable it. No install, provider credentials, or Slack use is required.

## How the picture maps to this release

| Image lane | Code | Present limit |
| --- | --- | --- |
| Headlong perception and internal state | Existing inbox, projection, signed actions and ledger; image-loop sensor and body candidates | Only existing source domains, statuses and receipt-backed material |
| HippoRAG/A-Mem-style associative recall | cognition_memory + signed worksets and impressions | Bounded one-hop traversal, independent read authorization, lexical fallback and optional local encoder; no measured embedding quality or full graph port |
| Pymdp-style motive | cognition_motivation + trusted rival/probe deck and CognitiveLoop.idle | Information gain over explicit, sourced hypotheses and supplied likelihoods; no autonomous fitting of a POMDP or unsolicited external action |
| Default-mode reflection and recovery | CognitiveLoop.idle and Cognition.opportunity/finish | Revisit grounded existing dormant work or remain quiet. Atomic activation and durable interrupted continuation. An unresolved prior activity stops new idle admission rather than restarting on guesswork |
| World/belief and prediction | Existing H01 world candidates, dependencies and signed impression revisions | Authenticated, scoped current projections; no new general world model |
| CST/OpenNARS/Copycat-style local processes and attention | cognition_attention, bounded local projection, source groups, age/tie and same-source suppression | Existing service-level fairness remains separate; no replacement by Java or neural runtimes, no claim that independent compute loops run continuously |
| LIDA/LIMEN/Letta-style global workspace | CognitiveLoop + existing Gateway Compiler and append-only cursor/receipt | Scope-filtered cards, dependency fences, capacity and distinct selected/presented states; receipt is not a semantic-use label |
| Terra and DeepSeek as semantic computation resources | cognition_compute, existing Sessions, the existing Gateway | Select a permitted lane for a new local semantic thread based on remaining capacity. Existing threads stay bound; no automatic fallback or new role rights. Live paired Responder/Monolith ownership unchanged |
| Action/expression/new experience | Existing action and outbound controllers | No execution or real sends in the current candidate. Test wire adapters are simulated; the real gateway and signed journal are exercised |

On activation, photo lanes are components in the existing scheduler and
request path, not independent assistant processes. The loop records an
election in the existing journal and shows bounded eligible evidence before
the adapter starts; effects and receipts are still checked by H01. It can
disclose an active hypothesis as hypothetical rather than fabricate an outcome.
A changed note is not credited as semantic success. Shared memory here means
the same signed evidence references, not copying one provider's latent state
into another model. The compile-time cards and session-local state may differ
as expected, while scoped source evidence remains shared.

## Local review

Review the exact Git bundle in a separate worktree. In `contrib/pisces-h01`:

```sh
PYTHONPATH=tests python3 -B tests/reap.py python3 -B -m unittest -v \
  test_cognition_image_loop test_cognition_attention test_cognition_memory \
  test_cognition_motivation test_coalition_runtime test_wide_context_local \
  test_signed_cue_recall test_impression test_shared_evidence_acceptance \
  test_app_session test_counterevidence_replay
```

Use `H01_STRICT_NATIVE=1` in an isolated, properly configured target Ubuntu
to treat native-execution failures as hard failures. No production validation
is implied by these tests. Re-run baseline/feature and provenance tests on the
deployment revision, verify actual provider context and match both routes'
budgets before promoting any wider/private profile. The candidate intentionally
leaves the production option disabled and no live test is included. Rolling
back code does not authorize replaying effects; retain a pre-upgrade snapshot
for any identity that exercised newer workset schemas.
