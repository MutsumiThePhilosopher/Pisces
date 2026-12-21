# Native recall candidate-window correction

Exact consolidated candidate e01a63247a7f7d8aaa51df108e7a5368c4c5d968 base. Candidate 7b015eb2a0824efb564830559d046b4456737661 tree 8badc6a583985be550f92c9c2e45ae3cca55e68e. The public consolidated candidate is a review mbox; apply this incremental patch only after its native source is applied on a matching tree.

Existing H03 beta.1 acceptance notes identify empty newest worksets crowding out older useful evidence; the old experiment substituted a shortlist. The actual CognitiveLoop._memory now filters authorized, nonempty, non-followup current workset snapshot rows before selecting the newest MAX_RECORDS=96. This uses trusted workset row keys; no new state/index, no additional historical attachment lookup per scanned row, no increased encoder input cap. Current-source validation before candidate construction, before ranking and again for effects/presentation remains. This still scans the existing material snapshot's metadata and does not implement a bounded full-history index or guarantee old records when >96 eligible current records exist; real semantic quality is unverified.

Matched exact old base failed 18.190s: after 96 recent blank notebooks plus private matching note, actual provider wire had zero recall seeds. Exact candidate passed 15.606s: actual provider wire showed old matching signed source; correction between presentation and result invalidated that result, next provider packet only showed corrected source, old/private refs absent. Two simulated provider calls, no pending ledger/action/reply effects, Journal replay checksum identical.

Additional 12/12 existing two-hop, stale leaf, hidden support, excerpt, ranking revocation, input/output and optional encoder tests passed 19.347s. Updated original shadow experiment now tests native route (no monkeypatch), 2/2 pass 14.350s. 15 distinct positive outcomes plus one matched expected red; aborted first green uncounted. The native typed-read park diagnostic fixture's removed allowed attribute is migrated to actual owner.authorize checks, but that separate long-tool experiment was not rerun here and no concurrency improvement is claimed.

CPU/local mock-provider only. No real models, production, remote writes, or deployment.


## Reproducing the review

The copy of `recall_candidate_window_e01a632_review.patch` in this checkout omits the Git mail footer and normalizes empty context lines. Its SHA256 is `ed2b694a32a02350549066029a1a081220f159830138e50674141aa1130bc563`. The original at `1e46b01` has SHA256 `a31baa5f8ce5683145632778f35ce86ae6baf849fd106ffb02c1d40cee4a3dc9`. Both copies produce the same Git tree on the base above.
