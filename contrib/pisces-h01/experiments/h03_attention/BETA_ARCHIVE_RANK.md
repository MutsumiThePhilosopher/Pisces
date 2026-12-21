# Beta.1 experiment: source-current paged ranker

`ArchiveRanker.installed()` temporarily replaces one synthetic offline
`CognitiveLoop._memory` instance's candidate path. The real Gateway still builds
and sends its image frame to the offline test adapter, records presentation, and
uses the normal candidate references. No production source is changed.

Alpha's `archive_recall.read_current_seeds` sends the cue to the history tool,
so material with zero lexical overlap never gets to the ranker. This bridge
reads signed history pages without a textual filter. It takes only exact
currently authorized workset revisions whose fragments are complete. Epoch,
identity and pairing checks remain the signed reader's responsibility;
the supplied backend scope is intersected with the actual frame's scope.
It checks exact ref and version again immediately before ranking/presentation.
It uses the existing native ranker in windows of 96, compares up to three winners
from each window in one final call, and returns the normal native bundle format.

The bound is at most 24 page calls and 144 workset rows per invocation; the
signed reader's default profile is six rows per page. Report cursor exhaustion
separately from page count. This is a bounded history read, not a claim to cover
the complete archive on every invocation or bound internal metadata iteration.
The shortlist argument assumes stable independent embeddings. The bridge ranks
workset text only; existing impression/graph paths are not extended across
shards. An older source lacking a complete readable fragment is not guessed.

The fixture compares stock candidates with the same stub encoder, paged recall
with the encoder disabled, and paged recall with the deterministic encoder.
It inspects actual native packet receipts, not just the returned shortlist.
The two-dimensional fixture is a deliberate lookup for the constructed
Chinese/English pair. It validates integration and source scope, not real
bilingual semantics or model comprehension. No download, remote provider,
live trace, or deployment is part of this experiment.
