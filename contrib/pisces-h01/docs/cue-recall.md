# Cueing previously signed working notes

The existing `continuity experience` tool accepts an optional `query` in its
JSON object on stdin. Without it, the original newest-first history is unchanged.
For a filtered call, copy the entire returned `next` object, including the query,
to continue, even after a page with zero matches. In the beta.1 indexed candidate,
all history pages inspect at most 96 signed workset coordinates in authorized
event partitions, with live thread scope checked before an attachment is opened. Fragments are offsets into one JSON record, as in unfiltered history.

The implementation applies Unicode compatibility normalization and case-folding,
then looks for all whitespace-delimited terms in the stored note, working material,
topic, goal or next action. For a Chinese phrase, supply a substring you expect in
the record. Exact matching is deterministic source lookup. Optional
`"match":"semantic"` in the beta.1 candidate uses a configured local encoder
on one bounded authorized page; availability/fallback is explicitly marked.
See [native history pages](h03-native-history-pages.md) for raw source selectors. It only searches the signed work
revisions already authorized for the existing tool. Metadata hashes and other
operational identifiers are not query terms. A returned revision is historical
evidence of what the agent wrote, not proof that its contents remain true.

## Association and revisable impressions

The optional `"match":"association"` keeps exact matching and also accepts overlap
using the existing workspace association tokenizer (Latin words and CJK
trigrams). It is a deterministic fallback, not a synonym model. Results stay in
signed historical order and have the same page and visibility limits.

A work thread may keep one optional `impression` in its existing signed workset:
`cue`, `statement`, `assessment` (tentative, contested, or revised), `supports`,
and `challenges`. Supports and challenges contain exact source revision IDs.
A new impression starts tentative with nonempty supports and no challenges.
Significant revisions keep the original cue and both prior evidence sets.
Counterevidence can mark a statement contested or support a changed statement
with assessment revised. Older impressions and their evidence remain available
through the history tool. The assessment records the agent's interpretation;
even a signed source note may be wrong and is not promoted to a verified fact.

For normal model use, request `continuity experience` and keep the impression via
`continuity keep` in the same sandbox block. New IDs must be from full revisions
actually returned by that block; incomplete fragments are not citation
authorization. Source domains are inherited through the signed references. This
path excludes references directly owned by paired conversation follow-ups,
whose visibility may be revoked by edits or deletion. It does not implement
transitive forgetting, whole-archive embedding indexing, autonomous
consolidation, or cross-thread merging.
