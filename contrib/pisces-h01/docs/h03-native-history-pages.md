# H03 beta.1 native history pages (candidate)

Paired, single-user Pisces Monolith only, through the existing authorized
`continuity experience` tool. No new native command, network service, durable
fact store or automatic model call. Use the returned `next` object unchanged;
an empty page with next is not evidence that older records do not exist.

```sh
printf '%s' '{"kind":"native","source":"trajectory","query":"earlier observation"}' | continuity experience
printf '%s' '{"kind":"native","source":"reading","query":"coastal"}' | continuity experience
printf '%s' '{"kind":"native","source":"conversation","query":"previous question"}' | continuity experience
printf '%s' '{"kind":"native","source":"memory","query":"a retained note"}' | continuity experience
printf '%s' '{"kind":"native","source":"writing","query":"earlier draft"}' | continuity experience
printf '%s' '{"kind":"native","source":"writing_history","query":"signed note"}' | continuity experience
```

`match:"exact"` is default; `"association"` uses existing term overlap.
`"semantic"` is optional only when a trusted local encoder has been configured.
If it fails or is unavailable, results explicitly label lexical fallback.
This candidate has no automatic download or alternate provider call.

- Trajectory selects root-visible explicit Monolith thought/observation records,
  with historical source ID and bounded preview. Use the existing `traj show`
  pointer to read the original if currently authorized. It is not proof of truth.
- Reading selects prior root-visible successful shelf page/range echoes that
  match the current immutable operator edition. Unverified/fabricated echoes
  are excluded. Edition hash is explicit; changed draft invalidates the pointer.
- Conversation requires the exact current paired binding, one verified visible
  account and a live terminal signed reply source; hidden/retired/wrong-pair
  records are excluded before details. No send authority.
- Memory and writing page current readable memory/file material through existing
  memory/file readers. Version and index version are pinned across pages;
  a changed file/list returns a status rather than silently switching versions.
  Current material is not proof of past reading or writing; superseded file
  bytes are not invented. A cue spanning a fixed chunk can be missed.
- Writing history uses the same disposable signed-history coordinate index for
  successful published writes; existing file-version resolver checks original
  signed receipt against current bytes. The bounded resolver presents at most
  one currently verifiable writing per receipt (use current writing pages for
  others). If prior bytes are unavailable, only the historical receipt is
  available in an unfiltered page and is explicitly labeled unavailable.
- Native source results never enter the existing signed workset impression
  citation set; they do not automatically become any current factual belief.

Automatic association still produces only one original trajectory pointer
through the existing attention workspace, now progressively exploring bounded
older keyset pages. Already elected pointer retained only with live source,
current trigger and edition/pair check. No raw text is automatically injected.
Retrieval is not exhaustive top-k semantic search or a trained memory model.
The common workspace, native grant checks and original Journal remain unchanged
as authorities. Real local language embedding quality and long-term actual
provider use require separate authorized acceptance.
