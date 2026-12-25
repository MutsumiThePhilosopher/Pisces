# Optional synthetic trusted-checkpoint resume

Separate research module `harness_safe.py`, does not modify the default
harness CLI or production Journal. The recovered hash-chain read-only
harness allowed full-frame tail removal, rehashing, hardlink and parent
link paths, so it must not be treated as authenticated storage.

`SafeJournal(root, create=True)` uses an owned private absolute directory
and nofollow each component, single-link regular file, exclusive new create,
one-writer advisory flock, fd / directory fsync and detached payload.
`checkpoint()` returns exact frame count and terminal digest. The caller must
store this verification receipt in a separate truly trusted host-controlled
location (not a second facts source and not auto-created authority).
`SafeJournal(root,resume=True,checkpoint=trusted)` rejects absent/stale
checkpoint; verifies canonical line content/hash chain, current leaf identity
and C04 action log before append. Exact checkpoint known after an accepted-
without-terminal simulated crash still preserves quarantine and never retries.
With no external checkpoint, read-only replay remains unauthenticated; a
syntactically valid shortened or rewritten hash chain is not proof of history.

Four tests actually passed (completed-frame tail removed/rehash rejected
against trusted digest, path/hardlink/leaf symlink/no overwrite, exclusive
writer/stale checkpoint, accepted/effect/no-terminal resumed with zero
duplicate). There is no cryptographic signing against a compromised trusted
host, distributed lock, actual power-loss proof, directory replacement
adversary protection, or durable real external action. Formal native
Journal permission/atomicity and actual owner history remain HOLD.
