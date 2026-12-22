# Phase II: remove two redundant mutable owner fields

Review-only patch against exact assembled unified scheduler tree 4e7c410c8b55920f17a4dadabb579f3128dbc9ae (previous f041f79, reconstructed from signed public patch archive).
Apply owner-derived-state-f041f79.patch after that candidate. Expected tree cf0ab750368118e1e1e78e6a84c697e804d57172.

- Ordinary native authorization derives from the existing foreground/current lease, not a separate mutable set. The read-only compatibility property reports only the current owner; a side B cannot enter ordinary authority. Completed foreground retains authority until normal finish entry, and shutdown clears the foreground after restoring the authorization callback.
- Initial mixed-provider allocation derives from the existing signed runtime row, not a separate Python cache; a canceled initial launch with started=0 does not supply a committed allocation. Existing durable marker, session selection and signed history are preserved.
- Removed redundant borrower-membership check, since exact current parent is already checked and borrower must differ from parent.

No new stored state, no new provider path. Exact isolated tests: 22 passed, 9 subtests passed, one Python fork warning in 84.79s. Includes native A/B/A, B-only draft handoff, owner decision boundaries, read-park, booking, and targeted proof that ordinary permission closes on finish and that the allocation cache is derived from a signed current record. No real provider or production operation. The separately published urgent alpha.2 pending_revision hotfix is not affected.
