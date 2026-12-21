# Native common-election trial (H03 alpha.3)

Base: c8b9a20bac216fb3d7504eb333c4ee22f045ace9. Scope: isolated synthetic identity only.

One producer publishes a versioned Nominations decision into the native signed Journal under a cursor keyed by identity and exact synthetic scope, not by each consumer thread or role. The authorizing scope, grant, owner epoch, source stream revisions, native evidence references and decision digest travel with it. The Journal remains the only durable authority; there is no separate SQLite decision database in this trial.

Both real Gateway invocations use the ordinary compiler, admission and presentation paths. The test substitutes only the frame projector on its own isolated Gateway instance, and uses fake Codex and DeepSeek adapters. Each invocation reconstructs eligible source versions from actual inbox heads, checks scope and destination thread, discards a stale or incomplete atomic source group, and leaves its own live workset/focus unchanged. The common elected group carries the same decision generation and digest; local selection only filters it, never elects replacements. A later source edit does not rewrite a historic presentation. Neither a signed selection nor a presentation proves behavioral use.

From the Pisces contrib/pisces-h01 directory:

    PYTHONPATH=.:tests:experiments/h03_attention python3 -B -m unittest -v test_journal_election

The producer is explicit and synthetic. No runtime scheduler invokes it, no real provider traffic or outbound effects occur, and neither official provider nor paired Slack behavior is certified. A future gated production integration needs generation/stream-head fences through actual send, rather than relying on optional effect labels in the observations; cancellation and fresh-owner republishing must be tested together. Promotion would also need compatible-scope policy, exact version validation under competing writers, budget/fairness settlement over acknowledgments, and a matched causal behavioral acceptance after the target environment gate. Present synthetic-only results as wiring evidence.
