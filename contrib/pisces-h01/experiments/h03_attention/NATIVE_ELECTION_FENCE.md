# Native common-election dispatch fence (synthetic review)

Base e95d543ed3d7abe31bcc9a20acf08e7022bfe231; retain the common-election trial `journal_election.py` beside this experiment. Neither module is installed by the product runtime. The test installs two local hooks on one synthetic Gateway and uses fake adapters, without a new state store.

Before dispatch and before a result can authorize effects, Gateway.valid checks the frozen unit manifest's signed election event and exact native inbox heads. This includes edited streams with no effect tags. Immediately before Ledger.start records input.presented, the same head check and ordinary receipt write occur inside the same native Journal mutex. The two checks reject stale generation, owner epoch, source replacement and scope/thread divergence. An already recorded presentation remains an audit fact even when a later correction makes the model output unusable.

    # From contrib/pisces-h01.
    PYTHONPATH=.:tests:experiments/h03_attention python3 -B -m unittest -v \
      test_native_election_fence test_journal_election

The checks cover local authorization, not atomicity with a remote send. Activity.sending is where a real adapter must check immediately before dispatch; Activity.present can occur after remote acceptance and cannot retract bytes. If send status is ambiguous, the production design must preserve unknown transport/accounting; the zero-call fixture rejection represents an authenticated local fake that never did remote I/O. No provider adapter was modified. Before adding a formal production option, test transport ordering, concurrent edit buffering, output cancellation and unknown reconciliation on the target runtime.
