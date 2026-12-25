# Synthetic C-series launcher (reconstructed after workspace replacement)

The original independently reported 524-record standalone artifact was lost on
computer replacement; this is a new reproduction, not a byte-identical recovery.
Source baseline restored exactly from public commit 3ec8497; R2 checkpoint
verified by embedded SHA256 hashes before extraction. No real user records,
actual provider requests, external messages or production deployment.

```sh
cd contrib/pisces-h01
PYTHONPATH=. python -m experiments.care_loop.harness --synthetic demo
PYTHONPATH=. python -m experiments.care_loop.harness --synthetic replay --journal /path/from/demo
PYTHONPATH=. python -m unittest experiments.care_loop.test_harness -v
```

Demo uses finite standing-goal synthetic stories, actual typed prior,
C01/C02/C03/C04 mock effect path, explicit permission and refusal. Host owns a
single append-only JSONL hash chain; exclusive new file, no symlink at final
component, acceptance fsynced before mock effect, separately logged receipts.
Read-only replay never executes. Replay summary revalidates C04 action log;
does not resume a live action or imply multi-process locking, cryptographic
tamper-proofness or real-world independent benefit. No automatic import of
private chat or provider inference. Production HOLD.

Reconstruction result: 1,499 records; one scope question+draft verified2/2,
one direct mock draft verified, explicit refusal one, revoked scope zero.
The earlier deliberate crash demo is not part of this reconstructed main
story; separate independent audit tests will address accepted/effect/no-terminal.
