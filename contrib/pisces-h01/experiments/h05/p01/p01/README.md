# H05-P0.1 G6/G7 supplemental research modules
 
Read prereg/G6_G7_PROTOCOL.md for exact controlled conditions and boundaries. Foundation project owns shared codec, prereg and resource ledger. This subdirectory is deferred experiment implementation; no actual upstream mechanism scientific run.
 
Commands from P0.1 root (requires shared p01_schema.py and p01_data.py):
 
    python -m unittest p01.tests.test_mechanism_protocol -v
    PYTHONPATH=/tmp/p01-deps:$PWD OMP_NUM_THREADS=1 python -m unittest p01.tests.test_intervention_fixtures p01.tests.test_evaluator_fixtures -v
    PYTHONPATH=/tmp/p01-deps:$PWD python -m p01.try_upstream --source-root inputs/upstream --family cmm --out p01/results/CMM_AVAILABILITY.json
    PYTHONPATH=/tmp/p01-deps:$PWD python -m p01.try_upstream --source-root inputs/upstream --family plastic --out p01/results/PLASTIC_AVAILABILITY.json
 
Availability uses local git metadata and exact P0-recorded per-file SHA256; never fetches. If operator separately approves and actual local source becomes accessible and verified, append --local-smoke to one availability CLI in fresh separate process per family (upstream common Python models namespace; do not load baseline/other upstream concurrently in same process). That smoke performs one forward/backward and direct hook diagnosis, no optimizer update. It does not meet G6/G7 or strict isolation.
 
Training helpers env.evaluate_mechanisms.cmm_loss and support_loss use history-first multi-query CE through actual state; outer authorized trainer provides optimizer, budget, fixed seeds/disjoint worlds. Evaluators evaluate_cmm_world and evaluate_support_world run no slow updates, log actual hook audits and per-question prediction rows when a verified core is available. Foundation G1/G2, actual isolation, pre-registered matched-resource and confirmation are later stages.
 
The tests/test_intervention_fixtures.py model classes are explicit engineering fixtures only. End-to-end evaluator fixture tests use shared F04/F07, one real autograd backward, zero optimizer step (CMM 32 and Plastic 104 query/condition observations). First fixture test incorrectly omitted two expected history audit records; its first failure log is preserved. Re-run passed 2/2. Do not train or use them as actual CMM/Plastic results. No user data, remote inference, outgoing communication, deployment or GPU work performed.
