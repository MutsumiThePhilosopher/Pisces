#!/usr/bin/env python3
"""Evaluator-only read-only reproduction of the *old* P0 B1 last-value diagnostic.
No model training/import, no new confirmation data. Run after manifest/source hash checks.
The source codec is frozen by the P0 manifest, and this script is not a learner dependency.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--p0-root", type=Path, required=True)
    args = parser.parse_args()
    base = args.p0_root.resolve()
    frozen = json.loads((base / "DELIVERY_MANIFEST.json").read_text())
    table = {x["path"]: x for x in frozen["files"]}
    for f in ("baselines/schema.py", "baselines/diagnose.py", "baselines/results_diagnostic/manifest.json"):
        p = base / f
        assert sha(p) == table[f]["sha256"], f"invalid manifest hash: {f}"
        assert p.stat().st_size == table[f]["size_bytes"], f"invalid manifest size: {f}"
    spec = importlib.util.spec_from_file_location("frozen_p0_visible_schema", base / "baselines/schema.py")
    schema = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(schema)
    # Precisely reproduce frozen diagnose.make("test", 512)'s sampling order;
    # the target table is evaluator-side only, the heuristic reads the final
    # visible encoded write. Query sampled after encoding as in frozen test.
    events, queries, labels = [], [], []
    correct = last_object = 0
    count = 512
    for i in range(count):
        rng = np.random.default_rng(np.random.SeedSequence([99177001, 130, i]))
        names = []
        while len(names) < 2:
            a = f"diag-test-{rng.integers(2**52):013x}"
            if schema.bucket(a) not in [schema.bucket(z) for z in names]:
                names.append(a)
        x = []
        truth = {}
        for j in range(8):
            a = names[j] if j < 2 else names[int(rng.integers(2))]
            value = int(rng.integers(4))
            x.append(schema.encode("set" if j < 2 else "correct", a, value=value, elapsed=int(rng.integers(1, 6))))
            truth[a] = value
        qr = np.random.default_rng(np.random.SeedSequence([99177002, 130, i]))
        q = names[int(qr.integers(2))]
        encoded_q = schema.encode("state", q)
        gold = truth[q]
        pred = int(np.argmax(x[-1][25:29]))  # B1 uses visible data only, not truth.
        correct += pred == gold
        last_object += int(np.argmax(x[-1][9:17])) == int(np.argmax(encoded_q[9:17]))
        events.append(np.stack(x))
        queries.append(encoded_q)
        labels.append(gold)
    events = np.stack(events)
    queries = np.stack(queries)
    labels_array = np.asarray(labels, dtype=np.int64)
    digest = hashlib.sha256(events.tobytes() + queries.tobytes() + labels_array.tobytes()).hexdigest()
    ref = json.loads((base / "baselines/results_diagnostic/manifest.json").read_text())
    report = dict(scope="P0 historical test only, evaluator B1, no train or new P0.1 G0 confirmation",
                  correct=int(correct), n=count, accuracy=float(correct/count), last_object_query=int(last_object),
                  rebuilt_sha256=digest, reference_sha256=ref["hashes"]["test"],
                  hash_equal=digest == ref["hashes"]["test"], gold_same=labels == ref["test_gold"],
                  numpy_version=np.__version__, theoretical_accuracy=0.625)
    print(json.dumps(report, indent=2))
    assert report["hash_equal"] and report["gold_same"] and correct == 313 and last_object == 244

if __name__ == "__main__":
    main()
