"""Reproduce comparative C02.2 synthetic scale-smoke measurements."""
from itertools import product
import json
import resource
import time
import tracemalloc

from .contracts import Episode, Case
from .partition import train, predict


def run():
    rows = tuple(Episode(f"train{i}", "scope", tuple((f"k{k}", f"v{bit}") for k, bit in enumerate(bits)),
                         "goal", bool(bits[0] and bits[1]))
                 for i, bits in enumerate(product((0, 1), repeat=9)))
    tracemalloc.start()
    start, cpu = time.perf_counter(), time.process_time()
    model = train(rows, "scope")
    wall_fit, cpu_fit = time.perf_counter()-start, time.process_time()-cpu
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    g = model.goals[0]
    n = correct = answered = traincorrect = 0
    start = time.perf_counter()
    for row in rows:
        pred = predict(model, Case("scope", row.facts, "goal", (row.ref+"read",)))
        traincorrect += pred.status == ("obstacle" if row.outcome else "clear")
    for i, bits in enumerate(product((0, 1), repeat=6)):
        facts = tuple((f"k{k}", f"v{b}") for k, b in enumerate(bits)) + (
            ("k6", "v0"), ("k7", "v0"), ("k8", "novel"))
        pred = predict(model, Case("scope", facts, "goal", (f"hold{i}",)))
        n += 1
        answered += pred.status != "unknown"
        correct += pred.status == ("obstacle" if bits[0] and bits[1] else "clear")
    return dict(n=len(rows), atoms=g.atoms, partitions=len(g.partitions), width=g.width,
                status=g.status, fit=g.fit_count, val=g.validation_count, traincorrect=traincorrect,
                holdout=[correct, answered, n], wall_fit_trace=wall_fit, cpu_fit_trace=cpu_fit,
                wall_predict=time.perf_counter()-start, peak_tracemalloc_bytes=peak,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
