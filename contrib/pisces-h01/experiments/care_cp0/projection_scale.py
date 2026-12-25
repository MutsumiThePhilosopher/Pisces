"""CPU fixture: full reconstruction cost; no incremental index claim."""
from dataclasses import asdict
import hashlib
import json
import resource
import sys
import time
from .contracts import Observation
from .world import project
from .gaps import propose_gaps

def run(n):
    # 64 opaque fixture fields; revisions link to the immediately prior source.
    # One time unit per event; no labels or future answers available to projector.
    events = []
    latest = {}
    for i in range(n):
        key = "field" + str(i % 64)
        ref = "r" + str(i)
        events.append(Observation(ref, "synthetic", "fixture", i, key, str(i % 7),
                                  "revise" if key in latest else "observe", latest.get(key)))
        latest[key] = ref
    a = time.perf_counter(); cpu=time.process_time()
    s=project(events, subject="synthetic", scope="fixture", now=n)
    dt=time.perf_counter()-a
    cpu=time.process_time()-cpu
    assert len(s.beliefs)==min(n,64) and all(b.status=="known" for b in s.beliefs)
    assert not propose_gaps(s)
    assert all(b.evidence_refs==(latest[b.key],) for b in s.beliefs)
    # Provenance and values must survive a separate deterministic replay.
    t=project(events, subject="synthetic", scope="fixture", now=n)
    assert s==t
    digest=hashlib.sha256(json.dumps([asdict(b) for b in s.beliefs],sort_keys=True).encode()).hexdigest()
    return dict(events=n,beliefs=len(s.beliefs),visible_history=len(s.visible_events),
                first_replay_wall_s=dt,first_replay_cpu_s=cpu,
                process_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                belief_sha256=digest, replay_exact=True)

if __name__=="__main__":
    print(json.dumps(run(int(sys.argv[1])),sort_keys=True))
