"""Reproducible CPU microbenchmark. SQLite in memory, no provider, trajectory or agent."""
from contextlib import closing
import json
import statistics
import sys
import time
from types import SimpleNamespace
from pathlib import Path
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pisces_h01 import ALGORITHM
from pisces_h01.runtime import Projection
from pisces_h01.store import SCHEMA, connect, value


def run(n, subject):
    root = str(uuid.UUID(int=42))
    costs = []
    with closing(connect(":memory:")) as db:
        db.executescript(SCHEMA + Projection.schema)
        for i in range(1, n+1):
            t = 1760000000000 + i
            packet = dict(kind="h01.observation.recorded", event_id=str(uuid.UUID(int=1000+i)),
                          branch_id=root, identity_id=root, observed_at=t, occurred_at=t,
                          limits=dict(revision=True, rule_work_limit=4096), config_hash="a"*64,
                          payload=dict(matcher="resource/v1", object=subject, covered=True,
                                       detail=dict(value=1000000-i, sensor="synthetic_benchmark")))
            start = time.process_time_ns()
            Projection.apply(SimpleNamespace(db=db), packet, i)
            costs.append(round((time.process_time_ns()-start)/1000000, 3))
        assert value(db, "SELECT count(*) FROM beliefs WHERE status='supported'") == n+1
        assert value(db, "SELECT count(*) FROM beliefs WHERE status='unknown'") == n-1
        assert value(db, "SELECT count(*) FROM beliefs WHERE incomplete") == 0
        return dict(n=n, unit="CPU ms per synthetic reading", algorithm=ALGORITHM,
                    start_median=statistics.median(costs[:24]), last_median=statistics.median(costs[-24:]),
                    total=round(sum(costs), 2), peak=max(costs))


if __name__ == "__main__":
    print(json.dumps(run(int(sys.argv[1]) if len(sys.argv)>1 else 180, "free_bytes")))
