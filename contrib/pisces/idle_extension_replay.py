"""Drive a bounded sequence of synthetic quiet opportunities across a database reopen."""

from contextlib import closing
import json
from pathlib import Path
import tempfile

from idle_study import extensions, progress, recent, study_once
from ledger import Ledger
from prediction_replay import NOW


def replay():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "study.sqlite3"
        for start, stop in ((0, 15), (15, 80)):
            ledger = Ledger(path)
            with closing(ledger.db):
                for i in range(start, stop):
                    request = dict(action="research", status="proposed", candidate=f"quiet-{i}")
                    study_once(ledger, NOW+i, request)
                    study_once(ledger, NOW+i, request)
                rows = extensions(ledger)
                if start == 0:
                    assert len(rows) == 2
                else:
                    assert len({r["trigger"] for r in rows}) == len(rows)
                    assert len(rows) == 4 * len(progress(ledger))
                    for result in progress(ledger):
                        group = [r for r in rows if r["digest"] == result["digest"]]
                        assert [r["first_seed"] for r in group] == [120000, 120128, 120256, 120384]
                        assert all("conclusion" not in row for row in group[:-1])
                    return {"initial": len(recent(ledger)), "batches": len(rows),
                            "results": progress(ledger)}


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
