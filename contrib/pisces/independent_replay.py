"""Compare identical offered loads, including private label swaps and a cold restart."""

from contextlib import ExitStack
import json
from pathlib import Path
import tempfile

from independent import POLICIES, turn
from ledger import Ledger
from prediction_replay import NOW, event


def replay(policy, *, labels=("private-a", "private-b"), restart=True, count=12, overdue=1):
    rows = []
    with tempfile.TemporaryDirectory() as root, ExitStack() as stack:
        def open_stores():
            stores = [Ledger(Path(root) / f"{i}.db") for i in range(3)]
            for store in stores:
                stack.callback(store.db.close)
            return stores[:2], stores[2]

        people, personal = open_stores()
        for i, ledger in enumerate(people):
            ledger.ingest(event("grant", "consent", {"action": "check", "allowed": True}))
            ledger.ingest(event("health", "online", {"healthy": True}))
            ledger.ingest(event("note", "memo", {"text": labels[i]}))
        versions = [0, 0]
        queues = [[], []]
        arrivals = [0, 0]
        waits = []
        for tick in range(count):
            if restart and tick == 7:
                stack.close()
                people, personal = open_stores()
            now = NOW + tick
            # Two initial jobs, then one per tick alternating between people.
            for i in ([0, 1] if tick == 0 else [(tick-1) % 2]):
                arrivals[i] += 1
                queues[i].append(now)
            for i, ledger in enumerate(people):
                if not queues[i] or ledger.snapshot("timer", now)["target"] is not None:
                    continue
                versions[i] += 1
                v = versions[i]
                ledger.ingest(event("expectation", f"task-{v}", {"label": labels[i], "due": queues[i][0]-overdue},
                                    version=v, at=queues[i][0]))
                ledger.ingest(event("lookup", f"proof-{v}", {"expected_version": v, "found": True},
                                    version=v, at=now))
            row = turn(people, personal, now, policy)
            rows.append(row)
            if row["slot"] is not None and row["applied"]:
                waits.append(now - queues[row["slot"]].pop(0))
        for i, ledger in enumerate([*people, personal]):
            for table in ("events", "audit", "candidates", "receipts"):
                for body, in ledger.db.execute(f"SELECT body FROM {table}"):
                    assert all(label not in body for j, label in enumerate(labels) if i != j)
        findings = [json.loads(row[0]) for row in personal.db.execute(
            "SELECT body FROM audit WHERE kind='document_study' ORDER BY seq")]
        effects = [db.db.execute("SELECT count(*) FROM effects").fetchone()[0] for db in people]
        return dict(effects=effects, max_wait_completed=max(waits, default=None), arrivals=arrivals,
                    outstanding=list(map(len, queues)), findings=findings, turns=rows)


if __name__ == "__main__":
    print(json.dumps({p: replay(p) for p in POLICIES}, indent=2))
