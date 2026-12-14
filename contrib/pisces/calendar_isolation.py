"""Compare paired trials with separate, network-isolated calendar processes."""

from contextlib import closing, contextmanager
import json
from pathlib import Path
import subprocess
import tempfile

from independent import allocate
from initiative_replay import read_line
from ledger import Ledger
from prediction_replay import NOW, event

HERE = Path(__file__).resolve().parent
MODULES = """calendar_worker independent cognition ledger attention timing prediction idle_study
    concern self_cpu autobiography acquisition journal forecast_inquiry cancellable runtime file_confirmations
    file_workbench continuity projection shadow_store shadow_memory shadow_subject_store study_reserve""".split()


@contextmanager
def worker(state):
    python = Path("/usr/bin/python3").resolve()
    lib = Path("/usr/lib") / python.name
    args = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
            "--ro-bind", str(python), "/usr/bin/python3", "--ro-bind", str(lib), str(lib),
            "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64", "--proc", "/proc",
            "--dev", "/dev", "--tmpfs", "/tmp", "--bind", str(state), "/state"]
    for name in MODULES:
        args.extend(["--ro-bind", str(HERE / (name+".py")), f"/app/contrib/pisces/{name}.py"])
    args.extend(["--chdir", "/app/contrib/pisces", "--", "/usr/bin/python3", "-B", "-S", "calendar_worker.py"])
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          bufsize=0) as p:
        def request(op, now):
            p.stdin.write((json.dumps([op, now])+"\n").encode())
            result = read_line(p)
            if op == "offer" and (result is None or type(result) is int and result >= 0):
                return result
            if op == "check" and type(result) is bool:
                return result
            raise ValueError("unexpected calendar response")
        try:
            yield request
            p.stdin.close()
            if p.wait(timeout=5):
                raise RuntimeError("calendar process failed")
        finally:
            if p.poll() is None:
                p.kill()


def seed_folder(path, label, age, found):
    path.mkdir(mode=0o700)
    db = Ledger(path/"calendar.db")
    with closing(db.db):
        db.ingest(event("note", "note", dict(text=label)))
        db.ingest(event("grant", "allowed", dict(action="check", allowed=True)))
        db.ingest(event("health", "online", dict(healthy=True)))
        db.ingest(event("expectation", "case", dict(label=label, due=NOW-age)))
        db.ingest(event("lookup", "truth", dict(expected_version=1, found=found)))


def trial(label="marker-a", found=True, age=2):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        left, right = root/"left", root/"right"
        seed_folder(left, label, age, found)
        seed_folder(right, "marker-b", 1, True)
        own = Ledger(root/"own.db")
        trace = []
        with closing(own.db):
            for tick in range(3):
                # Each round reopens both private stores in fresh namespaces.
                with worker(left) as a, worker(right) as b:
                    people = [a, b]
                    now = NOW+tick
                    offers = {i: n for i, ask in enumerate(people) if (n := ask("offer", now)) is not None}
                    trace.append(allocate(own, now, "shared", 2, offers, lambda i: people[i]("check", now)))
            audit = [json.loads(row[0]) for row in own.db.execute("SELECT body FROM audit ORDER BY seq")]
        for marker in (label, "marker-b", "confirmation_found", "confirmation_missing"):
            assert marker not in json.dumps(audit)
        outcomes = []
        for path, other in ((left, "marker-b"), (right, label)):
            db = Ledger(path/"calendar.db")
            with closing(db.db):
                assert other not in "\n".join(db.db.iterdump())
                outcomes.append([row[0] for row in db.db.execute("SELECT observed FROM effects")])
        # Only the test harness inspects private effects after the workers exit.
        return dict(turns=trace, allocation_audit=audit, private_outcomes=outcomes)


def experiment():
    return dict(reference=trial(), hidden_change=trial("different-private", False), public_change=trial(age=0))


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
