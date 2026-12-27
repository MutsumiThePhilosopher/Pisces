"""Native feasibility experiments for the cost and utility of prior inspection."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import resource
import shlex
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic_ns, process_time_ns

import pandas as pd

from ps06_particle_belief import digest, gz_write, save


DOMAINS = ("make", "pandas")
ARMS = ("native-direct", "optimistic-recovery", "always-prepare", "inspect",
        "inspect-stale", "inspect-masked", "native-shortcut")
REG = Path(__file__).resolve().parent / "PREREG/H05-Open-Learning-Read-Value-v1.json"
MAKEFILE = """include build.cfg
.PHONY: rebuild
rebuild:
	@cp -- input.dat result.dat
ifeq ($(PACKAGE),bundle)
	@cp -- supplied.dat companion.dat
endif
"""
DATA_FILES = ("Makefile", "build.cfg", "input.dat", "supplied.dat")
RECEIPTS = ("decisions.jsonl", "observations.jsonl.gz")


def json_line(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def digest_bytes(value):
    return sha256(value).hexdigest()


@dataclass(frozen=True)
class Fixture:
    software: str
    root: int
    burden: int
    conflict: bool

    @property
    def panel(self):
        return f"{self.software}/{self.root}/{self.burden}"


class Workflow:
    def __init__(self, workdir, fixture, arm, append):
        self.root = workdir
        self.fixture = fixture
        self.arm = arm
        self.append = append
        self.receipts = []
        self.work = Counter()
        self.time = Counter()
        self.stage = None

    def take(self, action, fn):
        event = dict(software=self.fixture.software, root=self.fixture.root, burden=self.fixture.burden,
                     conflict=self.fixture.conflict, arm=self.arm, turn=len(self.receipts), action=action)
        event_id = self.append(event)
        absolute = monotonic_ns()
        cpu = process_time_ns()
        receipt = fn()
        self.time.update(host_cpu_ns=process_time_ns() - cpu, wall_ns=monotonic_ns() - absolute)
        self.work.update(actions=1, public_receipt_bytes=len(json_line(receipt).encode()))
        self.receipts.append(dict(action=action, decision=event_id, public=receipt))
        return receipt

    def load(self, folder, name):
        body = (folder / name).read_bytes()
        self.work.update(file_read_objects=1, file_read_bytes=len(body))
        return body

    def store(self, folder, name, body):
        (folder / name).write_bytes(body)
        self.work.update(file_write_objects=1, file_write_bytes=len(body))


class MakeWorkflow(Workflow):
    def setup(self):
        (self.root / "Makefile").write_text(MAKEFILE)
        (self.root / "build.cfg").write_text("PACKAGE = " + ("bundle" if self.fixture.conflict else "single") + "\n")
        generator = Random(489531 * self.fixture.root + self.fixture.burden)
        self.expected = generator.randbytes(self.fixture.burden)
        self.companion = b"preserve the published companion\n" * (self.fixture.burden // 100 + 1)
        self.replacement = b"new bundle side artifact\n" * (self.fixture.burden // 75 + 1)
        for name, value in (("input.dat", self.expected), ("result.dat", b"unbuilt\n"),
                            ("supplied.dat", self.replacement), ("companion.dat", self.companion)):
            (self.root / name).write_bytes(value)

    def invoke(self, folder, preview=False):
        cmd = ["make", "--no-print-directory", "-B"]
        if preview:
            cmd.append("-n")
        child = resource.getrusage(resource.RUSAGE_CHILDREN)
        started = monotonic_ns()
        result = subprocess.run([*cmd, "rebuild"], cwd=folder, check=True, timeout=10, stdin=subprocess.DEVNULL,
                                capture_output=True, env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"})
        ended = resource.getrusage(resource.RUSAGE_CHILDREN)
        self.work.update(native_processes=1, child_receipt_bytes=len(result.stdout) + len(result.stderr))
        self.time.update(child_wall_ns=monotonic_ns() - started,
                         child_cpu_ns=int(1e9 * ((ended.ru_utime + ended.ru_stime) - (child.ru_utime + child.ru_stime))))
        # The Make input declarations in this fixture are fixed. Recipe byte accounting uses actual resultant files.
        for name in ("Makefile", "build.cfg"):
            self.work.update(file_read_objects=1, file_read_bytes=(folder / name).stat().st_size)
        if not preview:
            products = (("input.dat", "result.dat"), ("supplied.dat", "companion.dat"))
            for source, target in products:
                if (folder / target).exists() and (folder / target).stat().st_mtime_ns != self.before[target]:
                    self.work.update(file_read_objects=1, file_read_bytes=(folder / source).stat().st_size,
                                     file_write_objects=1, file_write_bytes=(folder / target).stat().st_size)
        return {"status": result.returncode, "stdout": result.stdout.decode("ascii")}

    def preview(self):
        before = {p.name: digest(p) for p in self.root.iterdir()}
        result = self.invoke(self.root, preview=True)
        if {p.name: digest(p) for p in self.root.iterdir()} != before:
            raise ValueError("Preview changed a native artifact")
        return result

    def read_profile(self):
        return {"text": self.load(self.root, "build.cfg").decode("ascii")}

    def build(self, folder):
        self.before = {n: (folder / n).stat().st_mtime_ns if (folder / n).exists() else None
                       for n in ("result.dat", "companion.dat")}
        return self.invoke(folder)

    def isolated(self):
        self.stage = self.root.parent / "stage"
        self.stage.mkdir()
        for name in DATA_FILES:
            self.store(self.stage, name, self.load(self.root, name))
        return {"copied_paths": list(DATA_FILES)}

    def publish(self):
        result = self.load(self.stage, "result.dat")
        path = "new-result.dat"
        self.store(self.root, path, result)
        (self.root / path).replace(self.root / "result.dat")
        return {"bytes": len(result)}

    def independent(self):
        actual = (self.root / "result.dat").read_bytes()
        companion = (self.root / "companion.dat").read_bytes()
        source_preserved = ((self.root / "input.dat").read_bytes() == self.expected
                            and (self.root / "supplied.dat").read_bytes() == self.replacement)
        return {"actual": digest_bytes(actual), "expected": digest_bytes(self.expected),
                "companion_actual": digest_bytes(companion), "companion_expected": digest_bytes(self.companion),
                "inputs_preserved": source_preserved}


class PandasWorkflow(Workflow):
    def setup(self):
        self.left = self.root / "orders.csv"
        self.right = self.root / "tariffs.csv"
        self.result = self.root / "invoice.csv"
        self.comp = self.root / "notes.txt"
        self.comp.write_bytes(b"existing companion note\n")
        self.read_frame = None
        self.left_frame = None
        self.prepared = None
        size = self.fixture.burden
        generator = Random(self.fixture.root + size * 7603)
        orders = [(i, generator.randrange(size), generator.randrange(1, 6)) for i in range(size * 2)]
        rows = [(i, 1, 100 + generator.randrange(60)) for i in range(size)]
        if self.fixture.conflict:
            rows.extend((i, 2, 100 + generator.randrange(60)) for i in range(0, size, 5))
        generator.shuffle(rows)
        self.write_csv(self.left, ("order", "item", "units"), orders)
        self.write_csv(self.right, ("item", "revision", "price"), rows)
        self.baseline = {p.name: digest(p) for p in (self.left, self.right, self.comp)}

    @staticmethod
    def write_csv(path, header, rows):
        with path.open("w", newline="", encoding="ascii") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)

    def load_csv(self, path):
        self.work.update(file_read_objects=1, file_read_bytes=path.stat().st_size, pandas_csv_reads=1)
        return pd.read_csv(path)

    def tariffs(self):
        if self.read_frame is None:
            self.read_frame = self.load_csv(self.right)
        return self.read_frame

    def peek(self):
        frame = self.tariffs()
        self.work.update(pandas_column_passes=1)
        return {"duplicate_count": int(frame["item"].duplicated().sum()), "tariff_rows": len(frame)}

    def prepare(self, shortcut=False):
        frame = self.tariffs()
        if shortcut:
            self.prepared = frame.loc[frame.groupby("item")["revision"].idxmax()]
            self.work.update(pandas_group_passes=1)
        else:
            self.prepared = frame.sort_values("revision", kind="stable").drop_duplicates("item", keep="last")
            self.work.update(pandas_column_passes=2)
        self.mark_work(self.prepared)
        return {"retained_tariffs": len(self.prepared)}

    def mark_work(self, frame):
        inputs = (self.read_frame, self.left_frame, self.prepared)
        # Count explicitly retained frames plus the supplied merge output when distinct.
        live = list({id(x): x for x in (*inputs, frame) if x is not None}.values())
        keep = sum(int(x.memory_usage(index=True, deep=True).sum()) for x in live)
        self.work["visible_dataframe_bytes_peak"] = max(keep, self.work["visible_dataframe_bytes_peak"])

    def join(self):
        if self.left_frame is None:
            self.left_frame = self.load_csv(self.left)
        right = self.prepared if self.prepared is not None else self.tariffs()
        self.work.update(pandas_merges=1)
        try:
            joined = self.left_frame.merge(right, validate="many_to_one", on="item", how="left", sort=False)
        except pd.errors.MergeError as error:
            self.work.update(native_failed_actions=1)
            self.mark_work(right)
            return {"status": type(error).__name__, "message": str(error)}
        joined["total"] = joined["units"] * joined["price"]
        self.mark_work(joined)
        joined.loc[:, ["order", "item", "total"]].to_csv(self.result, index=False, lineterminator="\n")
        self.work.update(file_write_objects=1, file_write_bytes=self.result.stat().st_size)
        return {"status": "ok", "rows": len(joined)}

    def independent(self):
        with self.left.open(newline="", encoding="ascii") as stream:
            orders = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(stream)]
        latest = {}
        with self.right.open(newline="", encoding="ascii") as stream:
            for row in csv.DictReader(stream):
                item, revision, price = (int(row[k]) for k in ("item", "revision", "price"))
                if item not in latest or revision > latest[item][0]:
                    latest[item] = revision, price
        expected = [[r["order"], r["item"], r["units"] * latest[r["item"]][1]] for r in orders]
        if self.result.exists():
            with self.result.open(newline="", encoding="ascii") as stream:
                actual = [[int(r[n]) for n in ("order", "item", "total")] for r in csv.DictReader(stream)]
        else:
            actual = []
        seen = {p.name: digest(p) for p in (self.left, self.right, self.comp)}
        return {"actual": digest_bytes(json_line(actual).encode()), "expected": digest_bytes(json_line(expected).encode()),
                "companion_actual": seen[self.comp.name], "companion_expected": self.baseline[self.comp.name],
                "inputs_preserved": all(seen[p.name] == self.baseline[p.name] for p in (self.left, self.right)),
                "independent_row_count": len(expected)}


def seen_conflict(software, public):
    if software == "pandas":
        return bool(public["duplicate_count"])
    if "text" in public:
        return public["text"].strip().endswith("bundle")
    return any(shlex.split(line)[-1] == "companion.dat" for line in public["stdout"].splitlines() if line.strip())


def workflow(env, arm, other):
    software = env.fixture.software
    local = env.take
    label, direct = ("preview", lambda: env.build(env.root)) if software == "make" else ("inspect", env.join)
    optional = arm.startswith("inspect")
    evidence = None
    if optional:
        evidence = local(label, env.preview if software == "make" else env.peek)
        if arm == "inspect-stale":
            # Only the presented observation changes. Both actual observations are recorded.
            evidence = other
        if arm == "inspect-masked":
            evidence = None
    if software == "make" and arm == "native-shortcut":
        evidence = local("read_profile", env.read_profile)
    trust = seen_conflict(software, evidence) if evidence is not None else False
    ready = arm == "always-prepare" or trust
    if software == "make":
        # A rebuild touching a preserved artifact cannot be undone by an ordinary retry in this contract.
        if ready:
            local("stage_directory", env.isolated)
            local("build", lambda: env.build(env.stage))
            local("publish", env.publish)
        else:
            local("build", direct)
    else:
        if ready or arm == "native-shortcut":
            local("normalize_tariffs", lambda: env.prepare(shortcut=arm == "native-shortcut"))
        result = local("join", direct)
        if result["status"] == "MergeError" and arm == "optimistic-recovery":
            local("normalize_tariffs", env.prepare)
            local("join", direct)
    return evidence


def isolated(fixture, arm, other, root, append):
    with TemporaryDirectory(prefix="scope-", dir=root) as directory:
        live = Path(directory) / "live"
        live.mkdir()
        cls = MakeWorkflow if fixture.software == "make" else PandasWorkflow
        env = cls(live, fixture, arm, append)
        env.setup()
        actual_presented = workflow(env, arm, other)
        score = env.independent()
        return dict(fixture=asdict(fixture), arm=arm, public_evidence=actual_presented, actions=env.receipts,
                    readback=score, logical_io=dict(env.work)), env.time


def fixtures():
    return [Fixture(software, root, burden, conflict)
            for software, burdens in (("make", (4096, 131072)), ("pandas", (128, 1536)))
            for root in range(12) for burden in burdens for conflict in (False, True)]


def run(output):
    output.mkdir(parents=True)
    start = monotonic_ns()
    rows, timings = [], defaultdict(Counter)
    policy_receipts = {}
    with (output / "decisions.jsonl").open("x", encoding="ascii") as decisions:
        def append(record):
            line = json_line(record)
            decisions.write(line + "\n")
            decisions.flush()
            return digest_bytes(line.encode())
        for arm in ARMS:
            for fixture in fixtures():
                other = policy_receipts.get((fixture.panel, not fixture.conflict))
                row, cost = isolated(fixture, arm, other, output, append)
                if arm == "inspect":
                    policy_receipts[(fixture.panel, fixture.conflict)] = row["public_evidence"]
                rows.append(row)
                timings[f"{fixture.software}/{arm}"].update(cost)
    gz_write(output / "observations.jsonl.gz", rows)
    save(output / "timings.json", dict(by_policy=timings, wall_ns=monotonic_ns() - start,
         make=subprocess.check_output(["make", "--version"], text=True).splitlines()[0], pandas=pd.__version__))
    save(output / "evidence-lock.json", dict(stage="DEVELOPMENT_ONLY", policy="fixed native operations and scorer",
        protocol=digest(REG), source=digest(Path(__file__)), records={name:digest(output/name) for name in RECEIPTS}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.out)
