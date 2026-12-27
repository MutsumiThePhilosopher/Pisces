"""Actual revisions and prospective read/reuse choices inside inherited H05 boundaries."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic_ns, process_time_ns, time_ns

import numpy as np
import pandas as pd

import h05_read_value_native as native
from h05_grounding_protocol import prior
from h05_open_learning_cli import features, token_hash
from h05_open_learning_core import FEATURES, SLOTS
from h05_paired_core import load_core
from h05_paired_stream import PairedStream
from h05_prompt_routing import key as cue_vector
from ps06_particle_belief import digest, gz_write, save


ROOT = Path(__file__).resolve().parent
REG = ROOT / "PREREG/H05-Read-Freshness-Pilot-v1.json"
MODE = ("incremental", "replacement")
METHODS = ("correct", "swapped", "scrambled", "zero", "frozen")
MEMORY = ("last", "frequency")
ACTIONS = ("reuse previous observation", "read current software evidence")


def configuration():
    return json.loads(REG.read_text())


def snapshot():
    names = ("h05_freshness.py", "verify_h05_freshness.py", "h05_read_value_native.py", "h05_paired_core.py",
             "h05_paired_worker.py", "h05_paired_stream.py", "h05_prompt_routing_core.py",
             "h05_open_learning_worker.py", "h05_open_learning_core.py", "h05_open_learning_cli.py",
             "h05_relative_feedback.py", "PREREG/H05-Read-Freshness-Pilot-v1.json")
    return dict(sources={name:digest(ROOT/name) for name in names},
                slow_weights=digest(prior.MODEL), make=subprocess.check_output(["make", "--version"], text=True).splitlines()[0],
                pandas=pd.__version__, numpy=np.__version__)


def freeze(out, commitment):
    if len(commitment) != 64 or set(commitment) - set("0123456789abcdef"):
        raise ValueError("A valid fresh seed commitment is required")
    out.mkdir(parents=True)
    save(out / "freeze.json", snapshot() | {"commitment": commitment})
    save(out / "freeze-receipt.json", {"digest": digest(out/"freeze.json"), "at_ns": time_ns()})


def locked(out, seed):
    receipt = json.loads((out/"freeze-receipt.json").read_text())
    if (digest(out/"freeze.json") != receipt["digest"]
            or json.loads((out/"freeze.json").read_text()) != snapshot() | {"commitment": digest(seed)}):
        raise ValueError("Frozen program, data commitment or native identity changed")
    return receipt


class ReceiptMemory:
    """Equal-capacity fixed width text history; one 16-byte receipt per update."""

    def __init__(self, data=None):
        self.data = bytearray(1024) if data is None else bytearray(data)

    def learn(self, method, changed):
        quote = f"{method} {int(changed)}".encode("ascii").ljust(16)
        self.data[:-16] = self.data[16:]
        self.data[-16:] = quote

    def read(self, method, force):
        selected = []
        for offset in range(0, 1024, 16):
            row = self.data[offset:offset+16].split()
            if row and row[0].decode() == method:
                selected.append(int(row[1]))
        if not selected:
            return True
        if force == "last":
            return bool(selected[-1])
        return sum(selected) * 2 >= len(selected)


def event(seed, root, source, software, stage, visit, method, flip):
    suffix = token_hash(f"{seed}/{root}/{source}/{software}/{stage}/{visit}/{method}")
    burden = (4096 if software == "make" else 192) + 32 * (suffix % 7)
    fixture = native.Fixture(software, int(suffix % 1000000), burden, False)
    shows = dict(software=software, method=method, phase="material revised")
    ident = dict(root=root, source=source, software=software, stage=stage, visit=visit, method=method)
    return fixture, shows, ident, flip


def make_revise(env, method, flip):
    path = env.root/"build.cfg"
    new = b"PACKAGE = bundle\n" if flip else b"PACKAGE = single\n"
    if method == "incremental":
        with path.open("ab") as stream:
            stream.write(new)
        env.work.update(file_write_bytes=len(new), file_write_objects=1)
    else:
        env.store(env.root, "build.cfg", new)
    # The requested product changes even when the production footprint does not.
    extra = b"revised input bytes\n"
    with (env.root/"input.dat").open("ab") as stream:
        stream.write(extra)
    env.expected += extra
    env.work.update(file_write_bytes=len(extra), file_write_objects=1)


def frame_revise(env, method, flip):
    original = env.load_csv(env.right)
    item = int(original["item"].min()) if flip else int(original["item"].max()) + 1
    new = pd.DataFrame({"item":[item], "revision":[2], "price":[171]})
    if method == "incremental":
        incoming = pd.concat([original, new], ignore_index=True)
    else:
        incoming = pd.concat([original.iloc[::-1], new], ignore_index=True)
    incoming.to_csv(env.right, index=False, lineterminator="\n")
    env.work.update(file_write_objects=1, file_write_bytes=env.right.stat().st_size, pandas_concat=1)
    env.baseline[env.right.name] = digest(env.right)
    env.read_frame = None


def revise(env, method, flip):
    if env.fixture.software == "make":
        make_revise(env, method, flip)
    else:
        frame_revise(env, method, flip)
    return {"method": method, "status": "ok"}


@contextmanager
def scope(spec, working, arm, append):
    fixture, visible, ident, flip = spec
    with TemporaryDirectory(prefix="object-", dir=working) as slot:
        path = Path(slot)/"live"
        path.mkdir()
        engine = native.MakeWorkflow if fixture.software == "make" else native.PandasWorkflow
        clock, cpu = monotonic_ns(), process_time_ns()
        env = engine(path, fixture, arm, append)
        env.setup()
        read_fn = env.read_profile if fixture.software == "make" else env.peek
        initial = env.take("initial_native_view", read_fn)
        edit = env.take("native_revision", lambda: revise(env, visible["method"], flip))
        if initial.get("duplicate_count", 0) or native.seen_conflict(fixture.software, initial):
            raise ValueError("Registered visible starting mode changed")
        if edit["method"] != visible["method"]:
            raise ValueError("Presented update method differs from native action")
        yield env, read_fn, initial
        env.time.update(host_end_to_end_ns=process_time_ns()-cpu, wall_end_to_end_ns=monotonic_ns()-clock)


def stimuli(visible):
    # The public operation method is the same interface fact for every native adapter.
    packet = np.zeros((SLOTS, FEATURES+2), np.float32)
    method = visible["method"]
    purpose = f"Review after a {method} operation in {visible['software']}."
    for i, action in enumerate(ACTIONS):
        packet[i, :FEATURES] = features(purpose, action, f"{action} after {method}")[0]
        packet[i, -1] = 1
    packet[-1, :32] = cue_vector(method)
    return packet


def outcome_packet(visible, changed):
    packet = stimuli(visible)
    packet[0, -1] = 1 if changed else 2
    packet[1, -1] = 2 if changed else 1
    return packet.ravel()


def learn(worker, state, visible, changed):
    worker.restore(state)
    return worker.feedback_slate(outcome_packet(visible, changed))


def choice(worker, state, mem, arm, visible):
    if arm in METHODS:
        rank = prior.read_policy(worker, state, stimuli(visible), len(ACTIONS))
        decide = not (rank["scores"][0] > rank["scores"][1])
        return decide, rank
    if arm in MEMORY:
        return mem.read(visible["method"], arm), None
    return arm == "read-all" or (arm == "fixed-invalidator" and visible["method"] == "replacement"), None


def calib(spec, working, arm, append):
    fixture, visible, ident, flip = spec
    with scope(spec, working, arm, append) as (env, read_fn, old):
        new = env.take("calibration_native_view", read_fn)
        stale = native.seen_conflict(fixture.software, new) != native.seen_conflict(fixture.software, old)
        if stale != flip:
            raise ValueError("Native change did not implement the registered condition")
        row = dict(ident, arm=arm, visible=visible, old=old, new=new, stale=stale, actions=env.receipts)
    return row, env.work, env.time


def apply(env, arm, known):
    if env.fixture.software == "make":
        if known or arm == "prepare-all":
            env.take("stage_directory", env.isolated)
            env.take("build", lambda: env.build(env.stage))
            env.take("publish", env.publish)
        else:
            env.take("build", lambda: env.build(env.root))
    else:
        if known or arm == "prepare-all":
            env.take("normalize_tariffs", lambda: env.prepare(shortcut=True))
        env.take("join", env.join)


def evaluate(spec, working, worker, state, mem, arm, append):
    fixture, visible, ident, _ = spec
    with scope(spec, working, arm, append) as (env, read_fn, old):
        read, rank = choice(worker, state, mem, arm, visible)
        # The prospective choice, including logits, is sealed before the next native action.
        planned = dict(ident, arm=arm, operation="decision", inspect=read, rank=rank)
        plan = append(planned)
        cached = native.seen_conflict(fixture.software, old)
        known = native.seen_conflict(fixture.software, env.take("fresh_native_view", read_fn)) if read else cached
        apply(env, arm, known)
        physical = env.independent()
        row = dict(ident, arm=arm, visible=visible, plan=planned, plan_hash=plan,
                   actions=env.receipts, readback=physical, logical_io=dict(env.work))
    return row, env.time


def run(out, seedfile):
    seal = locked(out, seedfile)
    started = time_ns()
    seed, cfg = int(seedfile.read_text()), configuration()
    working = out/"scratch"
    working.mkdir()
    base = load_core(prior.MODEL).initialize()
    train, scored, costs = [], [], defaultdict(Counter)
    with PairedStream(prior.MODEL, "prototype") as worker, (out/"decisions.jsonl").open("x", encoding="ascii") as ledger:
        def append(data):
            line = native.json_line(data)
            ledger.write(line + "\n")
            ledger.flush()
            return native.digest_bytes(line.encode())
        for root in range(cfg["roots"]):
            orientation = (token_hash(f"{seed}/{root//2}/quality") & 1) ^ (root % 2)
            for source, target in cfg["source_target_pairs"]:
                states = dict.fromkeys(METHODS, base)
                mem = ReceiptMemory()
                for visit in range(cfg["observations_per_source"]):
                    method = MODE[visit % 2]
                    direction = (visit % 2) == orientation
                    for arm, flip in (("correct", direction), ("swapped", not direction)):
                        spec = event(seed, root, source, source, "source", visit, method, flip)
                        row, work, elapsed = calib(spec, working, arm, append)
                        states[arm], row["numeric"] = learn(worker, states[arm], row["visible"], row["stale"])
                        if arm == "correct":
                            states["scrambled"], row["permuted"] = learn(worker, states["scrambled"], row["visible"], not row["stale"])
                            mem.learn(method, row["stale"])
                        train.append(row)
                        costs[f"{source}/source/{arm}"].update(work)
                        costs[f"{source}/source/{arm}"].update(elapsed)
                states["frozen"] = states["correct"]

                def panel(stage, visit, software, methods, invert):
                    for j, method in enumerate(MODE):
                        condition = (j == orientation) ^ invert
                        spec = event(seed, root, source, software, stage, visit, method, condition)
                        for arm in methods:
                            row, cost = evaluate(spec, working, worker, states.get(arm), mem, arm, append)
                            scored.append(row)
                            ident = f"{source}/{software}/{stage}/{arm}"
                            costs[ident].update(row["logical_io"])
                            costs[ident].update(cost)

                panel("software-transfer", 0, target, cfg["controls"], False)
                panel("source-reuse", 0, source, cfg["controls"], False)
                reversal_arms = ("correct", "frozen", "last", "frequency", "read-all")
                for visit in range(cfg["reversal_pairs"] + 1):
                    if visit in cfg["report_at"]:
                        panel("reversal", visit, target, reversal_arms, True)
                    if visit == cfg["reversal_pairs"]:
                        continue
                    for j, method in enumerate(MODE):
                        spec = event(seed, root, source, target, "calibrate-reversal", visit, method, j != orientation)
                        row, work, elapsed = calib(spec, working, "correct", append)
                        states["correct"], row["numeric"] = learn(worker, states["correct"], row["visible"], row["stale"])
                        mem.learn(method, row["stale"])
                        train.append(row)
                        costs[f"{source}/{target}/reversal-calibration"].update(work)
                        costs[f"{source}/{target}/reversal-calibration"].update(elapsed)
    shutil.rmtree(working)
    gz_write(out/"training.jsonl.gz", train)
    gz_write(out/"actions.jsonl.gz", scored)
    files = ("training.jsonl.gz", "actions.jsonl.gz", "decisions.jsonl")
    save(out/"execution-lock.json", dict(start=started, end=time_ns(), commit=seal["digest"],
                                       files={name:digest(out/name) for name in files}))
    save(out/"resources.json", dict(group_costs=costs, sealed_worker=worker.opening,
         closing_worker=worker.closing, sent=worker.sent, received=worker.received,
         numeric_persistent=1024, receipt_persistent=1024, shared_current_observation_bytes=1, gpu=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "run"))
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=Path)
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze(args.out, args.seed.read_text().strip())
    else:
        run(args.out, args.seed)
