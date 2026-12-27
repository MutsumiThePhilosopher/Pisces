"""Bind paired public native receipts while retaining the earlier H05 action state."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import shlex
import time

import numpy as np

import h05_freshness as freshness
from h05_freshness_alias_audit import numeric_replay
from h05_grounding_protocol import prior
import h05_native_receipt_world as native
from h05_paired_core import load_core
from h05_paired_protocol import pair_frame
from h05_paired_stream import PairedStream
from h05_prompt_routing import key as cue_vector
from h05_read_value_native import digest_bytes, json_line
from ps06_particle_belief import digest, gz_write, rows, save


ROOT = Path(__file__).parent
REG = ROOT / "PREREG/H05-Native-Receipt-Alignment-v1.json"
LEARNERS = ("aligned", "crossed", "unbound", "zero-action", "anchor-ceiling")
SIMPLE = ("literal", "lexical", "native-rule", "read-all")


def config():
    return json.loads(REG.read_text())


def signature(previous):
    stable = json.loads((previous/"stable-signature.json").read_text())
    if any(digest(previous/n) != wanted for n,wanted in stable.items()):
        raise ValueError("The source history was modified")
    names = ("h05_native_receipt_world.py", "h05_receipt_alignment.py", "verify_h05_receipt_alignment.py",
             "h05_paired_core.py", "h05_paired_protocol.py", "h05_paired_stream.py", "h05_freshness.py",
             "h05_freshness_alias_audit.py", "h05_open_learning_worker.py")
    return dict(stage=config()["stage"], parent=stable, parent_seed=digest(previous/"holdout.seed"),
                sources={n:digest(ROOT/n) for n in names}, prereg=digest(REG),
                software={n:importlib.metadata.version(n) for n in ("PyYAML","jsonschema","numpy")},
                native_tar=digest(Path("/usr/bin/tar")), slow=digest(prior.MODEL))


def freeze(result, previous, commitment):
    if len(commitment) != 64 or set(commitment) - set("0123456789abcdef"):
        raise ValueError("Receipt experiment requires a valid holdout commitment")
    result.mkdir(parents=True)
    save(result/"freeze.json", signature(previous) | {"commitment":commitment})
    save(result/"freeze-receipt.json", {"digest":digest(result/"freeze.json"),"closed_ns":time.time_ns()})


def lock(result, previous, material):
    record = json.loads((result/"freeze-receipt.json").read_text())
    if (digest(result/"freeze.json") != record["digest"]
            or json.loads((result/"freeze.json").read_text()) != signature(previous) | {"commitment":digest(material)}):
        raise ValueError("Receipt experiment freeze no longer matches")
    return record


class Table:
    """A single 1024-byte control: source recent outcomes and genuine target receipt pairs."""

    def __init__(self):
        self.buffer = bytearray(1024)

    def source(self, method, hit):
        item = f"{method} {int(hit)}".encode("ascii").ljust(16)
        self.buffer[:496] = self.buffer[16:512]
        self.buffer[496:512] = item

    def add(self, raw, method):
        record = f"{method}\t{raw}".encode("ascii")
        if len(record) > 64:
            raise ValueError("Native pair longer than registered receipt slot")
        self.buffer[512:960] = self.buffer[576:]
        self.buffer[960:] = record.ljust(64)

    def guess(self, arm, native_receipt):
        if arm == "read-all":
            return True
        pairings = {}
        for i in range(512,1024,64):
            if self.buffer[i]:
                method, raw = self.buffer[i:i+64].decode("ascii").strip().split("\t",1)
                pairings[raw] = method
        raw = native_receipt["raw"]
        if arm == "native-rule":
            method = native_method(native_receipt)
        elif raw in pairings:
            method = pairings[raw]
        elif arm == "lexical" and pairings:
            method = pairings[max(pairings, key=lambda t: float(cue_vector(t) @ cue_vector(raw)))]
        else:
            return True
        found = []
        for i in range(0,512,16):
            row = self.buffer[i:i+16].split()
            if row and row[0].decode("ascii") == method:
                found.append(int(row[1]))
        return bool(found[-1]) if found else True


def native_method(receipt):
    raw = shlex.split(receipt["raw"])
    if receipt["kind"] == "native-argv":
        incremental = raw[1] in ("-r","--append")
    elif receipt["kind"] == "native-file-mode":
        incremental = raw[3] == "ab"
    else:
        incremental = bool(int(raw[4]) & os.O_APPEND)
    return native.METHODS[int(not incremental)]


def inherit(previous, worker, model):
    states = numeric_replay(previous, worker, model.initialize())
    tables = defaultdict(Table)
    for row in rows(previous/"training.jsonl.gz"):
        if row["stage"] == "source" and row["arm"] == "correct":
            tables[row["root"],row["source"]].source(row["visible"]["method"],row["stale"])
    return states, tables


def fixture(seed, root, software, phase, method, prefix, changed, style):
    token = freshness.token_hash(f"{seed}/{root}/{software}/{phase}/{method}/{prefix}") % (10**10)
    return native.Fixture(software, token, method, bool(changed), style)


def bind(worker, state, anchor, raw):
    worker.restore(state)
    updated, proof = worker.feedback_slate(pair_frame(anchor, raw))
    for name in ("fast","trace"):
        np.testing.assert_array_equal(updated[name],state[name])
    return updated, proof


def refs(root, source, software, phase, arm, context):
    return dict(root=root, source=source, software=software, phase=phase, arm=arm,
                method=context.method, token=context.token, style=context.style)


def publish(book, opinion):
    if book.spec.software == "tar" and opinion:
        result = book.act("preserve_member", book.backup)
        opinion = result["present"]
    return book.act("publish_result", lambda: book.publish(opinion))


def make_plan(worker, state, table, arm, receipt, context):
    if arm in SIMPLE:
        return table.guess(arm, receipt), None
    visible = {"software":context.software,"method":context.method if arm == "anchor-ceiling" else receipt["raw"]}
    rank = prior.read_policy(worker, state, freshness.stimuli(visible), 2)
    return not rank["scores"][0] > rank["scores"][1], rank


def run(result, previous, material):
    frozen = lock(result, previous, material)
    opening = time.time_ns()
    model = load_core(prior.MODEL)
    cfg = config()
    seed = int(material.read_text())
    past_seed = int((previous/"holdout.seed").read_text())
    working = result/"scratch"
    working.mkdir()
    calibration, test, retention = [],[],[]
    wire = defaultdict(Counter)
    with PairedStream(prior.MODEL,"prototype") as worker, (result/"decisions.jsonl").open("x",encoding="ascii") as ledger:
        started = time.monotonic_ns()

        def append(row):
            line = json_line(row)
            ledger.write(line+"\n")
            ledger.flush()
            return digest_bytes(line.encode())

        initial, tables = inherit(previous, worker, model)
        for root in range(cfg["roots"]):
            orientation = (freshness.token_hash(f"{past_seed}/{root//2}/quality") & 1) ^ (root % 2)
            for source, target in cfg["software"]:
                anchor_state = initial[root,source]
                states = dict.fromkeys(LEARNERS, anchor_state)
                table = tables[root,source]
                for visit in range(cfg["pair_count_per_operation"]):
                    for mode in native.METHODS:
                        # Do not reveal the task-specific effect. Pair the public operation with the real report.
                        coin = freshness.token_hash(f"{seed}/{root}/{target}/{mode}/{visit}") & 1
                        sample = fixture(seed,root,target,"alignment",mode,visit,coin,"long")
                        tag = refs(root,source,target,"alignment","shared",sample)
                        with native.world(sample, working, lambda op,i:append(dict(tag,op=op,index=i))) as (book,_,raw):
                            row = dict(tag, native=raw, actions=book.operations)
                            for arm,hint in (("aligned",mode),("crossed",next(v for v in native.METHODS if v != mode))):
                                states[arm],row[arm] = bind(worker,states[arm],hint,raw["raw"])
                            table.add(raw["raw"],mode)
                            wire[f"{target}/alignment"].update(book.cost)
                            calibration.append(row)
                states["zero-action"] = {
                    **states["aligned"], "fast":np.zeros_like(states["aligned"]["fast"]),
                    "trace":np.zeros_like(states["aligned"]["trace"]),
                }
                for style in ("long","short"):
                    for j,mode in enumerate(native.METHODS):
                        sample = fixture(seed,root,target,"evaluation",mode,0,j == orientation,style)
                        for arm in cfg["arms"]:
                            tag = refs(root,source,target,"evaluation",arm,sample)
                            with native.world(sample,working,lambda op,i:append(dict(tag,op=op,index=i))) as (book,old,raw):
                                inspect,rank = make_plan(worker,states.get(arm),table,arm,raw,sample)
                                choice = dict(tag,op="choice",inspect=inspect,rank=rank)
                                proof = append(choice)
                                sensed = book.act("fresh_native_view",book.observe) if inspect else old
                                publish(book,sensed["reinspect_required"])
                                final = book.verify()
                                test.append(dict(tag,native=raw,decision=choice,proof=proof,actions=book.operations,
                                                 final=final,cost=dict(book.cost)))
                                wire[f"{target}/{style}/{arm}"].update(book.cost)

                for i,method in enumerate(native.METHODS):
                    spec = freshness.event(seed,root,source,source,"alignment-source-retention",0,method,i == orientation)
                    for arm in ("aligned","crossed","unbound"):
                        # Use the same native source vocabulary and physical test object for each arm.
                        original = dict(spec[2], arm=arm)

                        def record(action):
                            return append(dict(original,data=action))

                        row,cost = freshness.evaluate(spec,working,worker,states[arm],None,"correct",record)
                        retention.append(dict(row,intervention=arm))
                        wire[f"{source}/source-retention/{arm}"].update(row["logical_io"])
                        wire[f"{source}/source-retention/{arm}"].update(cost)
    shutil.rmtree(working)
    gz_write(result/"alignment.jsonl.gz",calibration)
    gz_write(result/"trajectories.jsonl.gz",test)
    gz_write(result/"retention.jsonl.gz",retention)
    stable = ("alignment.jsonl.gz","trajectories.jsonl.gz","retention.jsonl.gz","decisions.jsonl")
    save(result/"trajectory-lock.json", dict(opened_ns=opening,finished_ns=time.time_ns(),freeze=frozen["digest"],
                                            files={n:digest(result/n) for n in stable}))
    save(result/"resources.json", dict(durable_neural=1024,durable_receipts=1024,shared_current_observation_bytes=1,
         native=wire, wall_ns=time.monotonic_ns()-started, worker=dict(seal=worker.opening,end=worker.closing,
         sent=worker.sent,received=worker.received),gpu=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","run"))
    parser.add_argument("out",type=Path)
    parser.add_argument("previous",type=Path)
    parser.add_argument("material",type=Path)
    args = parser.parse_args()
    if args.mode == "freeze":
        freeze(args.out,args.previous,args.material.read_text().strip())
    else:
        run(args.out,args.previous,args.material)
