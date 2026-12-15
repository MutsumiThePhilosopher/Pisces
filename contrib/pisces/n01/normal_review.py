"""Independent read-only audit and optional conditional re-scoring of actual decisions.

Never starts the dispatcher, invokes a device or applies a choice. The report
contains counts, costs and conditional probabilities, not private content.
"""
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import torch

from . import action_space as actions,neural_worker,ordinary,sensory,world_fit,witnesses
from .conjecture import canonical,digest
from .trajectory import Journal,materialize


def projection(db,root,*,account_repeats=False):
    """Match the full audit, optionally accounting for exact transport repeats.

    A repeated append may not advance the owner cursor, introduce a gap,
    change a payload or leave the projected tail behind the SQLite owner.
    The original strict API remains the default.
    """
    ident = (root/"trajectory.id").read_text().strip()
    import uuid
    if str(uuid.UUID(ident))!=ident:
        raise ValueError("invalid trajectory ID")
    trace = root/"trajectories"/(ident[:8]+"-pisces")/"trajectory.jsonl"
    if trace.is_symlink() or trace.parent.is_symlink():
        raise PermissionError("external trajectory")
    rows = iter(db.execute("SELECT seq,kind,body FROM audit ORDER BY seq"))
    count,last = 0,None
    repeats = []
    with trace.open(encoding="utf-8") as stream:
        for raw in stream:
            entry = json.loads(raw)
            if entry.get("source")!="pisces-ledger":
                continue
            last = entry["audit_seq"]
            if account_repeats and type(last)==int and 0<last<=count:
                saved = db.execute("SELECT seq,kind,body FROM audit WHERE seq=?",(last,)).fetchone()
                repeats.append(last)
            else:
                saved = next(rows,None)
                count += 1
            if saved is None or tuple(saved)!=(last,entry["kind"],entry["content"]):
                raise ValueError("changed Headlong projection")
    if next(rows,None) is not None or (count and last!=count):
        raise ValueError("wait for the trajectory to drain")
    if account_repeats:
        return dict(projected=count,redundant=len(repeats),duplicates=digest(repeats),
                    first=min(repeats,default=None),last=max(repeats,default=None))
    return count


def published_projection(db,root):
    """Only transport repeats already sealed at cutover may be present.

    Continue checking each exported payload and the *new* end of the
    ledger. A fresh duplicate, even if identical, still deserves review.
    """
    from . import release
    marker = root/release.MARK
    if not marker.exists() and not marker.is_symlink():
        return projection(db,root)
    binding = release.binding(root)
    directory = release.private(Path(binding["path"]),directory=True)
    data = json.loads(release.local(directory,"release.json").read_bytes())
    if (digest(data)!=binding["pin"] or digest(data["history"])!=binding["frontier"] or
            data["format"]!=release.FORMAT):
        raise ValueError("unverified cutover history")
    expected = data["history"]["projection"]
    actual = projection(db,root,account_repeats=True)
    if (actual["projected"]<expected["projected"] or
            dict(actual,projected=expected["projected"])!=expected):
        raise ValueError("unexpected projection repeat or missing tail")
    return actual["projected"]


def open_log(db,root):
    spec = json.loads((root/"neural.json").read_bytes())
    world,language,revision = ordinary.verify_assets(spec["assets"])
    net,meta = world_fit.load(world)
    if meta["digest"]!=spec["visual"] or revision!=spec["backbone"]:
        raise ValueError("different asset versions")
    log = Journal(SimpleNamespace(db=db),net,meta["digest"],revision,readonly=True)
    eye = sensory.Field(log,root)
    return log,eye,language


def readout(log,uid):
    source = log.read(uid)
    binary = materialize(log.db,source["code"])
    neural_worker.decode_state(source["desc"],binary)
    return dict(desc=source["desc"],value=neural_worker.b64(binary))


def without_state(offer):
    lines = offer["prompt"].splitlines()
    values = json.loads(lines[1])
    values.pop("全景模型预计变化强度",None)
    values.pop("全景观测修订量",None)
    values.pop("共享状态预计下次出现新画面的概率",None)
    return actions.menu(offer["options"],values)


def compare(log,entry,channel):
    offer = entry["offer"]
    values = [readout(log,k) for k in entry["codes"]]
    tests = [("full",offer,values),("latest",offer,values[-1:]),
             ("no_memory",offer,[]),("no_dynamics",without_state(offer),values)]
    result = {}
    for name,test,items in tests:
        req = dict(op="rank",revision=log.semantic,prompt=test["prompt"],
                   symbols=test["symbols"],read=items)
        channel.send(req)
        channel.job.result(timeout=180)
        reply = channel.collect()
        if "value" not in reply:
            raise ValueError("cannot score offline comparison")
        selected = actions.choose(test,reply["value"])
        if name=="full":
            if selected!=entry["action"] or reply["value"]["context"]!=entry["score"]["context"]:
                raise ValueError("the original decision cannot be reproduced")
        result[name] = dict(action=selected,conditional=reply["value"]["conditional"])
    return result


def review(root,ablate=0):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    path = root/"control.sqlite3"
    if path.is_symlink() or root.stat().st_mode&0o077:
        raise PermissionError("private local profile required")
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("BEGIN")
        projected = published_projection(db,root)
        log,eye,language = open_log(db,root)
        uses = Counter()
        receipts = Counter()
        operations = Counter()
        epochs = {}
        for body,seq in db.execute("SELECT body,seq FROM audit WHERE kind='startup' ORDER BY seq"):
            epochs[seq] = json.loads(body)["epoch"]
        owners = {}
        for body,seq in db.execute("SELECT body,seq FROM audit WHERE kind='neural' ORDER BY seq"):
            e = json.loads(body).get("exhibit",{})
            if "id" in e:
                owners[e["id"]] = epochs[max(t for t in epochs if t<seq)]
        earlier = byte_count = reads = trials = cross = cost = 0
        decisions,closed,issues = {},set(),set()
        entries = []
        writes = set()
        visible = witnesses.Visible(log)
        recalled = recalled_before = 0
        for ix,item in enumerate(log.history.events):
            if item.speaker=="workbench/1":
                source = json.loads(item.content)
                key = source.get("recalled")
                used = source.get("evidence",[])
                if used:
                    if (item.based_on!=tuple(used+([key] if key else []))
                            or log.history.available(item.uid,item.happened,known=ix+1) is None):
                        raise ValueError("unavailable or different workbench support")
                if key:
                    details = log.read(key)["detail"]
                    offered = source["view"]["details"]["我以前的解读_待核实"]
                    if (not set(details["evidence"]).intersection(used) or details["truncated"]
                            or details["note"]!=offered):
                        raise ValueError("misattributed interpretation")
                    recalled += 1
                    recalled_before += int(owners[key]<owners[item.uid])
                continue
            if item.speaker not in (ordinary.SPEAKER,ordinary.OUTCOME):
                continue
            row = json.loads(item.content)
            match row["kind"]:
                case "opportunity":
                    issues.add(item.uid)
                case "inference":
                    operations[row["operation"]] += 1
                    cost += row["report"]["wall"]
                case "impression":
                    code = readout(log,item.uid)
                    point = row["point"]
                    sensory.resolve(log,point)
                    if point["uid"]!=code["desc"]["source"] or point["track"]!=code["desc"]["key"]:
                        raise ValueError("changed visual attribution")
                    writes.add(item.uid)
                    byte_count += code["desc"]["bytes"]
                case "choice":
                    offer,score = row["offer"],row["score"]
                    if (row["opportunity"] not in issues or row["opportunity"] in decisions or
                         digest(offer["prompt"])!=score["context"] or
                         actions.choose(offer,score)!=row["action"] or not set(row["codes"])<=writes or
                         score["imprints"]!=[log.read(u)["desc"]["seal"] for u in row["codes"]]):
                        raise ValueError("action is not the admitted neural selection")
                    decisions[row["opportunity"]] = row["action"]
                    if row["codes"]:
                        entries.append(row)
                        reads += len(row["codes"])
                        old = sum(owners[u]<owners[item.uid] for u in row["codes"])
                        cross += old
                        earlier += sum(log.history.positions[u]<log.history.positions[row["opportunity"]]
                                       for u in row["codes"])
                    uses[row["action"]] += 1
                case "receipt":
                    op = row["opportunity"]
                    if op in closed or op not in issues or (
                            row["status"]=="applied" and decisions.get(op)!=row["action"]):
                        raise ValueError("invalid settlement")
                    key = row["detail"].get("ordinary")
                    if key:
                        record = db.execute("""SELECT c.body,r.body FROM candidates c
                             JOIN receipts r ON c.id=r.id WHERE c.id=?""",(key,)).fetchone()
                        if record is None:
                            raise ValueError("missing ordinary receipt")
                        choice,returned = map(json.loads,record)
                        if (choice["action"]!=row["action"] or returned["status"]!=row["status"] or
                                choice["decision"]["model"]!=ordinary.MODEL):
                            raise ValueError("not the authorized selection")
                    receipts[row["status"]] += 1
                    if row["status"]=="applied":
                        visible.retain(item.uid,row["detail"])
                    closed.add(op)
                case "test":
                    trials += 1
        results = []
        if ablate:
            with closing(neural_worker.Channel(language)) as control:
                for item in entries[-ablate:]:
                    results.append(compare(log,item,control))
        return dict(projected=projected,epochs=len(epochs),pairs=log.calls,events=log.history.version,
                    scene_updates=log.session.status()["received"],sensing=eye.counters,
                    operations=dict(operations),inference_seconds=round(cost,5),written=len(writes),
                    bytes=byte_count,reads=reads,reused=earlier,across_restart=cross,
                    selected=dict(uses),settled=dict(receipts),pending=len(issues-closed),tests=trials,
                    evidence=visible.status(),recalls=recalled,recalled_across_restart=recalled_before,
                    redispatched=0,comparison=results)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--ablate",type=int,choices=range(0,9),default=0)
    print(canonical(review(**vars(cli.parse_args()))))
