"""Grade decisions after all actors exit, counting paired backgrounds once."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sqlite3
from time import monotonic
import unicodedata

import numpy as np
from safetensors.torch import load_file
import torch

from . import crossed_turn
from .backbone import file_id,resources
from .crossed_pack import prepare
from .weave_fit import metrics


def explicit(rows):
    def pieces(text):
        z = unicodedata.normalize("NFKC",text).casefold()
        return Counter(z[j:j+n] for n in (1,2) for j in range(len(z)-n+1)
                       if z[j:j+n].isalnum())
    chosen,sizes = [],[]
    start = monotonic()
    for row in rows:
        # Counts, inverse frequencies and ranks are reconstructed at read time.
        sizes.append(sum(6+len(t.encode()) for t,_ in row.observations))
        bank = [pieces(t) for t,_ in row.observations]
        freq = Counter(t for x in bank for t in x.keys())
        weight = {t:math.log(1+(len(bank)-v+.5)/(v+.5)) for t,v in freq.items()}
        mean = sum(x.total() for x in bank)/len(bank)
        selected = []
        for q in row.questions:
            cue = pieces(q)
            def match(j):
                candidate = bank[j]
                scale = 1.2*(.25+.75*candidate.total()/mean)
                return sum(weight[t]*candidate[t]*2.2/(candidate[t]+scale)
                           for t in cue if t in candidate)
            selected.append(max(range(len(bank)),key=match))
        chosen.append(selected)
    return torch.tensor(chosen),dict(max_bytes=max(sizes),mean_bytes=sum(sizes)/len(sizes),
                                     elapsed=monotonic()-start)


class Calendar:
    """The view requested in a question and the day are two independent axes."""
    def __init__(self,days):
        self.db = sqlite3.connect(":memory:")
        self.db.execute("create table pages(view integer primary key, day integer not null)")
        self.db.executemany("insert into pages values(?,?)",
                            [(i,d) for i,d in enumerate(days.flatten().tolist()) if d!=7])
        self.db.execute("pragma query_only=on")
        self.days = days

    def act(self,selected):
        if (selected.shape!=self.days.shape or selected.dtype!=torch.long or
                not ((0<=selected)&(selected<=7)).all()):
            raise ValueError("unknown action")
        opened = 0
        receipts = []
        for slot,page in enumerate(selected.flatten().tolist()):
            if page==7:
                receipts.append(False)
            else:
                row = self.db.execute("select 1 from pages where view=? and day=?",(slot,page)).fetchone()
                opened += 1
                receipts.append(row is not None)
        present = torch.tensor(receipts).reshape(self.days.shape)
        good = present|((selected==7)&(self.days==7))
        if not torch.equal(good,selected==self.days):
            raise RuntimeError("SQL receipt differs from action oracle")
        return dict(opened=opened,found=int(present.sum()),deferred=int((selected==7).sum()),
                    right=int(good.sum()),missed=int(((selected==7)&(self.days!=7)).sum()))


def collect(root,tag,plan,inverse):
    recorded = {}
    for phase,key in (("observe","messages"),("ask","questions")):
        payload = root/(tag+"-"+phase+".safetensors")
        meta = json.loads((root/(tag+"-"+phase+".json")).read_bytes())
        if (meta["source"]!=file_id(crossed_turn.__file__) or meta["observed"]!=plan["files"][key]
                or meta["output"]!=file_id(payload) or meta["phase"]!=phase
                or meta["n"]!=len(inverse) or meta["stored"]!=16448):
            raise ValueError("unmatched role or material")
        recorded[phase] = meta
    a,b = recorded.values()
    if (a["output"]!=b["memory"] or a["memory"] is not None or
            any(a[k]!=b[k] for k in ("source","kind","model","uniform","weights","support","stored"))):
        raise ValueError("inconsistent imprint")
    answers = {}
    for k,x in load_file(payload).items():
        arm,field = k.split(".")
        if x.shape[:2]!=(len(inverse),8) or not torch.isfinite(x).all():
            raise ValueError("unusable reply")
        answers.setdefault(arm,{})[field] = x[inverse]
    return recorded,answers


def analyze(rows,results,is_calendar,principal=("selfa","selfb")):
    changed = torch.tensor([r.changed for r in rows])
    target = torch.tensor([r.labels for r in rows])
    pos = torch.tensor([r.sources for r in rows])
    conflict = torch.tensor([r.contradicts for r in rows])
    mask = torch.zeros_like(pos,dtype=torch.bool).scatter_(1,changed,True)
    c = conflict&mask
    totals,paired = {},{}
    database = Calendar(target) if is_calendar else None
    try:
        for key,item in results.items():
            chosen = item["source"]
            if not ((chosen>=0)&(chosen<8)).all():
                raise ValueError("missing source")
            correct = chosen==pos
            changed_pair = correct[mask].reshape(-1,4).all(-1)
            different = chosen[::2]!=chosen[1::2]
            opposite = (chosen[torch.arange(len(rows))^1]==pos)[mask].reshape(-1,4).all(-1)
            current = dict(source=int(changed_pair.sum()),exchanged=int(opposite.sum()),
                           source_other=int(correct[~mask].sum()),shift_other=int(different[~mask[::2]].sum()),
                           conflict_n=int(c.sum()),conflict_source=int(correct[c].sum()),
                           all_sources=int(correct.reshape(len(rows)//2,-1).all(-1).sum()))
            paired[key] = dict(source=changed_pair.numpy().astype(float))
            if database and "word" in item:
                y,ok = metrics(pos,target,changed,conflict,item["word"],item["forecast"]>.5,
                               item["action"],chosen)
                if y["source"]!=current["source"]:
                    raise RuntimeError("inconsistent pairing")
                hits = database.act(item["action"])
                current.update(y,receipts=hits)
                paired[key]["joint"] = ok["joint"].numpy().astype(float)
            totals[key] = current
    finally:
        if database:
            database.db.close()
    sample = np.random.default_rng(349146).integers(0,len(rows)//2,size=(5000,len(rows)//2))
    compared = {}
    for name in principal:
        if name not in paired:
            continue
        for key,items in paired.items():
            if key==name:
                continue
            for field,value in items.items():
                z = paired[name][field]-value
                compared[name+"-"+key+"-"+field] = dict(mean=float(z.mean()),better=int((z>0).sum()),
                     worse=int((z<0).sum()),interval=np.quantile(z[sample].mean(1),[.025,.975]).tolist())
    return totals,compared


def run(args):
    torch.set_num_threads(1)
    plan = json.loads((args.folder/"seal.json").read_bytes())
    rows,inverse,_,expected = prepare(plan["mode"],plan["seed"],plan["count"])
    if expected!=plan or len(set(args.methods))!=len(args.methods):
        raise ValueError("invalid plan")
    records,outputs = {},{}
    for key in args.methods:
        records[key],replies = collect(args.folder,key,plan,inverse)
        for variant,item in replies.items():
            outputs[key if variant=="actual" else key+"."+variant] = item
    source,details = explicit(rows)
    outputs["bm25"] = dict(source=source)
    methods,comparisons = analyze(rows,outputs,plan["mode"]!="places")
    return dict(plan=plan,program=file_id(__file__),records=records,explicit=details,
                methods=methods,compared=comparisons,resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder",type=Path)
    cli.add_argument("methods",nargs="+")
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
