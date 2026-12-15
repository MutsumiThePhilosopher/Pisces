"""Preserve every measured change while coalescing familiar returns for the slow loop.

The journal is private. Each delivered observation binds an unbroken range of
earlier micro-events. Forecasts in that range are sealed before later frames
arrive; historical catch-up is marked separately. No motor or model is called.
"""
from collections import Counter
from hashlib import sha256
import json
import os
from time import time

from .conjecture import canonical,digest
from .temporal_detail import Temporal,measure


LINE_LIMIT = 524288


def measured_at(packet):
    return packet.get("acquired") or packet["utc"]


class Sequence:
    """Build a hash-linked fast path, or recompute it without collecting new evidence."""
    def __init__(self,journal,check=False):
        self.journal = journal
        self.check = check
        self.parent = "0"*64
        self.motion = Temporal()
        self.when = {}

    def step(self,packet,seal):
        m = measure(packet)
        d = self.motion.update(packet,m)
        data = dict(seq=packet["seq"],source=seal,parent=self.parent,
                    measurement=m,dynamics=d,utc=packet["utc"],acquired=measured_at(packet))
        if self.check:
            line = self.journal.readline(LINE_LIMIT)
            if not line.endswith(b"\n"):
                raise ValueError("incomplete change history")
            read = json.loads(line)
            for key in ("decision","live","ahead"):
                data[key] = read[key]
        else:
            data["decision"] = time()
            data["live"] = -1<=data["decision"]-packet["utc"]<=5
        ahead = []
        for event in d["settled"]:
            k = (event["prediction"]["from_seq"],event["track"])
            issued = self.when.pop(k)
            if (event["status"] not in ("interrupted","end","evicted") and data["live"]
                    and issued is not None and issued<data["acquired"]):
                ahead.append(event["track"])
        if self.check:
            if (data["ahead"]!=ahead or data["live"]!=(-1<=data["decision"]-packet["utc"]<=5)
                    or line!=(canonical(data)+"\n").encode()):
                raise ValueError("change history diverged")
        else:
            data["ahead"] = ahead
            line = (canonical(data)+"\n").encode()
            if len(line)>LINE_LIMIT:
                raise ValueError("unbounded change history")
            self.journal.write(line)
            self.journal.flush()
            os.fsync(self.journal.fileno())
        self.parent = sha256(line).hexdigest()
        for event in d["changes"]:
            if event["forecast"] is not None:
                self.when[data["seq"],event["track"]] = data["decision"] if data["live"] else None
        return data


def surprise(row):
    m,d = row["measurement"],row["dynamics"]
    if d["gap"]:
        return "incomplete"
    if any(x["status"]=="absent" for x in d["settled"]):
        return "nonreturn"
    if m["changed"]:
        if any(x["seen"]==1 for x in d["changes"]):
            return "unfamiliar_region"
        if any(x["repeated"] is not True for x in d["changes"]):
            return "unfamiliar_view"
        if any(not x["expected"] for x in d["changes"]):
            return "timing"
        return "familiar"
    return "quiet"


class Aggregate:
    def __init__(self):
        self.counts = Counter()
        self.reasons = Counter()
        self.selected = None
        self.field = self.peak = None
        self.active = []
        self.notify = False

    def add(self,row,p):
        d,m = row["dynamics"],row["measurement"]
        why = surprise(row)
        self.reasons[why] += 1
        c = self.counts
        if not c:
            self.start = row["seq"]
            self.begin = row["utc"]
        c["packets"] += 1
        c["live"] += int(row["live"])
        c["changed"] += int(m["changed"])
        c["covered"] += int(not d["gap"] and d["sampled"])
        c["novel"] += int(why in ("unfamiliar_region","unfamiliar_view"))
        c["regions"] += len(d["changes"])
        c["expected"] += sum(x["expected"] for x in d["changes"])
        c["returned"] += sum(x["status"]=="returned" for x in d["settled"])
        c["ahead"] += len(row["ahead"])
        c["accurate"] += sum(x["track"] in row["ahead"] and x.get("within",False)
                              for x in d["settled"])
        c["gap"] = max(c["gap"],p["gap"])
        if p["view"]:
            self.field = p["view"]
        if p["sha256"] is None:
            self.field = None
        if p["peak"] is not None:
            self.peak = max(self.peak or 0.,p["peak"])
        self.active.extend(p["features"])
        # A repeated patch must not occlude a distinct simultaneous change.
        for x in d["changes"]:
            rank = (x["repeated"] is not True,not x["expected"],x["energy"],row["seq"])
            if self.selected is None or self.selected[0]<rank:
                self.selected = (rank,row["seq"],x)
        self.notify |= why not in ("quiet","familiar") or bool(self.active)
        return self.notify

    def finish(self,n,p,parent):
        c = self.counts
        last = p["seq"]
        selected = None
        if self.selected is not None:
            _,source,hit = self.selected
            selected = dict(source=source,**hit)
        summary = dict(first=self.start,last=last,head=parent,counts=dict(c),
                       reasons=dict(self.reasons),focus=selected,first_utc=self.begin,
                       field=p.get("field_kind","point/v1"),refresh=p.get("refresh"))
        item = dict(p,seq=n,gap=c["gap"],view=self.field,features=self.active,
                    peak=self.peak,detail_batch=summary)
        item.pop("native",None)
        return item,digest(summary)


def group(rows,trace,check=False):
    seq = None
    stage = Aggregate()
    prev = None
    i = 0
    mode = None
    for p,seal in rows:
        native = bool(p.get("detail"))
        if mode is None:
            mode = native
        if native!=mode:
            raise ValueError("sensor changed mode without a reference frame")
        if not native:
            yield p,seal
            continue
        if seq is None:
            seq = Sequence(trace,check)
        row = seq.step(p,seal)
        salient = stage.add(row,p)
        age = p["t"]-prev if prev is not None else 0.
        # The overview may run slowly during repetition, while all local measurements remain.
        if (prev is None or age>=10 or p["terminal"] or p["sha256"] is None
                or salient and age>=.35 or len(stage.active)>=100):
            yield stage.finish(i,p,seq.parent)
            prev = p["t"]
            stage = Aggregate()
            i += 1
