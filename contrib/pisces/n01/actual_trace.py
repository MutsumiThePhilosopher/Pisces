"""Read-only, time-indexed views of one real trajectory for offline learning.

Called after each verified transition, before the next. Snapshot references
do not slide forward as the world moves during generation. This derivative
cache cannot dispatch a tool, commit an event or restore a controller.
"""
import argparse
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import zlib

import torch
from safetensors.torch import load_file,save

from . import activities as a,ordinary,world_fit
from .conjecture import canonical,digest
from .trajectory import Journal,materialize
from .world_loop import digest_state


FORMAT = "actual-trace/1"


def cut(data,*names):
    return {key:data[key] for key in names if key in data}


def blocks(state):
    """Same projection in replay and inference. Slot indices are scene-local."""
    def sample(v):
        return v[0].detach().cpu().contiguous().clone()
    return dict(field=sample(state.field[:,:,:26]),
                slots=sample(torch.cat((state.background[:,None],state.objects),1)),
                belief=sample(state.belief))


@dataclass
class Trace:
    header: dict
    events: list
    scenes: list
    tensors: dict

    def __post_init__(self):
        if self.header["format"]!=FORMAT:
            raise ValueError("unknown cache format")
        self.index = {e["uid"]:e for e in self.events}
        self.loc = {e["uid"]:i for i,e in enumerate(self.scenes)}
        if (len(self.index)!=len(self.events) or len(self.loc)!=len(self.scenes)
                or any(len(t)!=len(self.scenes) for t in self.tensors.values())
                or any(x["seq"]>=y["seq"] for s in (self.events,self.scenes) for x,y in zip(s,s[1:]))):
            raise ValueError("inconsistent episode order")
        self.authors = {e["value"]["turn"]:e for e in self.events if e["source"] in (a.INNER,a.ACTOR)}
        self.work = {e["value"]["turn"]:e for e in self.events if e["kind"]=="working"}
        self.results = {e["value"]["order"]:e for e in self.events if e["source"]==a.REPORT}
        for e in self.events:
            if e["kind"]=="started" and e.get("scene") is not None:
                scene = self.scenes[self.loc[e["scene"]]]
                if scene["seq"]>=e["seq"] or scene["state"]!=e["value"]["observed_state"]:
                    raise ValueError("inconsistent scene reference")
        for turn,e in self.authors.items():
            start = self.index[turn]
            reading = self.work[turn]
            if (not start["seq"]<reading["seq"]<e["seq"] or
                    reading["value"]["state"]!=start["value"]["observed_state"]):
                raise ValueError("inconsistent start or write")
            receipt = self.results.get(e["uid"])
            if receipt and (receipt["seq"]<=e["seq"] or e["source"]!=a.ACTOR):
                raise ValueError("unbound outcome")

    def summary(self):
        return dict(through=self.header["through"],calls=self.header["calls"],
                    events=len(self.events),scenes=len(self.scenes),turns=len(self.work),
                    writes=len(self.authors),receipts=len(self.results),
                    shapes={k:list(v.shape) for k,v in self.tensors.items()},
                    actions=Counter(e["value"]["tool"] for e in self.results.values()))

    def save(self,dst):
        if dst.parent.stat().st_mode&0o077:
            raise PermissionError("private cache directory required")
        raw = canonical([self.header,self.events,self.scenes]).encode()
        info = torch.frombuffer(bytearray(zlib.compress(raw,3)),dtype=torch.uint8)
        data = save(dict(meta=info,**self.tensors))
        with dst.open("xb") as f:
            f.write(data)

    @classmethod
    def read(cls,src):
        if src.is_symlink() or src.stat().st_mode&0o077:
            raise PermissionError("private snapshot required")
        data = load_file(str(src))
        return cls(*json.loads(zlib.decompress(data.pop("meta").numpy().tobytes())),data)


def effect_input(source,value):
    """Use resolved arguments for the state, keep the original expression on record."""
    if source==a.ACTOR and "effect_args" in value:
        args = value["effect_args"]
        req = value["request"]
        if digest([value["scope"],req["tool"],args])!=value["bound_arguments"]:
            raise ValueError("changed action binding")
        return dict(value,authored_args=req.get("args"),request=dict(req,args=args))
    return value


def project(root,*,reconstruct=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = root/"neural.json"
    path = root/"control.sqlite3"
    if cfg.is_symlink() or path.is_symlink() or root.stat().st_mode&0o077:
        raise PermissionError("private local profile required")
    spec = json.loads(cfg.read_bytes())
    world,_,revision = ordinary.verify_assets(spec["assets"])
    net,meta = world_fit.load(world)
    if meta["digest"]!=spec["visual"] or revision!=spec["backbone"]:
        raise ValueError("different asset versions")
    scenes,events,tensors = [],[],[]
    history = []

    def collect(log,seq,event,call):
        if reconstruct is not None:
            if seq==reconstruct["through"]:
                if (log.tail!=reconstruct["tail"] or log.calls!=reconstruct["calls"] or
                        log.semantic!=reconstruct["revision"] or log.revision!=reconstruct["world"]):
                    raise ValueError("unbound history checkpoint")
                history.append(log.history)
            return
        owner = log.session.owner
        if call[0]=="observe":
            uid = call[1]
            data = log.read(uid)
            if data["state"]!=digest_state(owner.current):
                raise ValueError("bad numerical binding")
            scenes.append(dict(seq=seq,**data))
            tensors.append(blocks(owner.current))
            return
        if call[0]!="intake":
            return
        record = call[1]
        uid,source = record["uid"],record["speaker"]
        item = dict(seq=seq,uid=uid,source=source,when=event["when"],at=record["happened"],
                    role=record["kind"],parents=record["based_on"],retire=record["cuts"],
                    payload=event["payload"])
        x = json.loads(record["content"])
        if source=="function-maintenance/1":
            x = {"measurements":[cut(m,"metric","unit","value","coverage","error") for m in x]}
        elif source=="sensory-stream/1":
            x = cut(x,"summary","screen","recorded")
        elif source=="sensory-inference/1":
            x = cut(x,"feedback","signal","novelty","needs","admission","quiet","uid")
        elif source==a.LANGUAGE:
            if x["kind"]=="started":
                if x["observed_state"]!=digest_state(owner.current) or x["history"]!=owner.version-1:
                    raise ValueError("decision opened on a different world state")
                item["scene"] = scenes[-1]["uid"] if scenes else None
            elif x["kind"]=="working":
                request = json.loads(materialize(log.db,x["request"]))
                if digest(request["prompt"])!=x["prompt"]:
                    raise ValueError("different generation prompt")
                ctx = request["context"]
                if ctx["state"]!=x["state"]:
                    raise ValueError("different working state")
                x["read"] = cut(ctx,"refs","shown","default_refs","figure_refs","history","when")
            elif x["kind"] not in ("end","inference"):
                return
        elif source in (a.ACTOR,a.INNER) and x.get("semantic_ref"):
            data = json.loads(materialize(log.db,x["semantic_ref"]))
            if digest({k:v for k,v in data.items() if k!="seal"})!=data.get("seal"):
                raise ValueError("changed semantic material")
            x["semantic"] = data
        elif source==a.REPORT:
            x = {k:v for k,v in x.items() if k not in ("picture","cost")}
        elif source not in (a.VERSION,a.INNER,a.ACTOR,a.MEMORY,"personal-reading/1",
                            "personal-revision/1","visual-consequence/1","theory-graph/1") and not record["cuts"]:
            return
        events.append(dict(item,kind=x.get("kind",source),value=effect_input(source,x)))

    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("BEGIN")
        log = Journal(SimpleNamespace(db=db),net,meta["digest"],revision,
                      readonly=True,on_verified=collect)
        header = dict(format=FORMAT,revision=revision,world=meta["digest"],tail=log.tail,
                      calls=log.calls,through=log.last_audit)
    if reconstruct is not None:
        if len(history)!=1:
            raise ValueError("history prefix unavailable")
        return history[0]
    return Trace(header,events,scenes,{k:torch.stack([t[k] for t in tensors]) for k in tensors[0]})


def main():
    import os
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("profile",type=Path)
    parser.add_argument("cache",type=Path)
    opts = parser.parse_args()
    sample = project(opts.profile)
    sample.save(opts.cache)
    print(canonical(Trace.read(opts.cache).summary()))


if __name__=="__main__":
    main()
