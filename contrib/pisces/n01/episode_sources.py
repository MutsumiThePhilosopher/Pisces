"""Cache an exact, dependency-closed slice of a verified History, for drafts only."""
import argparse
from dataclasses import asdict
import gzip
import json
import os
from pathlib import Path

from . import activities as a,basis
from .conjecture import canonical,digest


def archive(trace,history,path):
    if path.parent.stat().st_mode&0o077:
        raise PermissionError("private cache required")
    used = {e["uid"] for e in trace.events if e["kind"]=="working" or e["source"] in (
        a.ACTOR,a.INNER,a.REPORT,a.MEMORY,"personal-reading/1","visual-consequence/1")}
    todo = list(used)
    for key in todo:
        event = history.read(key)
        origins = [history.events[ix].uid for ix,_ in history.retired[event.origin]]
        for dep in (*event.based_on,*origins,*(cut.origin for cut in event.cuts)):
            if dep not in used:
                used.add(dep)
                todo.append(dep)
    selected = [asdict(e) for e in history.events if e.uid in used]
    tag = digest([trace.header,selected])
    with gzip.open(path,"xb") as f:
        f.write(canonical(dict(header=trace.header,records=selected,seal=tag)).encode())
    return tag


def restore(header,path):
    if path.is_symlink() or path.stat().st_mode&0o077:
        raise PermissionError("private cache required")
    with gzip.open(path,"rb") as f:
        doc = json.load(f)
    if doc["header"]!=header or doc["seal"]!=digest([header,doc["records"]]):
        raise ValueError("different evidence projection")
    history = basis.History()
    for record in doc["records"]:
        history = history.commit(basis.parse(record))
    return history


def main():
    from .actual_trace import Trace,project
    from .theory_graph import Anchor
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("profile",type=Path)
    ap.add_argument("trace",type=Path)
    ap.add_argument("output",type=Path)
    args = ap.parse_args()
    trace = Trace.read(args.trace)
    history = project(args.profile,reconstruct=trace.header)
    tag = archive(trace,history,args.output)
    check = restore(trace.header,args.output)
    for e in (*trace.authors.values(),*trace.results.values()):
        uid = Anchor.bind(e,check).uid
        if check.lineage[uid]!=history.lineage[uid] or check.roots[uid]!=history.roots[uid]:
            raise ValueError("incomplete evidence ancestry")
    print(canonical(dict(events=check.version,seal=tag,full=history.version)))


if __name__=="__main__":
    main()
