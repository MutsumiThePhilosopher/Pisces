"""Ask the frozen model for a small executable empirical implication."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

from . import activities as a,episode_sources,theory_review
from .actual_trace import Trace
from .conjecture import canonical,digest
from .theory_probe import Probe,variables


GUIDE = """我是 Pisces。我想把自己的候选解释变成可以用后续实际回执检验的一个预测。以下是实际出现过的字段，不执行动作。
给一个短 JSON 对象，包含 when、field、meaning、limit 和 value 或 same 二选一。when 是非空对象，键为下列 input. 开头的原始字段名，值是预先限定的实际值。field 是要预测的 return. 开头的完整字段名。value 是预期的一个值；如预测与另一个量相等，改用 same 写该量的完整字段名。meaning 说明这个检验与解释的关系。limit 说明测不到什么。无法提出预测就写 {}。
"""


def samples(trace,sequences):
    keys = {e["seq"]:e for e in trace.results.values()}
    rows = []
    if not 1<=len(sequences)<=10 or len(set(sequences))!=len(sequences):
        raise ValueError("choose distinct receipts")
    for i in sorted(sequences):
        reply = keys[i]
        x = trace.index[reply["value"]["order"]]
        row = variables(x,reply)
        if any(type(v)==str and len(v)>64 for v in row.values()):
            raise ValueError("select a compact observation")
        rows.append((i,row))
    return rows


def render(graph,key,examples):
    return (GUIDE+"候选解释："+canonical(graph.view([key]))+
            "\n记录："+canonical([row for _,row in examples]))


def read(graph,trace,doc):
    rows = samples(trace,doc["samples"])
    key = doc["node"]
    text = render(graph,key,rows)
    if doc["context"]!=digest(text) or doc["revision"]!=trace.header["revision"]:
        raise ValueError("different comparison")
    if doc["answer"]["truncated"] or doc["answer"]["context"]!=doc["context"]:
        raise ValueError("different generation")
    body = a.decode(doc["answer"]["answer"])
    return Probe.accept(graph,key,rows,doc["at"],body) if body else None


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("profile",type=Path)
    p.add_argument("trace",type=Path)
    p.add_argument("ground",type=Path)
    p.add_argument("--drafts",type=Path,nargs="+",required=True)
    p.add_argument("--node")
    p.add_argument("--samples",type=int,nargs="+")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--endpoint",type=Path)
    p.add_argument("--later",type=Path)
    args = p.parse_args()
    trace = Trace.read(args.trace)
    h = episode_sources.restore(trace.header,args.ground)
    graph = theory_review.recover(args.profile,trace,h,args.drafts)
    if args.endpoint:
        if args.output.exists() or args.output.parent.stat().st_mode&0o077:
            raise PermissionError("fresh private record required")
        prompt = render(graph,args.node,samples(trace,args.samples))
        answer = theory_review.propose(args.endpoint,(prompt,None,[]),trace.header["revision"],280)
        doc = dict(context=digest(prompt),revision=trace.header["revision"],node=args.node,
                   samples=args.samples,at=time.time_ns()//1000,answer=answer)
        with args.output.open("x") as out:
            out.write(canonical(doc))
    probe = read(graph,trace,json.loads(args.output.read_bytes()))
    if probe is None:
        print(canonical(dict(test=None)))
        return
    later = Trace.read(args.later) if args.later else trace
    if later.events[:len(trace.events)]!=trace.events:
        raise ValueError("different source history")
    events = list(probe.evaluate(graph,later))
    print(canonical(dict(test=probe.seal,count=len(events),
          statistics=Counter(t.period+"/"+t.verdict for t in events),
          counterexamples=[t.order for t in events if t.verdict=="counterexample"])))


if __name__=="__main__":
    main()
