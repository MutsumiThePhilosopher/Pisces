"""A frozen reader can be consulted on demand or replayed from content-bound probabilities.

The cache has no gold labels, event identifiers, actuator choices, or links to
subsequent evidence. It cannot answer anything outside the recorded text.
"""
import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import sys

from . import backbone,reference


class Live:
    def __init__(self,path,threads=2,device="cpu"):
        self.processor,self.model,self.spec = backbone.load(path,device=device,threads=threads)
        self.revision = self.spec["revision"]+"-"+backbone.file_id(reference.__file__)

    @lru_cache(maxsize=128)
    def __call__(self,query):
        result = reference.interpret(self.processor,self.model,[query],1)
        return tuple(result["responses"][0]["scores"])


@dataclass(frozen=True)
class Cached:
    revision: str
    rows: dict

    def __call__(self,query):
        saved = self.rows.get(query.key())
        if saved is None:
            raise ValueError("no teacher result for this exact input")
        return tuple(saved["scores"])


def load(path):
    if path.stat().st_size>4*1024*1024:
        raise ValueError("unexpected table")
    source = json.loads(path.read_bytes())
    if (source["reader"]!=backbone.file_id(reference.__file__)
            or len(source["rows"])!=source["count"] or not 1<=source["count"]<=4096):
        raise ValueError("unknown prompt or cache")
    return Cached(source["revision"]+"-"+backbone.file_id(path),source["rows"])


def compute(args):
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError("existing readings")
    questions = []
    for data in json.loads(args.questions.read_bytes()):
        if set(data)!={"candidates","report","question"}:
            raise ValueError("text and options only")
        questions.append(reference.Query(tuple(data["candidates"]),data["report"],data["question"]))
    if not 1<=len(questions)<=4096 or len(set(questions))!=len(questions):
        raise ValueError("bounded unique requests required")
    teacher = Live(args.model,args.threads,args.device)
    def progress(n,items,seconds):
        print(n,items,seconds,file=sys.stderr,flush=True)
    output = reference.interpret(teacher.processor,teacher.model,questions,args.batch,progress)
    rows = {q.key():v for q,v in zip(questions,output.pop("responses"))}
    saved = dict(revision=teacher.spec["revision"],reader=backbone.file_id(reference.__file__),
                 rows=rows,count=len(rows))
    with args.out.open("x") as f:
        json.dump(saved,f,allow_nan=False,sort_keys=True)
    recorded = load(args.out)
    if any(tuple(rows[q.key()]["scores"])!=recorded(q) for q in questions):
        raise ValueError("cache did not round trip")
    return dict(output,cache=backbone.file_id(args.out),input=backbone.file_id(args.questions),
                revision=recorded.revision,model=teacher.spec["model"],reader=saved["reader"],
                count=len(rows),outside=sum(x["outside"] for x in rows.values()),
                mean_mass=sum(x["mass"] for x in rows.values())/len(rows),process=backbone.resources())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("questions",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--threads",type=int,default=3)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--batch",type=int,default=8)
    print(json.dumps(compute(parser.parse_args()),indent=2,allow_nan=False))
