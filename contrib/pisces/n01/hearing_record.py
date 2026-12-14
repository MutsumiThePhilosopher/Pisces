"""Offline referee for separate read-only, network-free listening and query jobs."""
import argparse
import base64
import json
from pathlib import Path
import subprocess
import sys
import time

from chapter_blind import BASE,feed,worker
from chapter_memory import BYTES,unpack
from chapter_questions import prepare
from chapter_source import SPEC,ARCHIVE_HASH
from .hearing import digest
from .hearing_corpus import EXTRA
from . import hearing_worker


def command(root,params,table,tokenizer,mode):
    if mode not in ("questions","audio","reference"):
        raise ValueError("unknown role")
    parts = worker(root,"chapter_listener",mode)
    cmd = parts[:parts.index("--")]
    if mode!="audio":
        i = cmd.index("/worker/chapter_listener.py")
        del cmd[i-2:i+1]
    for component in ("__init__","hearing","hearing_cell","hearing_worker"):
        source = BASE/"n01"/(component+".py")
        cmd.extend(["--ro-bind",source,"/worker/n01/"+source.name])
    for name,path in [("words",table),("params",params),("tokenizer",tokenizer)]:
        if path.is_symlink() or not path.is_file():
            raise ValueError("missing frozen asset")
        cmd.extend(["--ro-bind",path.resolve(),"/static/"+name])
    return cmd+["--","/venv/bin/python","-I","-B","-c",
                "import sys;sys.path.insert(0,'/worker');from n01.hearing_worker import main;main(sys.argv[1])",mode]


def inspect(record,mode,expected,params,prior):
    if (record["interfaces"]!=["lo"] or record["visible"] or record["variant"]!=mode
            or record["budget"]!=BYTES or record["params"]!=params):
        raise ValueError("invalid role or state contract")
    if mode=="questions":
        if len(record["queries"])!=12 or "states" in record:
            raise ValueError("query shape or content")
        return
    if "queries" in record or set(record["states"])!=set((*hearing_worker.MODES,"recent")):
        raise ValueError("unregistered feature path")
    for wire in record["states"].values():
        unpack(base64.b64decode(wire,validate=True))
    if mode=="audio" and record["frames"]!=expected["frames"]:
        raise ValueError("incomplete passage")
    if prior is not None:
        older = json.loads(prior.read_bytes())
        if (record["states"]["original"]!=older["states"]["adaptive"] or
                record["words"]!=older["words"] or record["windows"]!=older["windows"]):
            raise ValueError("prior encoder did not reproduce exactly")


def collect(args):
    start = time.monotonic()
    extra = json.loads(args.manifest.read_bytes())
    if extra["original"]!=ARCHIVE_HASH or set(extra["chapters"])!=set(EXTRA):
        raise ValueError("invalid extra partition")
    known = json.loads((BASE/"evidence/chapter-sources.json").read_bytes())["chapters"]
    params = digest(args.params)
    args.out.mkdir(exist_ok=True,mode=0o700)
    if args.out.is_symlink():
        raise ValueError("invalid output")
    records = []
    for split in args.split:
        is_new = split=="new"
        keys = list(EXTRA) if is_new else SPEC[split]
        source = args.extra if is_new else args.root/"chapters"
        before = args.root/("development-v1" if split=="development" else "holdout-v1")
        known_books = extra["chapters"] if is_new else known
        for j,key in enumerate(keys):
            for mode in args.mode:
                expected = known_books[key]
                prior = None if is_new or mode=="questions" else before/(key+"-"+mode+".json")
                dst = args.out/(key+"-"+mode+".json")
                if dst.is_symlink():
                    raise ValueError("no linked files")
                prompt = None
                if mode=="questions":
                    book = args.exam if is_new else BASE/("chapter_practice.json" if split=="development"
                                                        else "chapter_examination.json")
                    if book is None:
                        raise ValueError("the fresh questions are not ready")
                    prompts,_ = prepare(json.loads(book.read_bytes())[key],66371+j)
                    prompt = json.dumps(prompts,ensure_ascii=False,separators=(",",":")).encode()
                if dst.exists():
                    row = json.loads(dst.read_bytes())
                    if (row["record"]!=digest(__file__) or row["worker"]!=digest(hearing_worker.__file__)
                            or (prompt is not None and row["catalog"]!=digest(book))):
                        raise ValueError("stale capture")
                    inspect(row,mode,expected,params,prior)
                else:
                    commandline = command(args.root,args.params,args.table,args.tokenizer,mode)
                    with subprocess.Popen(commandline,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
                        try:
                            if prompt is None:
                                feed(proc,source/key,mode,expected)
                                proc.stdin.close()
                                proc.stdin = None
                            output,_ = proc.communicate(input=prompt,timeout=360)
                            if proc.returncode:
                                raise ValueError("separate role failed")
                        finally:
                            if proc.poll() is None:
                                proc.kill()
                    row = json.loads(output)
                    inspect(row,mode,expected,params,prior)
                    row["worker"] = digest(hearing_worker.__file__)
                    row["record"] = digest(__file__)
                    if prompt is not None:
                        row["catalog"] = digest(book)
                    with dst.open("x") as f:
                        json.dump(row,f,separators=(",",":"),allow_nan=False)
                records.append(dict(split=split,book=j,mode=mode,verified=prior is not None,
                                    sha256=digest(dst),seconds=row["wall_s"],setup=row["setup_s"],
                                    peak=row["peak"],frames=row.get("frames"),words=row.get("words")))
                print(split,j,mode,row.get("words"),round(row["wall_s"],2),
                      round(time.monotonic()-start,2),file=sys.stderr,flush=True)
    return dict(program=digest(__file__),worker=digest(hearing_worker.__file__),weights=params,
                elapsed=time.monotonic()-start,items=records)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for k in ("root","params","table","tokenizer","manifest","extra","out"):
        cli.add_argument(k,type=Path)
    cli.add_argument("--exam",type=Path)
    cli.add_argument("--split",nargs="+",choices=["development","holdout","new"],required=True)
    cli.add_argument("--mode",nargs="+",choices=["audio","reference","questions"],required=True)
    print(json.dumps(collect(cli.parse_args()),indent=2,allow_nan=False))
