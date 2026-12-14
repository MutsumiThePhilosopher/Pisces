"""Offline practice on separate public audiobooks. Labels come from co-occurrence.

No named chapter or official test question is used as a feature or stored
in the model. Source: LibriSpeech ASR corpus, © 2014 Vassil Panayotov,
https://www.openslr.org/12/ (CC BY 4.0). Read bounded regular files only.
"""
import argparse
import hashlib
import json
from pathlib import Path
from random import Random
import re
import sys
import tarfile
import time

import torch
from safetensors.torch import save_file

from chapter_source import SPEC, ARCHIVE_HASH
from . import hearing
from .backbone import resources
from .hearing import FrozenEar, digest, phrases


EXTRA = ("5639-40744","7729-102255","3729-6852","2830-3980","1320-122617","8224-274381")
EXCLUDE = frozenset((*SPEC["development"],*SPEC["holdout"],*EXTRA))


def streams(filename):
    if digest(filename)!=ARCHIVE_HASH:
        raise ValueError("unexpected archive")
    meta,body = {},{}
    with tarfile.open(filename,"r|gz") as src:
        for entry in src:
            if not entry.isfile():
                continue
            if entry.name=="LibriSpeech/CHAPTERS.TXT":
                for line in src.extractfile(entry).read().decode().splitlines():
                    if line.startswith(";") or "test-clean" not in line:
                        continue
                    x = [c.strip() for c in line.split("|")]
                    meta[x[1]+"-"+x[0]] = (x[1],x[5],x[7])
                continue
            found = re.fullmatch(r"LibriSpeech/test-clean/(\d+)/(\d+)/\1-\2\.trans\.txt",entry.name)
            if not found:
                continue
            key = "-".join(found.groups())
            if key in body or not 0<entry.size<=1_000_000:
                raise ValueError("unexpected duplicate or length")
            # Only anonymous equality hashes are used from the excluded
            # material. None of those words reaches the training encoder.
            blob = src.extractfile(entry).read()
            body[key] = (hashlib.sha256(blob).hexdigest(),b"" if key in EXCLUDE else blob)
    if set(body)!=set(meta) or not EXCLUDE<=set(body):
        raise ValueError("incomplete corpus")
    denied = [set(values) for values in zip(*(meta[k] for k in EXCLUDE))]
    held = {body[k][0] for k in EXCLUDE}
    for k in sorted(body):
        if any(field in denied[j] for j,field in enumerate(meta[k])):
            continue
        if body[k][0] in held:
            raise ValueError("identical document")
        rows = body[k][1].decode().splitlines()
        for i,s in enumerate(rows):
            if s.split()[0]!=f"{k}-{i:04}":
                raise ValueError("disordered recording")
        yield meta[k],body[k][0]," ".join(t for s in rows for t in s.split()[1:])


def fragments(tokens,rng):
    """Two disjoint contiguous cues for a wider context. No test labels."""
    if len(tokens)<16:
        raise ValueError("short segment")
    left = rng.randrange(5,9)
    right = rng.randrange(4,8)
    a,b = sorted(rng.sample(range(len(tokens)-left-right+2),2))
    pair = (tokens[a:a+left],tokens[b-1+left:b-1+left+right])
    return (" ".join(tokens),*(" ".join(part) for part in rng.sample(pair,2)))


def extract(args):
    if args.output.exists():
        raise FileExistsError("preserve material")
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(2209)
    rng = Random(45143)
    ear = FrozenEar(args.semantic,args.table,args.tokenizer)
    counts,ids,readers,books = [],[],set(),set()
    vectors = []
    for meta,ident,text in streams(args.archive):
        readers.add(meta[0])
        books.add(meta[1])
        parts = [fragments(t,rng) for t in phrases(text) if len(t)>=16]
        if len(parts)<4:
            continue
        ids.append(ident)
        counts.append(len(parts))
        for start_id in range(0,len(parts),16):
            lines = [s for piece in parts[start_id:start_id+16] for s in piece]
            vectors.append(ear.encode(lines).reshape(-1,3,hearing.FEATURES))
        if len(ids)%10==0:
            print("practice",len(ids),sum(counts),round(time.monotonic()-start,2),file=sys.stderr,flush=True)
    z = torch.cat(vectors)
    if not torch.isfinite(z).all() or not len(z)==sum(counts):
        raise ValueError("bad training features")
    meta = dict(archive=ARCHIVE_HASH,source=digest(__file__),encoder=digest(hearing.__file__),
                weights=ear.manifest,partition=hashlib.sha256(" ".join(ids).encode()).hexdigest(),
                excluded=len(EXCLUDE),speakers=len(readers),books=len(books),chapters=len(counts),clips=len(z))
    save_file({"sections":torch.tensor(counts),"x":z},args.output,metadata={"exercise":json.dumps(meta)})
    return dict(**meta,output=digest(args.output),resources=resources(),elapsed=time.monotonic()-start)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for field in ("archive","semantic","table","tokenizer","output"):
        p.add_argument(field,type=Path)
    print(json.dumps(extract(p.parse_args()),indent=2))
