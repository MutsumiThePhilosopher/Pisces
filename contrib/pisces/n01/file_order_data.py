"""Training and dev only. Current cues carry code points, never Scene attributes."""
import argparse
import json
from pathlib import Path
from random import Random
import time

from safetensors import safe_open
from safetensors.torch import load_file,save_file
import torch

from . import file_order,file_scene
from .backbone import file_id,resources
from .file_cell import Choice
from .semantic import fingerprint


def glyphs(lines):
    if not lines or any(type(s)!=str or len(s)>160 or not s or "\0" in s for s in lines):
        raise ValueError("one visible string per current item")
    return torch.nn.utils.rnn.pad_sequence([torch.tensor([ord(c) for c in s]) for s in lines],batch_first=True)


def texts(rows):
    if rows.ndim!=2 or rows.size(1)>160 or rows.dtype!=torch.long:
        raise ValueError("bad text")
    if (rows[:,0]<=0).any() or (rows>1114111).any() or (rows<0).any() or ((rows[:,1:]>0)&(rows[:,:-1]==0)).any():
        raise ValueError("only right padding")
    return tuple("".join(chr(i) for i in row if i) for row in rows.tolist())


def cases(split):
    if split=="fit":
        rng = Random(43891)
        random = [file_order.sample(rng,"fit") for _ in range(4096)]
        varied = [x for _,pair in file_order.pairs("fit",66809,2048) for x in pair]
        mixed = random+varied
        rng.shuffle(mixed)
        return mixed,()
    if split=="dev":
        pairs = list(file_order.pairs("dev",34177,120))
        return [x for _,pair in pairs for x in pair],tuple(k for k,_ in pairs)
    raise ValueError("no test in training environment")


def version():
    return dict(source=file_id(__file__),design=file_id(file_order.__file__),cabinet=file_id(file_scene.__file__))


def record(rows):
    visible,language,outcome,selection = [],[],[],[]
    for case in rows:
        current,truth,_ = file_order.trial(case)
        visible.append(current)
        language.append(truth.language)
        outcome.append(truth.paths)
        selection.append(truth.action)
    labels = Choice(torch.tensor(language),torch.tensor(outcome,dtype=torch.float32),torch.tensor(selection))
    return visible,labels


def generate(path,split):
    if path.exists():
        raise FileExistsError("keep earlier recording")
    started = time.perf_counter()
    rows,pairs = cases(split)
    visible,truth = record(rows)
    coded = {str(i):glyphs(lines) for i,lines in enumerate(zip(*visible,strict=True))}
    config = dict(**version(),split=split,examples=len(rows),unique=len(set(visible)),
                  pairs=len(pairs),digest=fingerprint(visible),lengths=[v.size(1) for v in coded.values()],
                  glyphs=len(set("".join("".join(row) for row in visible))))
    save_file(dict(**coded,**truth._asdict()),str(path),metadata={"config":json.dumps(config)})
    return dict(config=config,file=file_id(path),elapsed=time.perf_counter()-started,resources=resources())


def read(path,split):
    rows,kinds = cases(split)
    with safe_open(path,framework="pt") as f:
        config = json.loads(f.metadata()["config"])
    if (config["split"]!=split or config["examples"]!=len(rows) or
            any(config[k]!=v for k,v in version().items())):
        raise ValueError("case split or version mismatch")
    items = load_file(str(path))
    observed = tuple(items[str(i)] for i in range(3))
    fields = list(zip(*(texts(x) for x in observed),strict=True))
    if fingerprint(fields)!=config["digest"] or any(r.visible()!=text for r,text in zip(rows,fields,strict=True)):
        raise ValueError("recorded inputs differ")
    y = Choice(*(items[k] for k in Choice._fields))
    if any(len(v)!=len(rows) for v in y):
        raise ValueError("bad outcome count")
    return observed,y,kinds


if __name__=="__main__":
    torch.set_num_threads(1)
    cli = argparse.ArgumentParser()
    cli.add_argument("output",type=Path)
    cli.add_argument("--split",choices=("fit","dev"),required=True)
    args = cli.parse_args()
    print(json.dumps(generate(args.output,args.split),indent=2,allow_nan=False))
