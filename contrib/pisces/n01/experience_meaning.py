"""Learn what evidence becomes available from real, temporally bound encounters.

The target is a frozen multimodal decoder's response to *the observation*,
not an agent's guess or its generated caption. It measures alignment to
that semantic space. It cannot certify an action, inferred name or goal.
"""
import argparse
import base64
from contextlib import closing
from threading import Event
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import time

import torch
from safetensors.torch import load_file,save

from . import activities as a,backbone,neural_view,visual_memory as vm
from .conjecture import canonical,digest
from .trajectory import materialize


VERSION = "observed-meaning/1"
QUERY = ("仅根据当前画面，说明主要对象、对象之间的关系、正在发生的事和可见的操作机会。"
         "尚不能确定的事保持未知。")
STAGE = "language_model.norm/pre-answer"
TARGET = digest([VERSION,QUERY,STAGE])


def projections(db,through):
    # No classifications or event templates. The immutable result points
    # to the exact field with the same sampling used by ordinary inference.
    sql = """SELECT seq,body FROM audit WHERE kind='neural' AND seq<=?
             AND json_extract(body,'$.exhibit.source')=? ORDER BY seq"""
    for seq,raw in db.execute(sql,(through,a.REPORT)):
        event = json.loads(raw)
        operation,r = json.loads(materialize(db,event["payload"]))
        if operation!="intake" or r["speaker"]!=a.REPORT:
            raise ValueError("mismatched receipt")
        x = json.loads(r["content"])
        if (x.get("status")!="confirmed" or not x.get("actual_end") or
                not x.get("picture") or not x["result"].get("current_at_capture")):
            continue
        image = vm.retrieve(db,x["picture"])
        view = vm.encoding(image,r["uid"],"observed")
        yield dict(uid=r["uid"],seq=seq,payload=event["payload"],view=view["view"],
                   captured=x["result"]["observed"],shape=view["shape"]),view


def scene_view(packet,uid,x,cache=None):
    from PIL import Image
    from . import sensory
    if (packet["acquired"]!=x["captured"] or packet["canvas"]["sha256"]!=x["pixels"]
            or packet["camera"]["frame"]!=x["frame"] or packet["shape"]!=x["native"]):
        raise ValueError("scene ordinal mismatch")
    old = cache.get(x["pixels"]) if cache is not None else None
    if old is None:
        im = Image.frombytes("RGB",tuple(packet["shape"]),sensory.native_field(packet))
        old = vm.encoding(im,uid,"observed")
        if cache is not None:
            cache[x["pixels"]] = old
    return dict(old,source=uid)


def from_log(log,uid):
    from . import sensory
    x = log.read(uid)
    if x.get("view")=="scene":
        packet = sensory.locate(log,sensory.root_key(x["capture_source"],x["sample"]))
        return scene_view(packet,uid,x)
    if (x.get("status")=="confirmed" and x.get("actual_end") and x.get("picture")
            and x.get("result",{}).get("current_at_capture")):
        return vm.encoding(vm.retrieve(log.db,x["picture"]),uid,"observed")
    raise ValueError("not a confirmed visual sample")


def scenes(db,through,only=None):
    """Full-field AV01 samples, available for a pre-action baseline or passive target."""
    from . import sensory,av_state
    packets = {uid:key for uid,key in db.execute(
        """SELECT json_extract(body,'$.uid'),json_extract(body,'$.blob') FROM audit
           WHERE kind='sensory' AND seq<=? AND json_extract(body,'$.blob') IS NOT NULL""",(through,))}
    reduced = {}
    for seq,payload in db.execute("""SELECT seq,json_extract(body,'$.payload') FROM audit
            WHERE kind='neural' AND seq<=? AND json_extract(body,'$.exhibit.source')=?
            AND json_extract(body,'$.exhibit.percept')='vision' ORDER BY seq""",(through,av_state.DERIVED)):
        op,r = json.loads(materialize(db,payload))
        x = json.loads(r["content"])
        if op!="intake" or r["speaker"]!=av_state.DERIVED or x["view"]!="scene":
            continue
        if only is not None and r["uid"] not in only:
            continue
        key = sensory.root_key(x["capture_source"],x["sample"])
        packet = sensory.packet_at(db,packets[key])
        view = scene_view(packet,r["uid"],x,reduced)
        yield dict(uid=r["uid"],seq=seq,payload=payload,view=view["view"],
                   captured=x["captured"],shape=view["shape"]),view


def versioned(metadata):
    return digest([metadata["revision"],TARGET,metadata["view"]])


@torch.inference_mode()
def evidence(vision,view):
    """Use the existing Qwen vision projector and language prefill. No generation."""
    from PIL import Image
    raw = base64.b64decode(view["rgb"],validate=True)
    if sha256(raw).hexdigest()!=view["view"]:
        raise ValueError("altered image")
    image = Image.frombytes("RGB",tuple(view["shape"]),raw)
    items = vision.encode([(view["key"],view["view"])],[image])
    return prefill(vision,items)


@torch.inference_mode()
def prefill(vision,items):
    if len(items)!=1:
        raise ValueError("one witnessed view required")
    feed = vision.expand(items,QUERY)
    model = vision.model
    ids = feed.pop("input_ids")
    pos,delta = model.model.get_rope_index(ids,image_grid_thw=feed["image_grid_thw"],
                     attention_mask=feed["attention_mask"],mm_token_type_ids=feed["mm_token_type_ids"])
    model.model.rope_deltas = delta
    feed["position_ids"] = pos
    output = []
    def capture(_,args,value):
        output.append(value[0,-1].detach().clone())
    hook = model.model.language_model.norm.register_forward_hook(capture)
    try:
        model(**feed,use_cache=False,return_dict=True,logits_to_keep=1)
    finally:
        hook.remove()
        backbone.reset(model)
    vector, = output
    if vector.shape!=(2560,) or not torch.isfinite(vector).all() or not vector.any():
        raise ValueError("incomplete semantic observation")
    return vector.to(torch.bfloat16),int(ids.shape[1])


def request(revision,view):
    return dict(op="meaning",revision=revision,prompt=QUERY,limit=32,
                read=[dict(desc={"key":view["key"]})])


def observed(value,view):
    from . import daily_adapter
    if (value["context"]!=digest(QUERY) or value["target"]!=TARGET
            or value["pixels"]!=[view["view"]] or value["tokens"][1]!=0):
        raise ValueError("mismatched observation")
    vector = daily_adapter.tensor(value["meaning"],(2560,),torch.bfloat16)
    if not vector.any():
        raise ValueError("empty observation")
    return vector


def accelerated(endpoint,revision,view,halt):
    from . import accelerator
    job = request(revision,view)
    result = accelerator.exchange(endpoint,job,[view],halt)
    if result.get("error"):
        raise OSError("semantic prefill unavailable")
    value = result["value"]
    return observed(value,view),int(value["tokens"][0])


def cache(root,assets,directory,through,threads,endpoint=None,source=projections):
    directory.mkdir(mode=0o700,exist_ok=True)
    if directory.is_symlink() or directory.stat().st_mode&0o077:
        raise PermissionError("private features required")
    model,halt = None,Event()
    revision = json.loads((root/"neural.json").read_bytes())["backbone"]
    uri = (root/"control.sqlite3").resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        db.execute("BEGIN")
        data = list(source(db,through))
    start = time.monotonic()
    print(canonical(dict(source=source.__name__,count=len(data),unique=len({m["view"] for m,v in data}))),flush=True)
    for i,(meta,view) in enumerate(data):
        meta = dict(meta,revision=revision,target=TARGET,device='cuda' if endpoint else 'cpu')
        path = directory/(versioned(meta)+".safetensors")
        if path.exists():
            verified(path,meta)
            continue
        if endpoint is None and model is None:
            processor,model,record = backbone.load(assets,threads=threads)
            if record["revision"]!=revision:
                raise ValueError("different teacher")
            vision = neural_view.Vision(processor,model,revision)
        then = time.monotonic()
        if endpoint:
            y,n = accelerated(endpoint,revision,view,halt)
        else:
            y,n = evidence(vision,view)
        store(path,meta,y)
        print(canonical(dict(index=i,receipt=meta["seq"],tokens=n,seconds=round(time.monotonic()-then,4),
                             total=round(time.monotonic()-start,3))),flush=True)


def store(path,meta,y):
    # Crash-safe, no replacement of previously recorded targets.
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(save(dict(target=y.detach().contiguous().cpu(),
                            meta=torch.tensor(list(canonical(meta).encode()),dtype=torch.uint8))))
        tmp.flush()
        try:
            os.link(tmp.name,path)
        except FileExistsError:
            verified(path,meta)


def verified(path,want):
    if path.is_symlink() or path.stat().st_mode&0o077:
        raise PermissionError("private contents required")
    data = load_file(str(path))
    m = json.loads(data["meta"].numpy().tobytes())
    out = data["target"]
    if (m["target"]!=TARGET or versioned(m)!=versioned(want) or m["shape"]!=want["shape"]
            or ("device" in want and m.get("device","cpu")!=want["device"])
            or out.shape!=(2560,) or not torch.isfinite(out).all() or not out.any()):
        raise ValueError("wrong semantic encoding")
    return out.float()


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("profile",type=Path)
    ap.add_argument("assets",type=Path)
    ap.add_argument("directory",type=Path)
    ap.add_argument("through",type=int)
    ap.add_argument("--threads",type=int,default=2)
    ap.add_argument('--endpoint',type=Path)
    ap.add_argument("--scenes",action="store_true")
    args = ap.parse_args()
    cache(args.profile,args.assets,args.directory,args.through,args.threads,args.endpoint,
          scenes if args.scenes else projections)


if __name__=="__main__":
    main()
