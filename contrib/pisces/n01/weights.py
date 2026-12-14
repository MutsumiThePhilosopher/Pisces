"""Fetch pinned upstream checkpoints without allowing any remote Python."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from chapter_weights import verify, retrieve

REVISIONS = {"0.8B":("2fc06364715b967f1860aea9cf38778875588b17",1),
             "4B":("851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",2)}
COMMON = ("LICENSE","config.json","preprocessor_config.json","tokenizer_config.json",
          "tokenizer.json","chat_template.jinja","merges.txt","vocab.json","model.safetensors.index.json")


def listing(size, data, config_only=False):
    revision,n = REVISIONS[size]
    if (data["sha"]!=revision or data["id"]!="Qwen/Qwen3.5-"+size or
            data["cardData"]["license"]!="apache-2.0"):
        raise ValueError("metadata mismatch")
    index = {x["rfilename"]:x for x in data["siblings"]}
    weights = () if config_only else tuple(f"model.safetensors-{i:05d}-of-{n:05d}.safetensors"
                                            for i in range(1,n+1))
    for name in COMMON+weights:
        item = index[name]
        if name in weights and "lfs" not in item:
            raise ValueError("missing weight digest")
        alg,h = ("sha256",item["lfs"]["sha256"]) if "lfs" in item else ("sha1",item["blobId"])
        if len(bytes.fromhex(h)) != hashlib.new(alg).digest_size or item["size"]<=0:
            raise ValueError("bad digest or size")
        yield name,item["size"],alg,h


def fetch(size,folder,config_only=False):
    folder.mkdir(mode=0o700,exist_ok=True,parents=True)
    model,rev = "Qwen/Qwen3.5-"+size,REVISIONS[size][0]
    metadata = folder/"upstream.json"
    if not metadata.exists():
        retrieve(f"https://huggingface.co/api/models/{model}/revision/{rev}?blobs=true",metadata)
    items = list(listing(size,json.loads(metadata.read_bytes()),config_only))
    need = sum(length for name,length,_,_ in items if not (folder/name).exists())
    if need+(1<<30)>shutil.disk_usage(folder).free:
        raise ValueError("space insufficient")
    for name,n,alg,h in items:
        target = folder/name
        if target.exists():
            verify(target,n,alg,h)
        else:
            partial = folder/(name+".partial")
            retrieve(f"https://huggingface.co/{model}/resolve/{rev}/{name}",partial)
            verify(partial,n,alg,h)
            partial.replace(target)
        print(size,name,n,"verified",flush=True)


if __name__=="__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("size",choices=tuple(REVISIONS))
    parser.add_argument("folder",type=Path)
    parser.add_argument("--config-only",action="store_true")
    args = parser.parse_args()
    fetch(args.size,args.folder,args.config_only)
