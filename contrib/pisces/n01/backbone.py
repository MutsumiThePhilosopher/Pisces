"""Load an offline, frozen Qwen3.5 model. No credentials, API client or live input."""
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

import torch

from .weights import REVISIONS, listing


def file_id(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path, device="cpu", threads=3):
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration, __version__
    root = Path(path).resolve(strict=True)
    meta = json.loads((root/"upstream.json").read_bytes())
    size = meta["id"].split("-")[-1]
    from chapter_weights import verify
    # For speed, large hashes were verified on download. Check small files
    # again and require the exact registered sizes for the local tensors.
    assets = {}
    for name,length,alg,h in listing(size,meta):
        record = root/name
        if not record.is_file() or record.stat().st_size!=length or record.resolve().parent!=root:
            raise ValueError("missing or changed artifact: "+name)
        if not name.endswith(".safetensors"):
            verify(record,length,alg,h)
        else:
            assets[name] = h
    torch.set_num_threads(threads)
    start = time.perf_counter()
    opts = dict(local_files_only=True,trust_remote_code=False)
    processor = AutoProcessor.from_pretrained(str(root),**opts)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(root),dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True)
    model = model.requires_grad_(False).eval().to(device)
    cfg = model.config.text_config
    record = dict(model=meta["id"],revision=REVISIONS[size][0],expected_sha256=assets,
                  processor=type(processor).__name__,backbone=type(model).__name__,
                  dtype=str(model.dtype),device=device,threads=threads,torch=str(torch.__version__),
                  transformers=__version__,python=sys.version.split()[0],model_parameters=sum(p.numel() for p in model.parameters()),
                  trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  width=cfg.hidden_size,depth=len(cfg.layer_types),linear=cfg.layer_types.count("linear_attention"),
                  attention=cfg.layer_types.count("full_attention"),vision_depth=model.config.vision_config.depth,
                  load_s=round(time.perf_counter()-start,4))
    return processor,model,record


def resources():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    # ru_maxrss is KiB on Linux. CPU sensor energy isn't available here.
    return dict(max_process_rss_kib=usage.ru_maxrss,process_cpu_s=round(usage.ru_utime+usage.ru_stime,3),
                power_watts=None)


def prompt(processor, text, image=None):
    content = ([] if image is None else [{"type":"image","image":image}])+[{"type":"text","text":text}]
    return processor.apply_chat_template(
        [{"role":"user","content":content}],add_generation_prompt=True,tokenize=True,
        enable_thinking=False,return_dict=True,return_tensors="pt")


def choice_ids(tokenizer, letters=("A","B")):
    ids = [tokenizer.encode(x,add_special_tokens=False) for x in letters]
    if any(len(x)!=1 for x in ids) or len(set(i[0] for i in ids))!=len(letters):
        raise ValueError("requires unique single-token choices")
    return [i[0] for i in ids]


def reset(model):
    # The multimodal wrapper keeps a position correction separate from KV.
    model.model.rope_deltas = None
    for layer in model.model.language_model.layers:
        if hasattr(layer,"past_key_value") and layer.past_key_value is not None:
            raise RuntimeError("unexpected persistent per-layer cache")
