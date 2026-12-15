"""One numeric working set. Consumed inside the ordinary frozen decoder.

The learned reader materialises conditional key/value vectors on the owner.
The worker applies the token-dependent residual at the same layer in replay,
local operation and remote operation. No access here to the journal or tools.
"""
from base64 import b64encode,b64decode
import math

import torch
from torch.nn import functional as F

from .conjecture import digest

VERSION = "conditional-read/1"
WIDTH = 2560
SEGMENTS = 4


def attend(hidden,keys,values):
    """Query a small bank in the decoder's coordinates, before its last MLP."""
    h = hidden.float()
    affinity = F.normalize(h,dim=-1) @ F.normalize(keys.float(),dim=-1).transpose(-1,-2)
    weights = (4.*affinity).softmax(-1)
    delta = weights @ values.float()
    rms = h.square().mean(-1,keepdim=True).sqrt().detach()
    return (h+delta*rms).to(hidden.dtype)


def code(x):
    return b64encode(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).decode("ascii")


def tensor(raw,shape,dtype):
    n = math.prod(shape)*torch.empty((),dtype=dtype).element_size()
    if type(raw)!=str or len(raw)!=4*((n+2)//3):
        raise ValueError("wrong latent block size")
    blob = b64decode(raw,validate=True)
    if len(blob)!=n:
        raise ValueError("truncated latent block")
    x = torch.frombuffer(bytearray(blob),dtype=dtype).view(shape)
    if not x.isfinite().all():
        raise ValueError("non-finite latent input")
    return x


def packet(keys,values,release,origin):
    if keys.shape!=values.shape or keys.ndim!=2 or keys.size(1)!=WIDTH or not 1<=len(keys)<=8:
        raise ValueError("invalid conditional adapter geometry")
    obj = dict(format=VERSION,version=release,origin=origin,n=len(keys),
               memory=code(torch.stack((keys,values)).bfloat16()))
    return dict(obj,seal=digest(obj))


def verify(obj):
    unsigned = {k:v for k,v in obj.items() if k!="seal"}
    if (set(unsigned)!={"format","version","origin","n","memory"} or
            unsigned["format"]!=VERSION or type(obj["n"])!=int or not 1<=obj["n"]<=8
            or obj.get("seal")!=digest(unsigned)):
        raise ValueError("corrupt neural read")
    keys,values = tensor(obj["memory"],(2,obj["n"],WIDTH),torch.bfloat16)
    if values.abs().max()>.25 or keys.float().norm(dim=-1).min()==0:
        raise ValueError("adapter outside calibrated domain")
    return keys,values


def encode_write(x):
    # Per-cell symmetric quantisation keeps a complete 5 x 2560 turn small
    # enough to return over the existing bounded channel.
    if x.shape!=(SEGMENTS+1,WIDTH) or not bool(x.isfinite().all()):
        raise ValueError("invalid semantic activation")
    scale = x.float().abs().amax(dim=-1,keepdim=True).clamp_min(1.e-8)/127.
    q = (x.float()/scale).round().clamp(-127,127).to(torch.int8)
    return dict(scales=code(scale),content=code(q))


def decode_write(w):
    scales = tensor(w["scales"],(SEGMENTS+1,1),torch.float32)
    quant = tensor(w["content"],(SEGMENTS+1,WIDTH),torch.int8)
    if not bool(((scales>0)&(scales<1.e5)).all()):
        raise ValueError("unusable semantic scale")
    return quant.float()*scales


def run(worker,request):
    """Scope a state read to one ordinary plan. Nothing here advances state."""
    memory = request.get("neural")
    if not memory:
        return worker.plan(request)
    model = worker.vision.model
    language = model.model.language_model
    keys,values = [v[None].to(model.device).float() for v in verify(memory)]
    summary = []
    tokens = []
    changed = []
    def adapt(_,args):
        raw = args[0]
        result = attend(raw,keys,values)
        delta = (result[:,-1].float()-raw[:,-1].float())
        changed.append(torch.stack((delta.square().mean(),(delta!=0).float().mean())))
        return (result,)
    def capture(_,args,out):
        if not summary:
            summary.append(out.size(1))
        else:
            tokens.append(out[0].detach().clone())
    pre = language.layers[-1].post_attention_layernorm.register_forward_pre_hook(adapt)
    post = language.norm.register_forward_hook(capture)
    try:
        reply = worker.plan(request)
    finally:
        pre.remove()
        post.remove()
    if not summary or reply["tokens"]!=[summary[0],len(changed)] or len(tokens)+1!=len(changed):
        raise ValueError("missing generation steps")
    strength,fraction = torch.stack(changed).mean(0).tolist()
    body = dict(format=VERSION,version=memory["version"],read=memory["seal"],
                prompt=reply["context"],answer=digest(reply["answer"]),
                steps=len(changed),rms=math.sqrt(strength),fraction=fraction)
    # The hook observes emitted tokens except the final stop token.
    # Keep the full cost but pool only positions in the final answer.
    offset = reply.get("answer_start",0)
    if type(offset)!=int or not 0<=offset<=len(changed):
        raise ValueError("bad answer span")
    if offset<len(tokens) and not reply["truncated"]:
        emitted = torch.cat(tokens[offset:]).float()
        if len(emitted)!=len(tokens)-offset:
            raise ValueError("unexpected decoding mode")
        pooled = torch.cat((F.adaptive_avg_pool1d(emitted.T,SEGMENTS).T,emitted[-1:]))
        body["write"] = encode_write(pooled)
    reply["neural"] = dict(body,seal=digest(body))
    return reply


def returned(obj,read,reply):
    if (obj.get("format")!=VERSION or obj.get("version")!=read["version"]
            or obj.get("read")!=read["seal"] or obj.get("prompt")!=reply["context"]
            or obj.get("answer")!=digest(reply["answer"]) or obj.get("steps")!=reply["tokens"][1]
            or obj.get("seal")!=digest({k:v for k,v in obj.items() if k!="seal"})):
        raise ValueError("unbound semantic response")
    return decode_write(obj["write"]) if obj.get("write") else None
