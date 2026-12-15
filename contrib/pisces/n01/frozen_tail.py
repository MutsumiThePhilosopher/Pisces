"""Frozen Qwen3.5 suffix for differentiable replay of recorded activations.

Only the suffix has to be resident during consolidation. The trainable link
is inserted before the last post-attention RMS norm. Gradients go through
Qwen's actual gating, down projection, output norm and tied vocabulary.
"""
import json
from pathlib import Path

from safetensors import safe_open
import torch
from torch import nn
import torch.nn.functional as F

from .weights import listing,REVISIONS


class Tail(nn.Module):
    def __init__(self,pre,gate,up,down,final,head,eps):
        super().__init__()
        self.eps = eps
        for k,x in (("pre",pre),("gate",gate),("up",up),("down",down),
                    ("final",final),("head",head)):
            self.register_buffer(k,x.detach(),persistent=False)

    @classmethod
    def from_model(cls,model):
        language = model.model.language_model
        last = language.layers[-1]
        mlp = last.mlp
        return cls(last.post_attention_layernorm.weight,mlp.gate_proj.weight,
                   mlp.up_proj.weight,mlp.down_proj.weight,language.norm.weight,
                   model.lm_head.weight,language.norm.eps)

    @classmethod
    def load(cls,root,revision):
        path = Path(root).resolve(strict=True)
        meta = json.loads((path/"upstream.json").read_bytes())
        size = meta["id"].split("-")[-1]
        if REVISIONS[size][0]!=revision:
            raise ValueError("different frozen backbone")
        from chapter_weights import verify
        files = {}
        for k,n,alg,h in listing(size,meta):
            target = path/k
            if target.resolve().parent!=path or not target.is_file() or target.stat().st_size!=n:
                raise ValueError("different frozen assets")
            if not k.endswith(".safetensors"):
                verify(target,n,alg,h)
            else:
                files[k] = target
        cfg = json.loads((path/"config.json").read_bytes())["text_config"]
        if cfg["hidden_act"]!="silu" or not cfg["tie_word_embeddings"]:
            raise ValueError("requires Qwen3.5 with a tied vocabulary")
        index = json.loads((path/"model.safetensors.index.json").read_bytes())["weight_map"]
        layer = "layers."+str(cfg["num_hidden_layers"]-1)+"."
        def weight(key):
            parameter = "model.language_model."+key+".weight"
            with safe_open(files[index[parameter]],framework="pt") as f:
                return f.get_tensor(parameter)
        return cls(weight(layer+"post_attention_layernorm"),weight(layer+"mlp.gate_proj"),
                   weight(layer+"mlp.up_proj"),weight(layer+"mlp.down_proj"),
                   weight("norm"),weight("embed_tokens"),cfg["rms_norm_eps"])

    def norm(self,x,w):
        v = x.float()
        return (v*torch.rsqrt(v.square().mean(-1,keepdim=True)+self.eps)*(1+w.float())).to(x.dtype)

    def hidden(self,original,conditioned):
        x = self.norm(conditioned,self.pre)
        y = F.linear(F.silu(F.linear(x,self.gate))*F.linear(x,self.up),self.down)
        return self.norm(original+y,self.final)

    def logits(self,hidden,indices=None):
        head = self.head if indices is None else self.head[indices]
        return F.linear(hidden,head).float()
