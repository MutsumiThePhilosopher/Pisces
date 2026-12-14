"""Extract a fixed, compact vocabulary table from one approved local checkpoint.

This contains no history, question tables or outcome classes. The random
sketch matches the shared readout's word channel. Additional coordinates
are the training basis directions for words, not the contextual features.
"""
import argparse
import json
from pathlib import Path
import time

from safetensors import safe_open
from safetensors.torch import save_file,load_file
import torch
from torch import nn
from torch.nn import functional as F

from .backbone import file_id,resources
from .event_fit import load_model
from .weights import listing


def directions(compressor):
    s = compressor.c
    if s.channels[0]!=0:
        raise ValueError("word channel required")
    return torch.cat((compressor.sketch,compressor.basis[:s.width]*s.width**.5),-1)


def shrink(rows,matrix):
    x = F.normalize(rows.float(),dim=-1)@matrix
    scale = x.abs().amax(-1,keepdim=True).clamp_min(1.e-9)/127.
    return torch.round(x/scale).clamp(-127,127).to(torch.int8),scale


class Lexicon(nn.Module):
    def __init__(self,codes,scale,center):
        super().__init__()
        if (codes.dtype!=torch.int8 or codes.ndim!=2 or scale.shape!=(len(codes),1)
                or (scale<=0).any() or not torch.isfinite(scale).all()
                or center.shape!=(2,codes.size(1)) or not torch.isfinite(center).all()):
            raise ValueError("invalid token geometry")
        self.register_buffer("codes",codes)
        self.register_buffer("scale",scale.float())
        self.register_buffer("center",center.float())

    def forward(self,ids,kind,*,permuted=False):
        if (ids.dtype!=torch.long or ids.ndim!=2 or not 0<ids.size(1)<=2048
                or kind.shape!=(len(ids),) or kind.dtype!=torch.bool
                or (ids< -1).any() or (ids>=len(self.codes)).any() or (ids[:,0]<0).any()):
            raise ValueError("bad text")
        valid = ids>=0
        if (valid[:,1:]&~valid[:,:-1]).any():
            raise ValueError("only tail padding allowed")
        where = ids.clamp_min(0)
        if permuted:
            where = (where+len(self.codes)//2)%len(self.codes)
        x = self.codes[where].float()*self.scale[where]*valid[:,:,None]
        return x,valid,self.center[kind.long()]

    @property
    def size_bytes(self):
        return sum(x.numel()*x.element_size() for x in self.buffers())


def table(path,tokenizer):
    from tokenizers import Tokenizer
    with safe_open(path,framework="pt") as f:
        meta = json.loads(f.metadata()["setup"])
    if meta["tokenizer"]!=file_id(tokenizer):
        raise ValueError("wrong lexicon tokenizer")
    lex = Lexicon(**load_file(str(path)))
    if lex.size_bytes!=meta["tensor_bytes"]:
        raise ValueError("wrong table layout")
    return lex,Tokenizer.from_file(str(tokenizer)),meta


def encode(tokenizer,lines):
    if not lines or any(not isinstance(q,str) or not q for q in lines):
        raise ValueError("expected plain text")
    rows = [x.ids for x in tokenizer.encode_batch(lines,add_special_tokens=False)]
    if not all(rows) or max(map(len,rows))>2048:
        raise ValueError("token budget")
    return nn.utils.rnn.pad_sequence([torch.tensor(x) for x in rows],batch_first=True,padding_value=-1)


def run(args):
    if args.output.exists():
        raise FileExistsError("keep previous table")
    begin = time.perf_counter()
    torch.set_num_threads(1)
    root = args.model
    manifest = json.loads((root/"upstream.json").read_bytes())
    length = {key:n for key,n,_,_ in listing(manifest["id"].split("-")[-1],manifest)}
    from chapter_weights import verify
    for key,n,alg,h in listing(manifest["id"].split("-")[-1],manifest,True):
        verify(root/key,n,alg,h)
    net,recipe = load_model(args.resolver,manifest["sha"])
    project = net.memory.project
    matrix = directions(project)
    center = project.center[:,0]@matrix
    key = "model.language_model.embed_tokens.weight"
    index = json.loads((root/"model.safetensors.index.json").read_bytes())
    path = root/index["weight_map"][key]
    if path.stat().st_size!=length[path.name] or path.resolve().parent!=root.resolve():
        raise ValueError("shard mismatch")
    chunks = []
    with safe_open(path,framework="pt") as f:
        weights = f.get_slice(key)
        count,width = weights.get_shape()
        if width!=matrix.size(0):
            raise ValueError("projection width")
        for start in range(0,count,2048):
            chunks.append(shrink(weights[start:start+2048],matrix))
    codes,scale = [torch.cat(v) for v in zip(*chunks)]
    lex = Lexicon(codes,scale,center)
    setup = dict(source=file_id(__file__),revision=manifest["sha"],resolver=file_id(args.resolver),
                 tokenizer=file_id(root/"tokenizer.json"),tensor_bytes=lex.size_bytes,count=count,
                 width=codes.size(1),sketch=project.c.sketch,
                 original_vocab_bytes=count*width*2,teacher_width=net.c.width,
                 note="Private derived input representation. No contextual model calls in independent mode.")
    save_file(lex.state_dict(),str(args.output),metadata={"setup":json.dumps(setup)})
    return dict(setup=setup,resources=resources(),seconds=round(time.perf_counter()-begin,4),
                digest=file_id(args.output),file_bytes=args.output.stat().st_size)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for field in ("model","resolver","output"):
        cli.add_argument(field,type=Path)
    print(json.dumps(run(cli.parse_args()),allow_nan=False,indent=2))
