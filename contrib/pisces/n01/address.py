"""A small supervised, low-rank resampler for a specific T1 diagnostic.

The base writer and all three outputs are frozen. A new question is encoded
on its own, without access to memory or old observations. Its embedding
modulates the read of the memory in working space. No answer label, role
index, examples, tokens or action option enters focus(). The stored episode
is never replaced. This narrow binary calibration has explicit supervision
for the two roles and for the equality of outcomes on training examples.
"""
from pathlib import Path
import argparse
import json

from safetensors import safe_open
from safetensors.torch import load_file,save_file
import torch
from torch import nn

from .backbone import file_id,resources
from .closed import mount
from .query_probe import dataset,labels
from .schedule import ASK


def regression(x,y,reg):
    if x.ndim!=2 or y.ndim!=2 or x.size(0)!=y.size(0) or not 0<reg<=1:
        raise ValueError("invalid reference matrices")
    x,y = x.double(),y.double()
    center = x.mean(0)
    z = x-center
    matrix = z@z.T
    scale = matrix.diag().mean()
    if not scale>0:
        raise ValueError("constant references")
    coef = z.T@torch.linalg.solve(matrix+reg*scale*torch.eye(len(x),dtype=x.dtype),y-y.mean(0))
    return center.float(),coef.float(),y.mean(0).float()


class Focus(nn.Module):
    """A bilinear map, factored into memory, question and expansion weights."""
    def __init__(self,width,question,rank):
        super().__init__()
        self.memory = nn.Linear(width,rank)
        self.question = nn.Linear(question,rank)
        self.decode = nn.Linear(1,width)
        self.register_buffer("mem_center",torch.zeros(width))
        self.register_buffer("question_center",torch.zeros(question))

    def forward(self,state,query):
        if state.ndim!=3 or query.ndim!=2 or len(query) not in (1,len(state)):
            raise ValueError("supply a shared or a per-row question")
        flat = state.flatten(1)
        values = self.memory(flat-self.mem_center)
        weights = self.question(query-self.question_center)
        target = (values*weights).sum(1,keepdim=True)
        candidate = self.decode(target)
        # A disabled write is represented by exactly zero memory. Do not
        # create a surrogate history from centering constants in that arm.
        return torch.where(flat.ne(0).any(-1,keepdim=True),candidate,flat).reshape_as(state)


@torch.no_grad()
def calibrate(features,q,salience,bindings,reg=.001):
    """Fit on a balanced reference cartesian design, never on held queries.

    Decode toward a typical latent of the reference where the two roles
    agree about the same outcome. This is deliberately low rank; it is a
    diagnostic, unsuitable for representing arbitrary facts or uncertainty.
    """
    if bindings.ndim!=2 or salience.ndim!=2 or bindings.size(1)!=salience.size(1):
        raise ValueError("role count mismatch")
    layer = Focus(features.size(1),q.size(1),bindings.size(1))
    for lin,center,x,y in ((layer.memory,layer.mem_center,features,bindings),
                           (layer.question,layer.question_center,q,salience)):
        loc,coef,b = regression(x,y,reg)
        center.copy_(loc)
        lin.weight.copy_(coef.T)
        lin.bias.copy_(b)
    agrees = bindings.eq(bindings[:,0:1]).all(1)
    signal = bindings[agrees,0:1].double()
    if not torch.isfinite(signal).all() or len(signal)<2 or not signal.var()>0:
        raise ValueError("require both reference outcomes")
    coherent = features[agrees].double()
    centered = signal-signal.mean()
    direction = (centered.T@coherent/centered.square().sum()).T
    layer.decode.weight.copy_(direction)
    layer.decode.bias.copy_(coherent.mean(0)-direction[:,0]*signal.mean())
    return layer


def question(pipe,text):
    # No memory input. The only context is the newly arrived question.
    # Do not let wrappers determine the length of the pooled span.
    prefix = pipe.tokens([pipe.prefix])
    q = pipe.tokens([text])
    x = torch.cat([prefix,q],1)
    out = pipe.language(input_ids=x,use_cache=False,output_hidden_states=True,return_dict=True)
    if out.past_key_values is not None:
        raise ValueError("unexpected cache")
    h = out.hidden_states[len(out.hidden_states)//2]
    return h[:,prefix.size(1):].mean(1).float()


def read_model(filename,version):
    with safe_open(filename,framework="pt") as f:
        meta = json.loads(f.metadata()["config"])
    if (meta["adapter"]!=version["adapter"] or meta["revision"]!=version["base"]["revision"] or
            meta["code"]!=file_id(__file__)):
        raise ValueError("wrong reader, adapter or base")
    layer = Focus(*meta["shape"])
    layer.load_state_dict(load_file(str(filename)),strict=True)
    if not all(torch.isfinite(t).all() for t in layer.state_dict().values()):
        raise ValueError("invalid weights")
    return layer.eval().requires_grad_(False),meta


@torch.no_grad()
def fit(args):
    x,reference = dataset(args.bank,"fit")
    pipe,bridge,version = mount(args.model,args.adapter,args.threads)
    if reference["version"]["adapter"]!=version["adapter"] or x.shape[1]*4!=bridge.c.state_bytes:
        raise ValueError("reference mismatch")
    questions = torch.cat([question(pipe,text) for pair in ASK["fit"] for text in pair])
    bindings = torch.tensor(labels(len(x)))
    salience = torch.eye(2).repeat(len(ASK["fit"]),1)
    layer = calibrate(torch.from_numpy(x),questions,salience,bindings)
    meta = dict(shape=[x.shape[1],questions.shape[1],2],
                adapter=version["adapter"],revision=version["base"]["revision"],code=file_id(__file__),
                reference=reference["sha256"],impressions=len(x),question_count=len(questions),
                parameters=sum(p.numel() for p in layer.parameters()),regularization=.001,
                extra_state_bytes=0,query_pass="question alone, mean over middle layer, no cache",
                scope="Two supervised address factors and a single latent outcome direction, frozen writer.")
    if args.output.exists():
        raise FileExistsError("preserve reader")
    save_file(layer.state_dict(),str(args.output),metadata={"config":json.dumps(meta)})
    return dict(config=meta,reader=file_id(args.output),resources=resources())


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("adapter")
    parser.add_argument("bank")
    parser.add_argument("output",type=Path)
    parser.add_argument("--threads",type=int,default=1)
    print(json.dumps(fit(parser.parse_args()),indent=2,allow_nan=False))
