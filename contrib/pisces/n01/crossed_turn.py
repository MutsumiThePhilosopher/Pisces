"""Cold impression writer and later reader. Neither role has scoring material."""
import argparse
import json
from pathlib import Path
from time import monotonic

from safetensors.torch import save_file
import torch

from . import rival_fit,rival_turn,rivals,texture,weave,weave_fit
from .backbone import file_id,resources
from .resident import Resident


class Encoder:
    def __init__(self,base,net,uniform):
        self.mem = base.mem
        self.base = base
        self.net = net
        self.uniform = uniform

    def vector(self,items,*,question=False):
        return self.net.imprint(self.base,items,question,self.uniform)


def open_model(inputs,kind,weights,uniform):
    base = Resident(*inputs)
    if kind=="base" and weights is None and not uniform:
        return base,base.decoder,None
    if kind=="earlier" and weights and not uniform:
        selector,meta = rival_fit.weights(base,weights)
        return texture.WithTexture(base,meta["surface"]),base.decoder,selector
    if kind=="new" and weights:
        adaptive,_ = weave_fit.restore(base,weights)
        return Encoder(base,adaptive,uniform),base.decoder,adaptive.read
    raise ValueError("unknown encoding contract")


def read(encoder,decoder,network,state,source,*,controls):
    if not all(type(q) is list and len(q)==8 and all(type(t) is str and t for t in q) for q in source):
        raise ValueError("late questions required")
    lines = sorted({t for group in source for t in group})
    positions = {t:k for k,t in enumerate(lines)}
    index = torch.tensor([[positions[q] for q in group] for group in source])
    cues = torch.cat([encoder.vector(lines[j:j+96],question=True) for j in range(0,len(lines),96)])
    values = {}
    def report(x,y):
        return decoder(x,y) if network is None else network(decoder,x,y)
    for i in range(0,len(state),40):
        x,y = state[i:i+40],cues[index[i:i+40]]
        outputs = {"actual":report(x,y)}
        if controls:
            outputs["clear"] = report(torch.zeros_like(x),y)
            outputs["last"] = rivals.previous(decoder,x,y)
            if isinstance(network,weave.Recall):
                for tag in ("ordered","meaning","content","prior"):
                    outputs["no_"+tag] = network(decoder,x,y,**{tag:False})
        # Reversing the order of independent questions cannot change a source.
        before = outputs["actual"]
        after = report(x,y.flip(1))
        for k in range(4):
            torch.testing.assert_close(before[k],after[k].flip(1),atol=1.e-4,rtol=1.e-5)
        if not torch.equal(before.scores.argmax(-1),after.scores.flip(1).argmax(-1)):
            raise ValueError("a question changed another question's source")
        for label,batch in outputs.items():
            table = dict(source=batch.scores.argmax(-1),word=batch.word.argmax(-1),
                         action=batch.policy.argmax(-1),forecast=batch.forecast.sigmoid())
            if not all(torch.isfinite(v).all() for v in batch[:4]):
                raise ValueError("nonfinite output")
            for key,v in table.items():
                values.setdefault(label+"."+key,[]).append(v)
    return {k:torch.cat(v) for k,v in values.items()}


@torch.inference_mode()
def run(args):
    start = monotonic()
    torch.set_num_threads(1)
    if args.output.exists():
        raise ValueError("an unused path required")
    encoder,decoder,selector = open_model(args.inputs,args.kind,args.weights,args.uniform)
    documents = json.loads(args.visible.read_bytes())
    if type(documents) is not list or not 1<=len(documents)<=4096:
        raise ValueError("bounded material")
    begin = monotonic()
    if args.phase=="observe" and args.memory is None and not args.controls:
        tensors = dict(memory=rival_turn.store(encoder,documents))
    elif args.phase=="ask" and args.memory is not None:
        state = rival_turn.restore(args.memory,decoder.c,len(documents))
        tensors = read(encoder,decoder,selector,state,documents,controls=args.controls)
    else:
        raise ValueError("one role per process")
    elapsed = monotonic()-begin
    save_file(tensors,args.output)
    return dict(n=len(documents),kind=args.kind,uniform=args.uniform,phase=args.phase,source=file_id(__file__),
                support=[file_id(module.__file__) for module in (rival_turn,rivals,texture,weave)],
                model=[file_id(path) for path in args.inputs],weights=file_id(args.weights) if args.weights else None,
                stored=decoder.c.bytes,observed=file_id(args.visible),output=file_id(args.output),
                memory=file_id(args.memory) if args.memory else None,compute=elapsed,controls=args.controls,
                elapsed=monotonic()-start,resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("phase",choices=("observe","ask"))
    cli.add_argument("inputs",nargs=4,type=Path)
    cli.add_argument("visible",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--memory",type=Path)
    cli.add_argument("--kind",choices=("base","earlier","new"),required=True)
    cli.add_argument("--weights",type=Path)
    cli.add_argument("--uniform",action="store_true")
    cli.add_argument("--controls",action="store_true")
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
