"""Strict semantic receipt, started without the preparation text or end question."""
import json
import time

from safetensors.torch import load_file,save_file
import torch

from . import file_echo,file_turn
from .backbone import file_id,load,reset,resources
from .bridge import Passage
from pathlib import Path


@torch.no_grad()
def run(args):
    start = time.perf_counter()
    if (args.stage!=1 or not args.prior or args.output.exists() or not args.model
            or args.table or args.tokenizer or not len(args.weights)==len(args.exchange)):
        raise ValueError("one matching transition per controller")
    lines = json.loads(args.cue.read_bytes())
    if not isinstance(lines,list) or not lines or not all(isinstance(t,str) and 0<len(t)<=250 for t in lines):
        raise ValueError("only current text")
    names = [f"m{i}" for i in range(len(args.weights))]
    incoming = load_file(str(args.prior))
    file_turn.valid(incoming,names,["main","swap_prior"],len(lines))
    processor,model,spec = load(args.model,threads=args.threads)
    pipe = Passage(model,processor.tokenizer)
    ready = time.perf_counter()
    output,distinct = {},[]
    for ident,anchor,memo in zip(names,args.weights,args.exchange,strict=True):
        net,details = file_echo.restore(memo,spec["revision"],anchor)
        reset(model)
        main = incoming[ident+".main"]
        swap = incoming[ident+".swap_prior"]
        old = torch.cat([main,swap,torch.zeros_like(main)],0)
        # No earlier cue, query or teacher execution. Both ablations and
        # baseline have the same computational order and no cross-example state.
        encoded,total = file_echo.encode(net,pipe,old,lines*3,args.batch)
        for key,batch in zip(["main","swap_prior","notice_only"],encoded.chunk(3),strict=True):
            output[ident+"."+key] = batch.contiguous().clone()
        output[ident+".no_notice"] = main.clone()
        distinct.append(total)
    save_file(output,str(args.output))
    return dict(stage=1,cue=file_id(args.cue),models=[file_id(p) for p in args.weights],
                prior=file_id(args.prior),output=file_id(args.output),
                exchange=[file_id(p) for p in args.exchange],distinct=distinct,n=len(lines),
                program=file_id(__file__),backend=spec,resources=resources(),
                bytes_per_field={key:v.element_size()*v.size(1) for key,v in output.items()},
                seconds=dict(startup=ready-start,total=time.perf_counter()-start))


if __name__=="__main__":
    cli = file_turn.parser()
    cli.add_argument("--exchange",nargs="+",type=Path,required=True)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
