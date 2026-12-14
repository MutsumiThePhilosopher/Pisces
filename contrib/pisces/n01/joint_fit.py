"""Joint supervision of voluntary lookup and grounded later decisions."""
import json
from pathlib import Path
import sys
import time

from safetensors import safe_open
from safetensors.torch import load_file,save_file
import torch
from torch.nn import functional as F

from . import inquiry_fit,joint,joint_data,joint_world,relay_run
from .backbone import file_id,resources


def pack(memory,bank,index,phase):
    at = bank["where"][index,phase]
    return memory.packed(bank["events"][at],bank["dt"][index,phase],at!=0)


def step(model,decoder,reader,bank,rows,phase,*,measure=False,consequences=False):
    # A paired curriculum samples success and no access independently
    # from labels. The later question does not enter the need estimate.
    initial = pack(decoder.memory,bank,rows,0)
    tool = bank["before"][rows]
    candidate = bank["ways"][rows]
    cue,chance,_ = model.offers(decoder,reader,initial,tool,candidate,tool.new_zeros(len(rows)))
    worth = bank["worth"][rows]
    useful = cue.value[:,0]
    stake = F.binary_cross_entropy(useful,worth)
    # An inaccessible option cannot provide an improvement.
    reward = bank["actual"][rows].float()*worth[:,None]
    predicted = chance*useful[:,None]
    lookup = stake+F.mse_loss(predicted,reward)*5.

    later = pack(decoder.memory,bank,rows,phase)
    observations = torch.where(torch.rand(len(rows),1,1)<.3,tool,bank["after"][rows])
    questions = bank["prompt"][bank["mapping"][rows]]
    report = model(decoder,later,observations,questions)
    support = bank["target"][rows,phase-1]
    visible = bank["answers"][rows,phase-1]
    eventual = bank["answers"][rows,0]
    if consequences:
        # Retrospective training only. A formerly correct but now wrong
        # read is not rewarded. If the readable result would have been
        # wrong, train a deferral. Page likelihoods still use real results.
        answer = torch.where(visible==eventual,visible,7)
        truth = F.one_hot(eventual,8)[:,:,:7].float()
    else:
        answer = visible
        truth = F.one_hot(visible,8)[:,:,:7].float()
    ce = lambda x,y:F.cross_entropy(x.flatten(0,1),y.flatten())
    recall = ce(report.scores,support)
    language = ce(report.word,answer)
    action = ce(report.policy,answer)
    outcome = F.binary_cross_entropy_with_logits(report.forecast,truth)
    decision = recall+.36*language+.3*action+.65*outcome
    joint_loss = .85*lookup+decision
    metrics = torch.stack([lookup,recall,language,outcome,action,
                           (report.scores.argmax(-1)==support).float().mean(),
                           (report.word.argmax(-1)==answer).float().mean()]).detach()
    gradients = None
    if measure:
        shared = model.cross[0].weight
        a,b = (torch.autograd.grad(x,shared,retain_graph=True)[0] for x in (lookup,decision))
        if not all(0<float(x.norm())<float("inf") for x in (a,b)):
            raise ValueError("one pathway cannot train the common workspace")
        gradients = dict(lookup=float(a.norm()),decision=float(b.norm()),
                         cosine=float(F.cosine_similarity(a.flatten(),b.flatten(),dim=0)))
    return joint_loss,metrics,gradients


def restore(path,models,args):
    with safe_open(path,framework="pt") as f:
        cfg = json.loads(f.metadata()["study"])
    if cfg["training"]["model"]!=joint_data.stamp(models,args) or cfg["training"]["split"]!="fit":
        raise ValueError("wrong actor or training protocol")
    w = joint.Workspace(models.stream.decoder.c)
    w.load_state_dict(load_file(path))
    if any(not torch.isfinite(p).all() for p in w.parameters()):
        raise ValueError("invalid weights")
    return w.eval().requires_grad_(False),cfg


def fit(args):
    start = time.monotonic()
    torch.set_num_threads(1)
    if args.output.exists() or not 1<=args.steps<=4800:
        raise ValueError("one new bounded training run required")
    models = relay_run.load(args)
    reader,_,_ = inquiry_fit.restore(args.filter,args.forecast)
    with safe_open(args.course,framework="pt") as f:
        cfg = json.loads(f.metadata()["study"])
    if (cfg["model"]!=joint_data.stamp(models,args) or cfg["source"]!=file_id(joint_data.__file__)
            or cfg["generator"]!=file_id(joint_world.__file__) or cfg["split"]!="fit"):
        raise ValueError("unexpected practice archive")
    bank = load_file(args.course)
    n = cfg["samples"]
    if bank["before"].shape!=(n,7,12) or bank["target"].shape!=(n,2,5):
        raise ValueError("truncated histories")
    decoder = models.stream.decoder
    if decoder.training or any(p.requires_grad for p in decoder.parameters()):
        raise ValueError("keep the resident heads frozen")
    torch.manual_seed(args.seed)
    model = joint.Workspace(decoder.c)
    opt = torch.optim.AdamW(model.parameters(),lr=.0018,weight_decay=.004)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=.0001)
    record = []
    pathcheck = []
    total = torch.zeros(7)
    for k in range(1,args.steps+1):
        index = torch.randint(n,(48,))
        phase = 1+(torch.rand(len(index))>.75).long()
        opt.zero_grad(set_to_none=True)
        loss,observed,m = step(model,decoder,reader,bank,index,phase,measure=k in (1,args.steps//2),
                               consequences=args.consequences)
        if m is not None:
            pathcheck.append([k,m])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        plan.step()
        total += observed
        if k%100==0 or k==args.steps:
            means = (total/((k-1)%100+1)).tolist()
            print(k,*[round(x,4) for x in means],round(time.monotonic()-start,2),file=sys.stderr,flush=True)
            record.append([k,means])
            total.zero_()
    if any(p.grad is not None for p in decoder.parameters()):
        raise ValueError("frozen readers changed")
    spec = dict(training=cfg,dataset=file_id(args.course),source=file_id(__file__),seed=args.seed,
                steps=args.steps,consequences=args.consequences,params=sum(p.numel() for p in model.parameters()))
    save_file(model.state_dict(),args.output,metadata={"study":json.dumps(spec)})
    again,_ = restore(args.output,models,args)
    if any(not torch.equal(p,again.state_dict()[k]) for k,p in model.state_dict().items()):
        raise ValueError("failed cold read")
    return dict(protocol=spec,output=file_id(args.output),shared=pathcheck,
                columns="lookup pointer language prediction action source_acc word_acc".split(),
                progress=record,resources=resources(),elapsed=time.monotonic()-start)


if __name__=="__main__":
    cli = joint_data.parser()
    cli.add_argument("course",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--steps",type=int,default=2000)
    cli.add_argument("--consequences",action="store_true")
    cli.set_defaults(seed=901451)
    print(json.dumps(fit(cli.parse_args()),indent=2,allow_nan=False))
