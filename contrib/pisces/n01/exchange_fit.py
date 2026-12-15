"""Learn on generated, rollback-only SQL trials. Save the adapter separately from the base.

Training and test are separated by application, object identifiers and wording.
Each background has two physically different constraints, identical current
questions, and opposite earlier observations. Report groups, not IID questions.
"""
import argparse
import base64
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
import zlib

from safetensors.torch import save
import torch
from torch.nn import functional as F

from . import backbone,exchange,registration
from .exchange import Link,Frozen,fields,forecast_text,report


def mark(stage,**values):
    print(json.dumps(dict(stage=stage,**values),allow_nan=False,separators=(",",":")),flush=True)


def batches(api,texts,batch,features=False):
    """Fold exact repetitions inside a single sealed phase. Nothing lives across phases."""
    distinct = list(dict.fromkeys(texts))
    order = sorted(distinct,key=lambda s:len(api.tokenizer.encode(s,add_special_tokens=False)))
    outputs = {}
    with torch.no_grad():
        for i in range(0,len(order),batch):
            block = order[i:i+batch]
            response = api.see(block) if features else api.forward(block)[0]
            outputs.update(zip(block,response,strict=True))
    return torch.stack([outputs[name] for name in texts])


@dataclass(frozen=True)
class Evidence:
    first: torch.Tensor
    outcomes: torch.Tensor
    keys: tuple

    def written(self,net,write=True):
        return net.remember(torch.zeros_like(self.first),self.first,self.outcomes,write=write)


def capture(api,past,receipts,batch,style):
    if not all(len(v.offered)==1 for v in past) or len(receipts)!=len(past):
        raise ValueError("one actual trial per initial observation")
    text = [q for v in past for q in fields(v,0,style)]
    sem = batches(api,text,batch,True).view(len(past),-1,exchange.WIDTH)
    return Evidence(sem,torch.tensor(receipts,device=api.device),tuple(v.fields for v in past))


@dataclass(frozen=True)
class Questions:
    query: torch.Tensor
    index: torch.Tensor
    text: tuple
    answer: tuple

    def align(self,state):
        shuffled = torch.gather(state,1,self.index[:,:,None].expand(-1,-1,exchange.WIDTH))
        return shuffled.repeat_interleave(2,0)


def prepare(api,keys,views,batch,style):
    if not all(len(v.offered)==2 and set(k)==set(v.fields) for v,k in zip(views,keys,strict=True)):
        raise ValueError("test fixture needs two choices and stable references")
    inputs = [x for v in views for j in range(2) for x in fields(v,j,style)]
    sem = batches(api,inputs,batch,True).view(2*len(views),-1,exchange.WIDTH)
    perm = torch.tensor([[k.index(f) for f in v.fields] for k,v in zip(keys,views)],device=api.device)
    prompts = tuple(forecast_text(v,j,style=style) for v in views for j in range(2))
    # Used for reporting only. This control has literal equality, no semantic history.
    words = tuple(x==y for v in views for item in v.offered for x,y in zip(v.first,item))
    return Questions(sem,perm,prompts,words)


def supervise(settings,device):
    return torch.tensor([registration.measure(v.current,v.column) for v in settings],
                        device=device,dtype=torch.float).flatten()


def objective(score,y):
    scores = score.reshape(-1,2)
    chosen = y.reshape(-1,2).argmax(-1)
    return F.binary_cross_entropy_with_logits(score,y)+.25*F.cross_entropy(scores,chosen)


def train(api,net,settings,args):
    past = [v.past for v in settings]
    outcomes = [registration.measure(v.past,v.column)[0] for v in settings]
    source = capture(api,past,outcomes,args.batch,0)
    questions = prepare(api,source.keys,[v.current for v in settings],args.batch,0)
    labels = supervise(settings,api.device)
    mark("examples",pairs=len(past)//2,inputs=api.real,
         align=sum(int(u==v) for u,v in zip(questions.answer,(questions.query[:,:,0]>0).flatten().tolist())),
         cells=len(questions.answer),writes=source.first.numel())
    params = list(net.parameters())
    opt = torch.optim.AdamW(params,lr=.008,weight_decay=.002)
    def step(loss):
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
    for i in range(args.warm):
        opt.zero_grad(set_to_none=True)
        memory = questions.align(source.written(net))
        odds,z = net.anticipate(memory,questions.query)
        loss = objective(odds,labels)
        step(loss)
        if i in (0,args.warm-1):
            mark("warm",iteration=i+1,loss=round(float(loss.detach()),5),
                 correct=int(((odds.detach()>0)==labels.bool()).sum()),count=len(labels))
    if args.device=="cuda":
        if any(isinstance(m,torch.nn.Dropout) and m.p>0 for m in api.language.modules()):
            raise ValueError("stochastic layer during activation recomputation")
        api.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        api.language.train()
    text_params = list(net.to_language.parameters())
    upstream = [p for name,p in net.named_parameters() if not name.startswith("to_language.")]
    opt = torch.optim.AdamW([{"params":text_params,"lr":.0035},
                             {"params":upstream,"lr":.0005}],weight_decay=.002)
    first = monotonic()
    for k in range(args.steps):
        # A block always contains both outcomes of each controlled intervention.
        batch = torch.randint(0,len(settings)//2,(args.pairs,))
        ids = (4*batch[:,None]+torch.arange(4)).flatten()
        indices = ids.to(api.device)
        opt.zero_grad(set_to_none=True)
        memory = questions.align(source.written(net))[indices]
        odds,z = net.anticipate(memory,questions.query[indices])
        answer = api.read(net,z,[questions.text[i] for i in ids.tolist()])
        y = labels[indices]
        language = objective(answer,y)
        if k==0:
            targets = (net.write[0].weight,net.update.weight_ih,net.read[0].weight,net.to_language.weight)
            grad = torch.autograd.grad(language,targets,retain_graph=True)
            norms = [float(x.norm()) for x in grad]
            if min(norms)<=0 or not all(torch.isfinite(x).all() for x in grad):
                raise ValueError("no language gradient into an earlier write")
            mark("connected",gradient_norms=norms)
        loss = language+.35*objective(odds,y)
        step(loss)
        if k in (0,args.steps-1) or (k+1)%8==0:
            mark("update",iteration=k+1,seconds=round(monotonic()-first,2),
                 loss=round(float(language.detach()),5),
                 correct=int(((answer>0)==y.bool()).sum()),count=len(y),
                 peak=torch.cuda.max_memory_allocated() if api.device.type=="cuda" else None)
    api.language.eval()
    if any(t.grad is not None for t in api.model.parameters()):
        raise ValueError("changed backbone")


def metrics(score,labels):
    prob = score.sigmoid().reshape(-1,2)
    truth = labels.reshape(-1,2)
    correct = prob.argmax(1)==truth.argmax(1)
    agrees = (prob>.5)==truth.bool()
    return dict(decisions=len(correct),success=int(correct.sum()),both=int(correct.reshape(-1,2).all(1).sum()),
                judgments=int(agrees.sum()),joint=int((agrees.all(1)&correct).sum()),
                brier=round(float((prob-truth).square().mean()),6),
                matched_flip=int((prob.argmax(1)[::2]!=prob.argmax(1)[1::2]).sum()))


@torch.no_grad()
def infer(api,net,contexts,texts,batch):
    # Never mix evidence from separate examples. One aligned row per current offer.
    return torch.cat([api.read(net,contexts[i:i+batch],texts[i:i+batch])
                      for i in range(0,len(texts),batch)])


@torch.no_grad()
def evaluate(api,net,settings,args,style,split):
    past = [v.past for v in settings]
    history = [registration.measure(v.past,v.column) for v in settings]
    source = capture(api,past,[o[0] for o in history],args.batch,style)
    keys = source.keys
    state = source.written(net)
    cut = source.written(net,False)
    del source
    # No new register was passed to either the writer or its language features.
    views = [v.current for v in settings]
    questions = prepare(api,keys,views,args.batch,style)
    current = questions.query
    memory = questions.align(state)
    scores = {}
    align = int(((current[:,:,0]>0).flatten().cpu()==torch.tensor(questions.answer)).sum())
    pred,active = net.anticipate(memory,current)
    mute,zero = net.anticipate(memory,current,read=False)
    suppressed,other = net.anticipate(questions.align(cut),current)
    if not torch.equal(mute,suppressed) or not torch.equal(zero,other):
        raise ValueError("leak after suppressing earlier memory")
    # Each pair has the same displayed fields, question and available actions.
    if not torch.equal(current.reshape(-1,4,*current.shape[1:])[:,:2],
                       current.reshape(-1,4,*current.shape[1:])[:,2:]):
        raise ValueError("different questions in a pair")
    native = infer(api,net,active,questions.text,args.batch)
    def switch(x):
        return x.reshape(-1,2,2).flip(1).reshape(-1)
    swapped = questions.align(state.reshape(-1,2,*state.shape[1:]).flip(1).flatten(0,1))
    pred_swap,z_swap = net.anticipate(swapped,current)
    if not torch.equal(pred_swap,switch(pred)) or not torch.equal(z_swap,active.reshape(
            -1,2,2,active.size(-1)).flip(1).reshape_as(active)):
        raise ValueError("incorrect counterfactual")
    scored = infer(api,net,z_swap,questions.text,args.batch)
    cut_score = infer(api,net,zero,questions.text,args.batch)
    scores["forecast"] = pred
    scores["native"] = native
    scores["latent"] = (pred+native)*.5
    scores["cut"] = (mute+cut_score)*.5
    scores["swapped"] = (pred_swap+scored)*.5
    scores["empty"] = batches(api,questions.text,args.batch)
    for condition in ("retrieval","structured"):
        text = [forecast_text(v,j,report(old,observed,condition),style)
                for old,observed,v in zip(past,history,views,strict=True) for j in range(2)]
        scores[condition] = batches(api,text,args.batch)
        if condition=="structured":
            scores["combined"] = (pred+infer(api,net,active,text,args.batch))*.5
    # Only now may the grader exercise either of the new options.
    labels = supervise(settings,api.device)
    if not torch.equal(labels,1-switch(labels)):
        raise ValueError("opposed actions not established")
    mark("held",split=split,history_bytes=state[0].numel()*state.element_size(),cells=len(questions.answer),
         align=align,metrics={k:metrics(x,labels) for k,x in scores.items()})
    # Small anonymized sufficient statistics for paired analysis, not model inputs.
    for k,x in scores.items():
        q = x.reshape(-1,2)
        binary = (q.argmax(1)==labels.reshape(-1,2).argmax(1)).tolist()
        mark("choices",split=split,arm=k,correct="".join(str(int(v)) for v in binary))


def export(net,revision,args):
    raw = save(net.state_dict(),metadata={"revision":revision,
               "interface":backbone.file_id(exchange.__file__),"seed":str(args.seed),
               "writer":backbone.file_id(__file__),"service":backbone.file_id(registration.__file__)})
    if args.output:
        with args.output.open("xb") as stream:
            stream.write(raw)
    if args.collect:
        armored = base64.b64encode(zlib.compress(raw,6)).decode()
        for i in range(0,len(armored),3200):
            mark("weights",part=i//3200,values=armored[i:i+3200])
    mark("adapter",bytes=len(raw),digest=sha256(raw).hexdigest())


def run(args):
    begin = monotonic()
    if (not 1<=args.pairs<=6 or not 1<=args.batch<=32 or not 1<=args.train<=192
            or not 1<=args.test<=80 or not 0<=args.steps<=160 or not 1<=args.warm<=600):
        raise ValueError("invalid experiment size")
    torch.manual_seed(args.seed)
    if args.device=="cuda":
        if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
            raise ValueError("one BF16 device required")
        torch.cuda.reset_peak_memory_stats()
    processor,model,meta = backbone.load(args.model,device=args.device,threads=3)
    api = Frozen(processor,model)
    net = Link().to(api.device)
    mark("lessons",backend=meta["revision"],device=args.device,parameters=sum(p.numel() for p in net.parameters()),
         settings=[args.seed,args.train,args.warm,args.steps,args.pairs,args.test,args.batch])
    train(api,net,list(registration.rows("fit",args.seed+1,args.train)),args)
    net.eval()
    export(net,meta["revision"],args)
    evaluate(api,net,list(registration.rows("dev",args.seed+2,args.test)),args,1,"dev")
    if args.hold:
        evaluate(api,net,list(registration.rows("hold",args.seed+3,args.test,reorder=True)),args,1,"hold")
    mark("complete",calls=api.calls,real=api.real,padded=api.padded,elapsed=round(monotonic()-begin,3),
         peak=torch.cuda.max_memory_allocated() if args.device=="cuda" else None)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--device",choices=("cuda","cpu"),default="cpu")
    for name,value in dict(pairs=2,train=48,test=16,seed=52787,batch=16,warm=260,steps=48).items():
        p.add_argument("--"+name,type=int,default=value)
    p.add_argument("--output",type=Path)
    p.add_argument("--collect",action="store_true")
    p.add_argument("--hold",action="store_true")
    return p


if __name__=="__main__":
    run(parser().parse_args())
