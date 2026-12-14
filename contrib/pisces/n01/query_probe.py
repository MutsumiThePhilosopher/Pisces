"""Diagnostic bilinear reader on independent, frozen calendar impressions.

The only fit is a supervised linear least-squares control. It does not change
the backbone, memory writer, action policy or generative head.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
import torch

from .backbone import file_id,load,reset
from .bridge import Passage
from .memory_bank import shuffle
from .schedule import ASK


def dataset(base,split):
    path = Path(str(base)+"-"+split+".safetensors")
    index = json.loads(path.with_suffix(".json").read_text())
    if index["sha256"]!=file_id(path) or index["split"]!=split:
        raise ValueError("bad impression set")
    x = load_file(path)["state"]
    if len(x)!=index["n"] or len(x)%4:
        raise ValueError("incomplete handoff")
    return x[np.argsort(shuffle(len(x)))].reshape(len(x),-1).astype("d"),index


def ridge(train,test,reg=.001):
    center = train.mean(0)
    x = train-center
    kernel = x@x.T
    scale = max(1.e-8,np.trace(kernel)/len(x))
    return np.linalg.solve(kernel+reg*scale*np.eye(len(x)),x@(test-center).T).T


@torch.inference_mode()
def queries(pipe,forms):
    result = {}
    for pair in forms:
        for q in pair:
            start = pipe.tokens([pipe.prefix]).size(1)
            question = pipe.tokens([q]).size(1)
            x = pipe.tokens([pipe.prefix+q+"请只写星期几。"+pipe.suffix])
            h = pipe.language(input_ids=x,use_cache=False,output_hidden_states=True,return_dict=True)
            if h.past_key_values is not None:
                raise ValueError("nonempty native cache")
            states = h.hidden_states
            data = dict(words=states[0][0,start:start+question].mean(0),
                        middle=states[len(states)//2][0,start:start+question].mean(0),
                        end=states[-1][0,-1])
            for k,v in data.items():
                result.setdefault(k,[]).append(v.float().numpy())
    return {k:np.stack(v).astype("d") for k,v in result.items()}


def labels(n):
    return np.tile([[-1,-1],[-1,1],[1,-1],[1,1]],(n//4,1))


def grade(score):
    y = labels(len(score))
    right = (score>0)==(y>0)
    return dict(correct=right.sum(0).tolist(),both=int(right.all(1).sum()),
                changed=int(right[y[:,0]!=y[:,1]].all(1).sum()),
                confirmed=int(right[y[:,0]==y[:,1]].all(1).sum()))


def audit(args):
    x,m = dataset(args.bank,"fit")
    z,e = dataset(args.bank,args.split)
    if m["version"]["adapter"]!=e["version"]["adapter"]:
        raise ValueError("different writer")
    proc,model,record = load(args.model,threads=args.threads)
    if m["version"]["base"]["revision"]!=record["revision"]:
        raise ValueError("different semantic base")
    reset(model)
    pipe = Passage(model,proc.tokenizer)
    # Gold labels attach only to the reference side. A common question-free
    # probe and an oracle question-coordinate decoder bound the experiment.
    reader = ridge(x,z)
    estimate = reader@labels(len(x))
    result = {"task_given":grade(estimate),"no_question":grade(np.repeat(estimate.mean(1,keepdims=True),2,1))}
    fit = queries(pipe,ASK["fit"])
    test = queries(pipe,ASK[args.split])
    for rep in fit:
        projection = ridge(fit[rep],test[rep])
        # Restore the intercept of the balanced training questions.
        weights = projection.reshape(2,-1,2).sum(1)
        weights += (1-weights.sum(1,keepdims=True))/2.
        prediction = estimate@weights.T
        result[rep] = dict(scores=grade(prediction),weights=weights.tolist(),
                           swapped=grade(prediction[:,::-1]))
    return dict(n=len(z),fit=len(x),train_questions=2*len(ASK["fit"]),split=args.split,
                adapter=m["version"]["adapter"],scores=result,base=record["revision"],
                program=file_id(__file__),regularization=".001 times train-only average Gram diagonal",
                warning="supervised readout; two roles in the reference. No generation or real action.")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("bank")
    parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--split",choices=("dev","test"),default="dev")
    print(json.dumps(audit(parser.parse_args()),indent=2,allow_nan=False))
