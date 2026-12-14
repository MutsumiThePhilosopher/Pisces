"""Counterbalance first-listed answer, omit candidates and measure actual token preference."""
import argparse
import json

import numpy as np
import torch

from .backbone import choice_ids, file_id, load, reset, resources
from .bridge import Passage
from .closed import write_inputs
from .schedule import ASK,DAYS


@torch.inference_mode()
def audit(path,threads=3):
    processor,base,info = load(path,threads=threads)
    pipe = Passage(base,processor.tokenizer)
    result = {}
    for name,direction,stem,vocabulary in (
        ("ordinary","只答周三或周五。","",DAYS),
        ("reversed","只答周五或周三。","",DAYS),
        ("unlisted","请只写星期几。","",DAYS),
        ("completion","","星期",("三","五"))):
        target_ids = choice_ids(processor.tokenizer,vocabulary)
        for latest in (0,1):
            stats = []
            for events in write_inputs("dev"):
                reset(base)
                strings = [pipe.prefix+text+"\n"+ASK["dev"][0][latest]+direction+pipe.suffix+stem
                           for text in events]
                x = pipe.language(input_ids=pipe.tokens(strings),use_cache=False,return_dict=True)
                if x.past_key_values is not None:
                    raise ValueError("unreported native state")
                logits = pipe.head(x.last_hidden_state[:,-1]).float()
                raw = logits.argmax(-1).tolist()
                choice = logits[:,target_ids].argmax(-1).tolist()
                correct = np.array([j%2 if latest else j//2 for j in range(4)])
                hits = np.array(raw)==np.array(target_ids)[correct]
                pairs = hits.reshape(2,2).all(1 if latest else 0)
                stats.append(dict(next_ids=raw,raw=int(hits.sum()),forced=int((choice==correct).sum()),
                                  first_option_chosen=choice.count(int(name=="reversed")),
                                  raw_pairs=int(pairs.sum())))
            result[name+("_current" if latest else "_old")] = dict(
                total=4*len(stats),summary={k:sum(r[k] for r in stats)
                                            for k in ("raw","forced","raw_pairs","first_option_chosen")},
                next_ids=[x["next_ids"] for x in stats])
    return {"model":info,"scores":result,"resources":resources(),"source":file_id(__file__),
            "notes":"direct text visible. First-token accuracy, completion has a fixed prefix. "
                    "First option denotes Wednesday if no list is present."}


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--threads",type=int,default=3)
    args = parser.parse_args()
    print(json.dumps(audit(args.folder,args.threads),indent=2,allow_nan=False))
