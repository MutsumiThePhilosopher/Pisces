"""Optional native Qwen deliberation inside the one generation slot.

Only the final proposal enters the controller. The optional observation sink
belongs to the model owner and is independent of the agent's memory and
effects. The first decode is never pooled for consolidation. Both passes
use the same immutable visual codes and N01 read. The final pass has its
own allowance and ordinary output validator.
"""
import time
import torch

from . import backbone,daily_adapter
from .duplex_worker import Boundary


MAXIMUM = 2048
LIMIT = 8192


def continue_feed(model,feed,ids):
    """Extend only the text suffix. Preserve image bindings and positions."""
    if ids.ndim!=2 or ids.shape[0]!=1:
        raise ValueError("expected one continuation")
    tail = dict(feed)
    tail["input_ids"] = torch.cat((feed["input_ids"],ids),1)
    if tail["input_ids"].size(1)>LIMIT:
        raise ValueError("working set full")
    if "inputs_embeds" in feed:
        emb = model.get_input_embeddings()(ids)
        tail["inputs_embeds"] = torch.cat((feed["inputs_embeds"],emb),1)
    for field,fill in (("attention_mask",1),("mm_token_type_ids",0)):
        if field in feed:
            t = feed[field]
            tail[field] = torch.cat((t,t.new_full(ids.shape,fill)),1)
    return tail


def boundary(tokenizer):
    ids = tokenizer.encode("</think>",add_special_tokens=False)
    if len(ids)!=1 or ids[0]==tokenizer.unk_token_id:
        raise ValueError("missing model boundary")
    return ids[0],tokenizer.encode("\n\n",add_special_tokens=False)


def check(info,budget):
    if not budget:
        return info is None
    return bool(isinstance(info,dict) and set(info)=={"budget","generated","closed","input","seconds"}
                and type(budget)==int and 0<budget<=MAXIMUM and info["budget"]==budget
                and type(info["generated"])==int and 0<info["generated"]<=budget
                and type(info["closed"])==bool and (info["closed"] or info["generated"]==budget)
                and type(info["input"])==int and 0<info["input"]<=LIMIT
                and type(info["seconds"]) in (float,int) and 0<=info["seconds"]<=1500.)


@torch.inference_mode()
def run(worker,request,items,*,observe=None):
    budget = request.get("thinking",0)
    if not budget:
        return daily_adapter.run(worker,request)
    if type(budget)!=int or not 0<budget<=MAXIMUM:
        raise ValueError("invalid deliberation allowance")
    vision = worker.vision
    model = vision.model
    processor = vision.processor
    tok = processor.tokenizer
    text = request["prompt"]
    if not 1<=len(text)<=15000 or "<|" in text:
        raise ValueError("invalid request")
    close,sep = boundary(tok)
    began = time.monotonic()
    backbone.reset(model)
    if items:
        feed = vision.expand(items,text,limit=LIMIT,thinking=True)
    else:
        feed = processor.apply_chat_template([{"role":"user","content":[{"type":"text","text":text}]}],
                 add_generation_prompt=True,tokenize=True,enable_thinking=True,
                 return_dict=True,return_tensors="pt").to(model.device)
    n = feed["input_ids"].size(1)
    opening = tok.encode("<think>",add_special_tokens=False)
    if len(opening)!=1 or opening[0] not in feed["input_ids"][0,-3:].tolist():
        raise ValueError("model did not enter the requested mode")
    if n+budget+1+len(sep)>LIMIT:
        raise ValueError("narrow working set")
    guard = Boundary(worker.halt,None,None)
    layers = model.model.language_model.layers
    handles = [m.register_forward_pre_hook(guard) for m in layers]
    try:
        if request.get("neural"):
            keys,values = [v[None].to(model.device).float() for v in daily_adapter.verify(request["neural"])]
            def adapt(_,args):
                return (daily_adapter.attend(args[0],keys,values),)
            handles.append(layers[-1].post_attention_layernorm.register_forward_pre_hook(adapt))
        generated = model.generate(**feed,max_new_tokens=budget,eos_token_id=close,
                    do_sample=False,num_beams=1,use_cache=True,pad_token_id=tok.pad_token_id)
        if worker.halt.is_set():
            raise InterruptedError
        suffix = generated[:,n:]
        count = suffix.size(1)
        terminated = bool(count and int(suffix[0,-1])==close)
        stats = dict(budget=budget,generated=count,closed=terminated,input=n,
                     seconds=round(time.monotonic()-began,4))
        if not check(stats,budget):
            raise ValueError("unfinished internal pass")
        # Append the closing token on budget exhaustion. No unclosed text
        # is ever interpreted as the answer, even if it resembles a command.
        ending = ([] if terminated else [close])+sep
        ids = torch.cat((suffix,suffix.new_tensor([ending])),1)
        if hasattr(processor,"image_token_id") and (ids==processor.image_token_id).any():
            raise ValueError("unexpected image placeholder")
        final = continue_feed(model,feed,ids)
    finally:
        for handle in handles:
            handle.remove()
        backbone.reset(model)
    if worker.halt.is_set():
        raise InterruptedError
    # The cached library adapter captures only states for the final answer.
    reply = daily_adapter.run(worker,dict(request,_continuation=final))
    if "<think>" in reply["answer"] or "</think>" in reply["answer"]:
        raise ValueError("unexpected additional internal pass")
    if observe is not None:
        span = suffix[0,:count-int(terminated)].tolist()
        observe(tok.decode(span,skip_special_tokens=False,clean_up_tokenization_spaces=False))
    reply["deliberation"] = stats
    return reply
