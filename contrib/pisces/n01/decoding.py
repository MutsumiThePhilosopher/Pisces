"""A sampled ordinary decoder, with one reproducible seed per pass.

The settings follow Qwen3.5's general thinking and precise generation
profiles. Sampling changes token selection only. The tool contract still
validates the whole independently decoded final answer.
"""
import secrets

import torch


VERSION = "qwen-sampling/1"


def seed():
    # Exactly representable in JSON implementations using binary64.
    return secrets.randbits(52)


def profile(number,thinking):
    if type(number)!=int or not 0<=number<2**52:
        raise ValueError("bad sampling seed")
    def pass_config(temperature,penalty,nonce):
        return dict(seed=nonce,do_sample=True,temperature=temperature,top_p=.95,top_k=20,
                    min_p=0.,presence_penalty=penalty,repetition_penalty=1.)
    return dict(version=VERSION,thinking=pass_config(1.,1.5,number) if thinking else None,
                answer=pass_config(.6,0.,number+1))


class Presence:
    """Standard additive presence penalty, once per emitted token ID.

    Transformers' repetition_penalty is multiplicative and has different
    semantics. Neither prompt text nor image placeholders count as emitted.
    """
    def __init__(self,start,penalty):
        self.start,self.penalty = start,penalty

    def __call__(self,input_ids,scores):
        seen = input_ids[:,self.start:]
        if not seen.size(1):
            return scores
        return scores.scatter(1,seen,scores.gather(1,seen)-self.penalty)


def separate(tok,ids):
    """Locate a final channel, never search the thought for an action.

    A complete JSON value can quote the *literal* model delimiters. Keep
    it intact for ordinary validation. After a control token, the entire
    remaining answer is still subject to that same validator.
    """
    import json
    def read(i):
        return tok.decode(ids[i:],skip_special_tokens=True).strip()
    text = read(0)
    if "<think>" not in text and "</think>" not in text:
        return 0,text
    opening,closing = (tok.encode(t,add_special_tokens=False) for t in ("<think>","</think>"))
    if len(opening)!=1 or len(closing)!=1 or opening==closing:
        raise ValueError("missing model boundary")
    start = 0
    for i,token in enumerate(ids):
        if token not in (opening[0],closing[0]):
            continue
        if start is not None:
            value = text
            if value.startswith(("```json\n","```\n")) and value.endswith("```"):
                value = value.partition("\n")[2][:-3].strip()
            if value.startswith("{"):
                try:
                    json.loads(value)
                except (ValueError,RecursionError):
                    pass
                else:
                    return start,text
        if token==opening[0]:
            start = None
        else:
            start = i+1
            text = read(start)
    if start is None or not text:
        return len(ids),""
    return start,text


def generate(model,feed,settings,**options):
    """Isolate the stream from training, other jobs and the other decode."""
    ids = feed["input_ids"]
    devices = [ids.device.index] if ids.is_cuda else []
    controls = dict(settings)
    rng = controls.pop("seed")
    presence = controls.pop("presence_penalty")
    if presence:
        controls["logits_processor"] = [Presence(ids.size(1),presence)]
    if not controls["min_p"]:
        # A disabled floor needs no extra vocabulary sort.
        controls.pop("min_p")
    with torch.random.fork_rng(devices=devices):
        torch.default_generator.manual_seed(rng)
        for dev in devices:
            torch.cuda.default_generators[dev].manual_seed(rng)
        return model.generate(**feed,**controls,**options)
