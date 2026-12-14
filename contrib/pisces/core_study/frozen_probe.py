"""Frozen-state diagnostic on the existing two-activity and interleaving tasks.

Only the reference set supplies class prototypes. No gradient updates, text
models, external memory retrieval or access to the test labels during inference.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from object_memory_replay import fixture, SUBJECTS
from sequence_replay import (dataset, ordered_rule, OPEN_A, DONE_A, OPEN_B, DONE_B,
                             NOISE_A, NOISE_B, WIDTH)
from .network import Core, View


CONFIG = dict(initializations=[263, 811, 1907], reference_pairs=192, test_pairs=64,
              order_reference=70433, order_test=70439, alternate_test=70451,
              item_reference=70457, item_test=70459, filler=70481, objects=4, extra_events=32,
              encoding="fixed independent random 128-vector per visible token",
              probe="nearest class mean by Euclidean distance, conditioned on visible query",
              main="both independent decisions in a pair correct using all six state tensors",
              reference_condition="familiar, no extra events",
              controls=["last frame", "latest work event", "public history rule", "native scores"],
              weights="random and frozen", gradient_steps=0)


@dataclass
class Corpus:
    histories: np.ndarray
    query: np.ndarray
    truth: np.ndarray
    recent: np.ndarray
    oracle: np.ndarray

    def validate(self):
        n = len(self.histories)
        if len(set(map(tuple, self.histories))) != n:
            raise ValueError("duplicate history")
        if n % 2 or not np.array_equal(self.query[::2], self.query[1::2]):
            raise ValueError("unmatched query")
        if not np.all(self.truth[::2] != self.truth[1::2]):
            raise ValueError("identical targets")
        if not np.array_equal(self.oracle, self.truth):
            raise ValueError("unrecoverable")
        x = self.histories
        if not np.array_equal(x[::2,-1], x[1::2,-1]):
            raise ValueError("last frame mismatch")
        if not np.array_equal(np.sort(x[::2],1), np.sort(x[1::2],1)):
            raise ValueError("different multisets")
        return self


def item_truth(history):
    query = history[-1] - 2*SUBJECTS
    return next(int(v % 2) for v in history[-2::-1] if v//2 == query)


def tasks():
    c = CONFIG
    ref, test = c["reference_pairs"], c["test_pairs"]
    length = c["extra_events"]
    rng = np.random.default_rng(c["filler"])
    excluded = set()
    def order(seed, count, alternating):
        x, y, groups = dataset(seed, count, layout="alternating" if alternating else "familiar",
                               novel=False, excluded=excluded)
        excluded.update(map(tuple, x))
        x, y = x[groups == "F03"], y[groups == "F03"].astype(int)
        oracle = np.array([ordered_rule("F03", row) for row in x])
        # With exactly two activities and one unfinished, the last relevant
        # symbol alone is sufficient. This exposes a shortcut in F03.
        last = [next(v for v in row[::-1] if v in (OPEN_A,DONE_A,OPEN_B,DONE_B)) for row in x]
        recent = np.isin(last, (OPEN_B,DONE_A)).astype(int)
        return Corpus(x, np.zeros(len(x),dtype=int), y, recent, oracle).validate()

    seen_events = set()
    def items(seed, count, alternating):
        # Never reuse a visible event history, even for a different final query.
        b = fixture(seed, count*2, c["objects"], interleaved=alternating)
        x = 2 * b.events[:,:,0] + b.events[:,:,1]
        keep = []
        for i in range(0,len(x),2):
            pair = set(map(tuple, x[i:i+2]))
            if not pair & seen_events:
                keep.extend((i,i+1))
                seen_events.update(pair)
            if len(keep) == 2*count:
                break
        if len(keep) != 2*count:
            raise ValueError("not enough distinct pairs")
        x, q = x[keep], b.queries[keep]
        visible = np.column_stack((x, 2*SUBJECTS + q))
        oracle = np.array([item_truth(row) for row in visible])
        return Corpus(visible, q, b.labels[keep].astype(int),
                      x[:,-1] % 2, oracle).validate()

    results = {}
    for name, make, refseed, tstseed in (
        ("order",order,c["order_reference"],c["order_test"]),
        ("objects",items,c["item_reference"],c["item_test"])):
        base = make(refseed, ref, False)
        normal = make(tstseed, test, False)
        other = make(c["alternate_test"] if name=="order" else tstseed+100, test, True)
        if set(map(tuple,base.histories)) & (set(map(tuple,normal.histories)) | set(map(tuple,other.histories))):
            raise ValueError("repeated reference")
        if name == "order":
            noise = np.repeat(rng.choice([NOISE_A,NOISE_B], (test,length)),2,0)
        else:
            noise = np.asarray([rng.choice([v for v in range(SUBJECTS*2) if v//2 != j],length)
                                for j in other.query[::2]]).repeat(2,axis=0)
        x = np.column_stack((other.histories[:,:-1], noise, other.histories[:,-1]))
        recent = other.recent if name=="order" else noise[:,-1] % 2
        recomputed = np.array([ordered_rule("F03", row) if name=="order" else item_truth(row)
                               for row in x])
        delayed = Corpus(x, other.query, other.truth, recent, recomputed).validate()
        results[name] = (base, dict(familiar=normal, interleaved=other, delayed=delayed))
    return results


def encoder_weights(net, seed):
    generator = torch.Generator().manual_seed(8000+seed)
    code = torch.randn(max(WIDTH,3*SUBJECTS), net.c.width, generator=generator)
    options = torch.randn(2,net.c.action,generator=generator)
    return code, options


@torch.inference_mode()
def encode(net, histories, token_bank, options):
    """History-only input. Process each row independently, hiding pair positions."""
    c = net.c
    b = len(histories)
    state = net.initial(b)
    zero = torch.zeros(b, c.action)
    dt = torch.ones(b)
    seen = torch.ones(b,1,dtype=torch.bool)
    empty = torch.empty(b,0,c.width)
    for tok in histories.T:
        plan = net.predict(state, zero, dt)
        view = View(token_bank[torch.as_tensor(tok).long()][:,None],seen,
                    torch.zeros(b,c.body),torch.zeros(b,c.body,dtype=torch.bool),seen)
        state = net.observe(plan, view).state
        state = net.think(state, empty, seen[:,:0])
    choices = net.propose(state, options.expand(b,-1,-1), seen.expand(-1,2), dt)
    parts = {key:x.flatten(1) for key,x in state._asdict().items()}
    parts.update(all_state=torch.cat(tuple(parts.values()),-1), lookup=choices.recall,
                 policy=choices.logits[:,:2])
    return {k:v.numpy() for k,v in parts.items()}


def collect(net, data, code, options):
    # Order does not enter the model. The same chunk size is used for every split.
    rng = np.random.default_rng(72337)
    perm = rng.permutation(len(data.histories))
    chunks = [encode(net,data.histories[p],code,options) for p in np.split(perm,len(perm)//64)]
    return {key:np.concatenate([item[key] for item in chunks])[np.argsort(perm)]
            for key in chunks[0]}


def read(reference, y, q, test, query):
    original, current = reference.astype(np.float64), test.astype(np.float64)
    result = np.zeros(len(test))
    for subject in np.unique(query):
        sel = q == subject
        if not np.any(sel & (y==1)) or not np.any(sel & (y==0)):
            raise ValueError("missing prototype")
        pos, neg = (original[sel & (y==i)].mean(0) for i in (1,0))
        indices = query==subject
        result[indices] = (current[indices] - (pos+neg)*.5) @ (pos-neg)
    return result > 0


def evaluate(pred, y):
    hit = pred==y
    return dict(correct=int(hit.sum()),pairs_correct=int(hit.reshape(-1,2).all(1).sum()),
                both_wrong=int((~hit).reshape(-1,2).all(1).sum()),
                different_choices=int((pred[::2]!=pred[1::2]).sum()))


def run():
    torch.set_num_threads(2)
    suites = tasks()
    results = {}
    for seed in CONFIG["initializations"]:
        torch.manual_seed(seed)
        model = Core().eval().requires_grad_(False)
        before = checksum(model)
        code, options = encoder_weights(model,seed)
        current = {}
        for name,(base,tests) in suites.items():
            ref = collect(model,base,code,options)
            section = {}
            for label,case in tests.items():
                test = collect(model,case,code,options)
                # Final guesses are individual. Test truth is used only below.
                guesses = {part:read(ref[part],base.truth,base.query,features,case.query)
                           for part,features in test.items()}
                guesses.update(last_frame=np.zeros(len(case.truth),dtype=int),
                               latest_work=case.recent,history_rule=case.oracle,
                               native_greater=test["policy"].argmax(1))
                section[label] = {key:evaluate(pred,case.truth) for key,pred in guesses.items()}
            current[name] = section
        if before != checksum(model):
            raise RuntimeError("model changed")
        results[seed] = dict(fingerprint=before, scores=current)
        print("checked", seed, file=sys.stderr, flush=True)
    return dict(protocol=CONFIG, scores=results, torch=str(torch.__version__),
                source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (
                    Path(__file__), Path(__file__).with_name("network.py"),
                    Path("sequence_replay.py"), Path("object_memory_replay.py"))})


def checksum(model):
    h = hashlib.sha256()
    for param in model.parameters():
        h.update(param.detach().numpy().tobytes())
    return h.hexdigest()


if __name__ == "__main__":
    print(json.dumps(run(),indent=2,allow_nan=False))
