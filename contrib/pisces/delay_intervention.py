"""Move the same training clutter across the task and probe a frozen state."""

from hashlib import sha256
import json
import time

import numpy as np

from gru import GRU
from iteration_replay import ENCODER, MACS, STEPS, features, fitted, iterate
from sequence_replay import EPOCHS, NOISE_A, NOISE_C, PAIRS, SEEDS, UNITS, WIDTH, dataset, measures


def augment(streams, seed, length, prefix=False):
    noise = np.random.default_rng(seed).integers(NOISE_A, NOISE_C+1,
                size=(len(streams)//2,length), dtype=np.int8).repeat(2, axis=0)
    cut = 0 if prefix else streams.shape[1]-STEPS
    return np.concatenate((streams[:,:cut],noise,streams[:,cut:]), axis=1)


def mixed_delay(streams, seed):
    # Keep the exact token inventory and length per example. Split each
    # pair's eight distractors across the prefix and suffix boundaries.
    padded = augment(streams,seed,8,True)
    delays = np.random.default_rng(1612).integers(0,9,len(streams)//2).repeat(2)
    for row, delay in zip(padded,delays):
        if delay:
            row[8-delay:-STEPS] = np.roll(row[8-delay:-STEPS],-delay)
    return padded


def corpora():
    train, labels, _ = dataset(328,64)
    excluded = set(map(tuple, train))
    for seed, layout, novel in ((338,"familiar",False),(346,"alternating",True)):
        old = dataset(seed, PAIRS,layout=layout,novel=novel,excluded=excluded)
        excluded.update(map(tuple,old[0]))
    tests = {}
    for name, seed in (("original",903), ("fresh",1723)):
        base, y, groups = dataset(seed, PAIRS, layout="alternating",novel=True,excluded=excluded)
        excluded.update(map(tuple,base))
        for delay in ((16,) if name == "original" else (0,4,8,16,32)):
            padded = augment(base,seed+1,16 if name=="original" else 32)
            tests[f"{name}-{delay}"] = (np.concatenate(
                (padded[:,:base.shape[1]-STEPS+delay],base[:,-STEPS:]),axis=1),y,groups)
    training = {"short":train, "prefix":augment(train,1611,8,True),"suffix":augment(train,1611,8),
                "mixed":mixed_delay(train,1611)}
    return training, labels, tests


def compare(seed, streams, labels, tests):
    model = GRU(WIDTH,UNITS,seed)
    model.fit(ENCODER[streams],labels,seed=seed,epochs=EPOCHS)
    def encode(x):
        return model.forward(ENCODER[x[:,:-STEPS]])[0]

    train = encode(streams)
    width = (MACS-UNITS)//(2*UNITS)
    linear = fitted(train,labels,lambda x:x)
    feed = fitted(train,labels,features(width,seed))
    results = {}
    for name,(x,y,groups) in tests.items():
        state = encode(x)
        final = iterate(model,state)
        choices = dict(frozen=model.probability(state)>=.5, refit=linear(state),
                       same_macs=feed(state), iterate=model.probability(final)>=.5)
        def separation(hidden):
            distance = np.linalg.norm(hidden[::2]-hidden[1::2],axis=1)
            return dict(median_l2=round(float(np.median(distance)),7), identical=int(sum(distance==0)))
        rows = {k:dict(errors=np.flatnonzero(pred!=y).tolist(),score=measures(pred,y,groups))
                for k,pred in choices.items()}
        results[name] = dict(before=separation(state),after=separation(final),arms=rows)
    return results


def run():
    training, labels, tests = corpora()
    cases = {**training, **{k:v[0] for k,v in tests.items()}}
    result = dict(hashes={k:sha256(x.tobytes()).hexdigest() for k,x in cases.items()},
                  seeds=list(SEEDS), epochs=EPOCHS, batch=4*PAIRS, dense_macs=MACS, results={})
    for name, streams in training.items():
        result["results"][name] = [compare(seed,streams,labels,tests) for seed in SEEDS]
    return result


if __name__ == "__main__":
    import sys
    start = time.process_time()
    print(json.dumps(run(),separators=(",",":")))
    print("cpu_seconds",round(time.process_time()-start,3),file=sys.stderr)
