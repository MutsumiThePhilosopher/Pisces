"""How quickly does a random network attenuate introductory event order?

The two histories contain the same two observations in opposite orders. Every
subsequent percept, interval, action and query is identical within a pair. Input
features are synthetic. No labels, learning, action execution or claimed skill.
"""
import hashlib
import json
from pathlib import Path
import statistics

import torch

from .network import Core, State, View


SEEDS = (127, 379, 613, 877, 1103)
LAGS = (1, 4, 8, 16, 32, 64, 128, 256)
MODES = ("full", "equal_memory", "only_memory_differs", "identical")


def pairs(x):
    return x.reshape(len(MODES), -1, 2, *x.shape[1:])


def interventions(x, is_memory):
    # Copy member zero into member one to put the two histories in agreement.
    equal = x[::2].repeat_interleave(2, 0)
    return torch.cat((x, equal if is_memory else x, x if is_memory else equal, equal))


def distance(x):
    a, b = pairs(x).unbind(2)
    return (a - b).flatten(2).square().mean(-1).sqrt()


@torch.inference_mode()
def run(seed, count):
    torch.manual_seed(seed)
    model = Core().eval()
    c = model.c

    def common(*dims, repeats=1):
        x = torch.randn(count, *dims)
        return x.repeat_interleave(2, 0).repeat(repeats, *([1] * len(dims)))

    def observe(state, tokens, action):
        b = len(tokens)
        view = View(tokens, torch.ones(tokens.shape[:2], dtype=torch.bool),
                    torch.zeros(b, c.body), torch.ones(b, c.body, dtype=torch.bool),
                    torch.ones(b, 1, dtype=torch.bool))
        plan = model.predict(state, action, torch.ones(b))
        state = model.observe(plan, view).state
        return model.think(state, torch.empty(b, 0, c.width), torch.empty(b, 0, dtype=torch.bool))

    first = torch.randn(2 * count, 8, c.width)
    second = first.reshape(count, 2, 8, c.width).flip(1).reshape_as(first)
    idle = torch.zeros(2 * count, c.action)
    state = observe(model.initial(2 * count), first, idle)
    state = observe(state, second, idle)
    state = State(*(interventions(x, k == "memory") for k, x in state._asdict().items()))
    m = len(MODES)
    choices = common(4, c.action, repeats=m)
    b = len(choices)
    logged = {}
    for step in range(1, max(LAGS) + 1):
        state = observe(state, common(8, c.width, repeats=m), common(c.action, repeats=m))
        if step not in LAGS:
            continue
        p = model.propose(state, choices, torch.ones(b, 4, dtype=torch.bool), torch.ones(b))
        action = p.logits.softmax(-1)
        left, right = pairs(action).unbind(2)
        metrics = dict(action_tv=(left-right).abs().sum(-1)*.5,
                       prediction_rms=distance(p.forecast.mean.view(b, 4, -1)),
                       recall_rms=distance(p.recall), focus_rms=distance(p.focus),
                       memory_rms=distance(state.memory), workspace_rms=distance(state.workspace))
        for v in metrics.values():
            if not torch.isfinite(v).all() or torch.max(v[-1]) > 1e-6:
                raise RuntimeError("invalid control")
        logged[step] = {mode:{key:vals[j].tolist() for key, vals in metrics.items()}
                        for j, mode in enumerate(MODES)}
    return logged


def report():
    torch.set_num_threads(2)
    count = 8
    runs = [run(seed, count) for seed in SEEDS]
    details = {}
    medians = {}
    for step in LAGS:
        details[step] = {}
        medians[step] = {}
        for mode in MODES:
            keys = runs[0][step][mode].keys()
            values = {k: [r[step][mode][k] for r in runs] for k in keys}
            details[step][mode] = {k: [statistics.median(x) for x in v] for k, v in values.items()}
            medians[step][mode] = {k:statistics.median(sum(v, [])) for k,v in values.items()}
    return dict(source_sha256=hashlib.sha256(Path(__file__).with_name("network.py").read_bytes()).hexdigest(),
                torch=str(torch.__version__), seeds=SEEDS, pairs_per_seed=count, threads=2, updates=0,
                unit="Paired difference in response to order AB vs BA. Medians over random inputs.",
                caveat="Sensitivity only. Neither reliable retention, task competence nor training outcome.",
                medians=medians, medians_by_seed=details)


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
