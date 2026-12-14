"""Line protocol inside the reading test. No scoring files are mounted."""
import json
from pathlib import Path
import socket
import sys
import time

import numpy as np
import torch

from reading_net import Acting, FAMILIES, train
from reading_policy import Budget, LocalRegression, Simple, fit_simple


def emit(data):
    print(json.dumps(data, separators=(",", ":"), allow_nan=False), flush=True)


def receive():
    return json.loads(sys.stdin.readline())


def models(traces, seed, epochs, shortcuts):
    if shortcuts:
        threshold, scale = fit_simple(traces)
        yield "first", lambda: Simple("first"), {}
        yield "thin", lambda: Simple("thin", 3), {}
        yield "area", lambda: Simple("area", threshold, scale), dict(threshold=threshold, scale=scale)
        yield "area_full", lambda: Simple("area", threshold, 2), dict(threshold=threshold)
        simple = LocalRegression(traces)
        yield "neighbors", lambda: simple, {}
    for family in FAMILIES:
        start = time.process_time_ns()
        model, stats = train(traces, family, seed, epochs=epochs)
        stats["train_us"] = (time.process_time_ns()-start)//1000
        yield family, lambda: Acting(model), stats
        yield family+"-mute", lambda: Acting(model, "mute"), {}
        if family != "direct":
            yield family+"-free", lambda: Acting(model, "free"), {}
        if family == "discrete":
            yield family+"-uniform", lambda: Acting(model, "uniform"), {}


def exercise(create):
    agent, budget = create(), Budget()
    cpu_ns = 0
    while True:
        sample = receive()
        if sample is None:
            break
        delta, features = sample
        start = time.process_time_ns()
        action, forecast = agent.decide(np.asarray(features, np.float32), budget.advance(delta))
        budget.spend(action)
        cpu_ns += time.process_time_ns()-start
        emit([action, forecast])
        revealed = receive()
        start = time.process_time_ns()
        agent.feedback(action, np.asarray(revealed, np.float32))
        cpu_ns += time.process_time_ns()-start
    emit(dict(policy_us=cpu_ns//1000))


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = receive()
    emit(dict(scope=[name for _, name in socket.if_nameindex()],
              visible=[p for p in ("/workspace", "/test", "/labels") if Path(p).exists()],
              torch=torch.__version__, numpy=np.__version__))
    for i, seed in enumerate(config["seeds"]):
        for name, create, details in models(config["train"], seed, config["epochs"], not i):
            emit(dict(seed=seed, name=name, details=details))
            for _ in range(config["sessions"]):
                exercise(create)
    emit(None)


if __name__ == "__main__":
    main()
