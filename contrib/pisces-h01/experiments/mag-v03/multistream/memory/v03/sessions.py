"""Run isolated SQLite sessions in CPU workers. The policy only consumes row IDs."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import time


class Desktops:
    def __init__(self, tok):
        self.tok = tok
        self.sessions = []

    def start(self, specs):
        from .environment import Session
        self.close()
        for spec in specs:
            self.sessions.append(Session(self.tok, **spec))
        return [(session.begin(), session.length) for session in self.sessions]

    def step(self, predictions):
        return [session.step(*prediction) if prediction is not None else None
                for session, prediction in zip(self.sessions, predictions, strict=True)]

    def finish(self, _):
        try:
            return [session.finish() for session in self.sessions]
        finally:
            self.close()

    def close(self, _=None):
        for session in self.sessions:
            session.close()
        self.sessions.clear()
        return []


def _initialize():
    global _desktops
    from .baseline import tokenizer
    _desktops = Desktops(tokenizer())


def _dispatch(method, args):
    before = time.perf_counter()
    results = getattr(_desktops, method)(args)
    return results, time.perf_counter() - before


class Workers:
    """One dedicated executor per shard keeps each open connection in its creator."""

    def __init__(self, tok, count):
        self.local = Desktops(tok)
        self.pools = [ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                                          initializer=_initialize) for _ in range(count)]
        self.shards = []
        self.worker_seconds = 0
        self.wait_seconds = 0

    def call(self, method, items):
        if method == "start":
            width = min(len(items), len(self.pools) or 1)
            self.shards = [range(i, len(items), width) for i in range(width)]
        before = time.perf_counter()
        if not self.pools:
            values = getattr(self.local, method)(items)
            self.worker_seconds += time.perf_counter() - before
            return values
        requests = []
        for pool, indices in zip(self.pools, self.shards):
            args = None if items is None else [items[i] for i in indices]
            requests.append(pool.submit(_dispatch, method, args))
        result = [None] * sum(map(len, self.shards))
        longest = 0
        for request, indices in zip(requests, self.shards, strict=True):
            values, duration = request.result()
            self.worker_seconds += duration
            longest = max(duration, longest)
            if method != "close":
                for i, value in zip(indices, values, strict=True):
                    result[i] = value
        self.wait_seconds += max(0, time.perf_counter() - before - longest)
        return result

    def close(self):
        self.local.close()
        for pool in self.pools:
            pool.shutdown(wait=True, cancel_futures=True)


def run_batch(engine, workers, specs, cutoff, payloads=None, *, enabled=False, freeze=False):
    """Padding occurs only after the last real row. Consume that row before export."""
    cutoff.check()
    started = time.perf_counter()
    cpu = workers.worker_seconds
    wait = workers.wait_seconds
    initial = workers.call("start", specs)
    rows, lengths = map(list, zip(*initial))
    size = len(rows)
    engine.reset(size, payloads=payloads, enabled=enabled, freeze=freeze)
    gpu = 0.0
    silent = [workers.local.tok.eos_token_id] * 3
    times = [None] * size
    for index in range(max(lengths) + 1):
        cutoff.check()
        valid = [index <= n for n in lengths]
        before = time.perf_counter()
        predictions = engine.consume(rows, valid=valid)
        gpu += time.perf_counter() - before
        for i, n in enumerate(lengths):
            if index == n:
                times[i] = time.perf_counter() - started
        if index == max(lengths):
            break
        actions = [pred if index < n else None for pred, n in zip(predictions, lengths, strict=True)]
        result = workers.call("step", actions)
        rows = [row if row is not None else silent for row in result]
    states = engine.export() if enabled else [None] * size
    records = workers.call("finish", None)
    elapsed = time.perf_counter() - started
    for record, latency in zip(records, times, strict=True):
        record["session_seconds"] = latency
    return records, states, dict(seconds=elapsed, policy_seconds=gpu,
                                 worker_seconds=workers.worker_seconds - cpu,
                                 queue_seconds=workers.wait_seconds - wait,
                                 rows=sum(lengths) + size, sessions=size)
