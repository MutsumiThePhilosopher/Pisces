"""Reuse the pinned P0 process, seccomp policy and numeric wire codec."""
from contextlib import contextmanager
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
HARNESS = ROOT.parents[1] / "contrib/pisces-h01/experiments/h05/harness"
sys.path.insert(0, str(HARNESS))
from codec import digest, pack, unpack
from harness import ClosedChannel, filehash


class ClosedAdapter:
    def __init__(self, path, model, core, *, width, classes, state_bytes):
        self.core = core
        self.scope = "ni_pilot"
        core_hash = filehash(path)
        profile = digest({"core": core_hash, "dependencies": {}})
        self.metadata = dict(model_sha256=filehash(model), profile_sha256=profile,
                             scope=self.scope, max_bytes=state_bytes)
        self.boot = dict(core_path=path, model_path=model, core_sha256=core_hash,
                         model_sha256=self.metadata["model_sha256"], profile_sha256=profile,
                         scope=self.scope, max_state_bytes=state_bytes, query_width=width,
                         classes=classes, ticks=0, elapsed=0, timeout=30)

    @contextmanager
    def open(self):
        channel = ClosedChannel(**self.boot)
        try:
            yield channel
        finally:
            channel.close()

    def checkpoint(self, state, events):
        return pack(self.core.checkpoint(state), watermark=events, tick=0, **self.metadata)

    def restore(self, checkpoint):
        arrays, _, _ = unpack(checkpoint, **self.metadata)
        return self.core.restore(arrays)

    def score(self, channel, checkpoint, reveal, *, ready_ns=None):
        queries = []

        def after_restore():
            query = reveal()
            queries.append(query)
            return query

        trace = channel.run(checkpoint, after_restore)
        if not trace["query_after_seal"]:
            raise RuntimeError("query was revealed before sealed restore")
        if ready_ns is not None and trace["sealed"]["sealed_wall_ns"] > ready_ns:
            raise RuntimeError("the worker was not sealed before history generation")
        if trace["result"]["state_sha_after"] != digest(checkpoint["payload"]["numeric"]):
            raise RuntimeError("readout modified persistent state")
        logits = trace["result"]["logits"]
        local = self.core.readout(self.restore(checkpoint), queries[0]).reshape(-1)
        np.testing.assert_allclose(logits, local, rtol=1e-6, atol=1e-7)
        return logits, trace


def percentiles(samples):
    return dict(zip(("p50", "p95", "p99"), np.percentile(samples, [50, 95, 99]).tolist()))
