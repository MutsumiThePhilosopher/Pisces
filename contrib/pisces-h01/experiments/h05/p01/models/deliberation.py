"""P0.1 query-conditioned/idle semantics, no task data or truth imports.

Foundation owns historical writes; local query work state is temporary.
Recurrent blocks reused, feed-forward control has same computation graph but
untied weights per depth. No external I/O or model APIs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping
import json
from pathlib import Path
import numpy as np

import torch
from torch import nn
from torch import Tensor

from p01_schema import QUERY_DIM as QDIM, NCLASS


def tensor_bytes(t: Tensor) -> int:
    return int(t.numel() * t.element_size())


def persistent_bytes(state: Mapping[str, Tensor]) -> int:
    return sum(tensor_bytes(v) for v in state.values())


def clone_state(state: Mapping[str, Tensor]) -> dict[str, Tensor]:
    # clone intentionally preserves autograd; do not detach trained history.
    return {key: t.clone() for key, t in state.items()}


def _public_elapsed(elapsed, batch: int, ref: Tensor) -> Tensor:
    """Elapsed time is independent from compute budget, same for all controls."""
    t = torch.as_tensor(elapsed, dtype=ref.dtype, device=ref.device)
    if t.ndim == 0:
        t = t.expand(batch)
    if tuple(t.shape) != (batch,) or not torch.isfinite(t).all() or (t < 0).any():
        raise ValueError("invalid public elapsed")
    return torch.stack((torch.log1p(t) / 8.0, torch.tanh(t / 16.0)), dim=-1)


@dataclass(frozen=True)
class QueryState:
    """Numerical snapshot only. No history, truth, identity, or lookup table."""
    persistent: dict[str, Tensor]
    query: Tensor
    clock: Tensor
    workspace: Tensor
    steps: int = 0

    def memory_account(self) -> dict[str, int]:
        # Actual retained tensors. The caller may retain its source snapshot;
        # this query gets its own copy to protect it from accidental mutation.
        p = persistent_bytes(self.persistent)
        w = tensor_bytes(self.query) + tensor_bytes(self.clock) + tensor_bytes(self.workspace)
        return {"persistent_copy_bytes": p,
                "query_workspace_bytes": w,
                "total_query_retained_bytes": p + w,
                "public_tick_counter_64bit_logical_bytes": 8}


class GatedBlock(nn.Module):
    """One gated neural transform; can be shared repeatedly or untied by layer.

    Direct 0-tick readout has already read M; every additional block has
    the same information access, learned query refinement, and MAC count.
    """
    def __init__(self, hidden: int, memory_dim: int):
        super().__init__()
        self.delta = nn.Linear(hidden + QDIM + 2, QDIM)
        self.ih = nn.Linear(QDIM + memory_dim + 2, 3 * hidden)
        self.hh = nn.Linear(hidden, 3 * hidden)

    def forward(self, foundation, memory, q, clock, workspace):
        delta = torch.tanh(self.delta(torch.cat((workspace, q, clock), dim=-1)))
        # Internal continuous query, not a fabricated event or new external q.
        refined = q + delta
        c = foundation.read_features(memory, refined)
        a = self.ih(torch.cat((q, c, clock), dim=-1))
        b = self.hh(workspace)
        xr, xu, xn = a.chunk(3, dim=-1)
        hr, hu, hn = b.chunk(3, dim=-1)
        reset = torch.sigmoid(xr + hr)
        update = torch.sigmoid(xu + hu)
        proposal = torch.tanh(xn + reset * hn)
        return (1.0 - update) * proposal + update * workspace

    def linear_macs(self):
        return sum(layer.in_features * layer.out_features
                   for layer in (self.delta, self.ih, self.hh))


class IdleUpdate(nn.Module):
    """Learned low-rank residual dynamics on persistent numeric state only.

    The state layout derives from the foundation initialize() schema, not
    task-specific slots. No query, answer, truth or history access. Clock-only
    is represented by leaving learned state untouched while passing identical
    elapsed clock features into begin_query.
    """
    def __init__(self, template, hidden=32):
        super().__init__()
        # Static-vector counters (n) are observed event counts; do not evolve
        # them to pretend extra events arrived. All learned neural arrays evolve.
        self.layout = tuple((k, tuple(v.shape[1:]), int(v[0].numel()))
                            for k, v in sorted(template.items()) if k != "n")
        self.dim = sum(n for _, _, n in self.layout)
        if not self.layout or self.dim > 32768:
            raise ValueError("idle state capacity")
        self.project = nn.Linear(self.dim + 4, hidden)
        self.out = nn.Linear(hidden, self.dim)
        # Near identity at initialization, trained gradient may increase update.
        self.gate = nn.Parameter(torch.full((1,), -3.0))

    def flatten(self, s):
        return torch.cat([s[k].reshape(s[k].shape[0], -1)
                          for k, _, _ in self.layout], dim=-1)

    def unflatten(self, s, x):
        # Retain non-neural counter fields unchanged.
        d = dict(s)
        off = 0
        for k, shape, n in self.layout:
            value = x[:, off:off+n].reshape((x.shape[0],) + shape)
            # The foundation's matrix checkpoint contract bounds M to ±4.
            # This is a numeric format constraint, not task-aware addressing.
            d[k] = value.clamp(-4.0, 4.0) if k == "M" else value
            off += n
        return d

    def advance(self, state, elapsed, ticks, *, freeze=False):
        if not isinstance(ticks, int) or not 0 <= ticks <= 16:
            raise ValueError("bounded idle tick budget")
        x = self.flatten(state)
        clock = _public_elapsed(elapsed, x.shape[0], x)
        # Tick budget and elapsed entirely independent. Each tick observes
        # public elapsed/portion but gets neither events nor the future query.
        for i in range(ticks):
            phase = x.new_full((x.shape[0], 1), (i + 1.0) / max(1, ticks))
            dt = clock[:, :1] / max(1, ticks)
            p = torch.tanh(self.project(torch.cat((x, clock, phase, dt), -1)))
            candidate = x + torch.sigmoid(self.gate) * torch.tanh(self.out(p))
            if not freeze:
                x = candidate
        if ticks == 0 or freeze:
            # Exact identity including original state tensor values.
            return clone_state(state)
        return self.unflatten(state, x)


class DeliberationModel(nn.Module):
    """Shared history foundation with distinct local query and idle compute.

    kind='recurrent': one repeatedly reused neural block (0..16 ticks).
    kind='ff': finite untied gated feed-forward stack (0..max_ticks).
    kind='shallow': separately trained direct learned memory decoder (K=0).
    Same K and hidden size give the same read count and per-block operations;
    parameter counts differ and are reported separately.
    """
    def __init__(self, foundation, hidden=64, kind="recurrent", max_ticks=16,
                 idle_hidden=32, freeze_foundation=False):
        super().__init__()
        if not 0 < hidden <= 256 or kind not in ("recurrent", "ff", "shallow") or not 1 <= max_ticks <= 16 or not 1 <= idle_hidden <= 256:
            raise ValueError("research architecture")
        self.foundation = foundation
        self.hidden = int(hidden)
        self.kind = kind
        self.max_ticks = int(max_ticks)
        self.memory_dim = int(foundation.feature_dim)
        self.freeze_foundation = bool(freeze_foundation)
        self.idle_hidden = int(idle_hidden)
        if self.freeze_foundation:
            self.foundation.requires_grad_(False)
        self.init_query = nn.Sequential(nn.Linear(self.memory_dim + QDIM + 2, hidden), nn.Tanh())
        self.head = nn.Linear(hidden + QDIM + 2, NCLASS)
        # If dimensions match, seed the 0-tick path with the exact validated
        # shallow foundation's readout. Thus before further training the
        # advanced core preserves G1/G2 predictions at K=0; equal-information
        # comparisons do not start from a randomly weakened direct decoder.
        self.initial_direct_copy = (
            isinstance(getattr(foundation, "head", None), nn.Sequential)
            and len(foundation.head) == 3
            and isinstance(foundation.head[0], nn.Linear)
            and isinstance(foundation.head[1], nn.Tanh)
            and isinstance(foundation.head[2], nn.Linear)
            and foundation.head[0].in_features == self.memory_dim + QDIM
            and foundation.head[0].out_features == hidden
            and foundation.head[2].in_features == hidden
            and foundation.head[2].out_features == NCLASS
        )
        if self.initial_direct_copy:
            with torch.no_grad():
                self.init_query[0].weight.zero_()
                self.init_query[0].weight[:, :self.memory_dim+QDIM].copy_(foundation.head[0].weight)
                self.init_query[0].bias.copy_(foundation.head[0].bias)
                self.head.weight.zero_()
                self.head.weight[:, :hidden].copy_(foundation.head[2].weight)
                self.head.bias.copy_(foundation.head[2].bias)
        # No recurrent time axes in the FF control: independent layers, finite
        # depth, no shared state across query calls, no unbounded recurrence.
        n = 1 if kind == "recurrent" else (max_ticks if kind == "ff" else 0)
        self.blocks = nn.ModuleList([GatedBlock(hidden, self.memory_dim) for _ in range(n)])
        self.idle = IdleUpdate(foundation.initialize(batch=1), hidden=idle_hidden)

    def initialize(self, *args, **kwargs):
        return self.foundation.initialize(*args, **kwargs)

    def observe(self, state, event):
        # Only visible events from trusted encoder lane.
        return self.foundation.observe(state, event)

    def feedback(self, state, verified_outcome):
        return self.foundation.feedback(state, verified_outcome)

    def advance(self, state, elapsed_active_time, tick_budget, *, freeze=False):
        """No-query idle. No histories, queries, evaluator labels accepted."""
        return self.idle.advance(state, elapsed_active_time, tick_budget, freeze=freeze)

    def begin_query(self, persistent, current_query, *, elapsed_active_time=0) -> QueryState:
        q = torch.as_tensor(current_query, dtype=torch.float32, device="cpu")
        if q.ndim == 1:
            q = q[None, :]
        if q.ndim != 2 or q.shape[-1] != QDIM or not torch.isfinite(q).all():
            raise ValueError("invalid query shape")
        if not persistent or any(v.shape[0] != q.shape[0] for v in persistent.values()):
            raise ValueError("query/state batch mismatch")
        clock = _public_elapsed(elapsed_active_time, q.shape[0], q)
        p = clone_state(persistent)
        # 0 ticks includes a fully legal memory read; stronger than blind output.
        c = self.foundation.read_features(p, q)
        r = self.init_query(torch.cat((c, q, clock), dim=-1))
        return QueryState(p, q.clone(), clock.clone(), r, steps=0)

    def think(self, query_state: QueryState, tick_budget: int, *,
              intervention="none", intervene_at=0, donor: Tensor | None = None) -> QueryState:
        """Execute actual unrolled K transforms. Interventions are evaluator-only.

        Freeze: run all blocks, discard their workspace updates.
        Clear/swap/shuffle: replace actual workspace at a specified relative
        boundary (0..K inclusive); at K occurs immediately before readout with
        no recovery. M and q remain exactly unchanged, allowing measurement
        of the direct role of local workspace and optional recovery.
        """
        if not isinstance(tick_budget, int) or tick_budget < 0 or query_state.steps + tick_budget > self.max_ticks:
            raise ValueError("query tick budget")
        if self.kind == "shallow" and tick_budget:
            raise ValueError("shallow control has exactly zero extra ticks")
        if intervention not in ("none", "freeze", "clear", "swap", "shuffle"):
            raise ValueError("unknown intervention")
        if not 0 <= intervene_at <= tick_budget:
            raise ValueError("intervention boundary")
        r = query_state.workspace
        q, p, clock = query_state.query, query_state.persistent, query_state.clock

        def transform(x):
            if intervention == "clear":
                return torch.zeros_like(x)
            if intervention == "swap":
                if donor is None and x.shape[0] < 2:
                    raise ValueError("swap requires another query workspace")
                z = x.roll(1, 0) if donor is None else donor
                if z.shape != x.shape or z.dtype != x.dtype or z.device != x.device:
                    raise ValueError("donor work state shape")
                return z.clone()
            if intervention == "shuffle":
                # Deterministic coordinate permutation, preserving distribution.
                return x.flip(-1)
            return x

        for i in range(tick_budget):
            if i == intervene_at and intervention in ("clear", "swap", "shuffle"):
                r = transform(r)
            block_index = 0 if self.kind == "recurrent" else query_state.steps + i
            candidate = self.blocks[block_index](self.foundation, p, q, clock, r)
            if intervention != "freeze" or i < intervene_at:
                r = candidate
        if intervene_at == tick_budget and intervention in ("clear", "swap", "shuffle"):
            r = transform(r)
        return QueryState(p, q, clock, r, steps=query_state.steps + tick_budget)

    def readout(self, query_state: QueryState):
        return self.head(torch.cat((query_state.workspace, query_state.query, query_state.clock), -1))

    def readout_tensor(self, persistent, q, ticks=0, elapsed_active_time=0):
        return self.readout(self.think(self.begin_query(persistent, q,
                                                       elapsed_active_time=elapsed_active_time), ticks))

    def checkpoint(self, state, *args, **kwargs):
        """Persist *only* foundation memory; query workspace is ephemeral."""
        return self.foundation.checkpoint(state, *args, **kwargs)

    def restore(self, arrays):
        return self.foundation.restore(arrays)

    def analytical_query_linear_macs(self, k):
        # Excludes foundation's actual learned read and pointwise ops. Recurrent
        # and FF with equal K/dim have exactly same calls and per-block MACs.
        if not 0 <= k <= self.max_ticks:
            raise ValueError("ticks")
        if self.kind == "shallow" and k:
            raise ValueError("shallow")
        recurrent_cost=k*self.blocks[0].linear_macs() if k else 0
        return (self.init_query[0].in_features * self.init_query[0].out_features
                + self.head.in_features * self.head.out_features
                + recurrent_cost)

    def resource_counts(self):
        return {"parameters_total": sum(p.numel() for p in self.parameters()),
                "parameters_foundation": sum(p.numel() for p in self.foundation.parameters()),
                "parameters_query": sum(p.numel() for p in self.init_query.parameters())
                                    + sum(p.numel() for p in self.blocks.parameters())
                                    + sum(p.numel() for p in self.head.parameters()),
                "parameters_idle": sum(p.numel() for p in self.idle.parameters()),
                "initialized_with_foundation_direct_head": self.initial_direct_copy,
                "state_bytes_per_episode": persistent_bytes(self.initialize(batch=1))}


    def export_query_state(self, query_state):
        """Numeric evidence/accounting only; not an authoritative checkpoint."""
        d = {"p_" + k: v.detach().cpu().numpy().copy()
             for k, v in query_state.persistent.items()}
        d.update({k: getattr(query_state, k).detach().cpu().numpy().copy()
                  for k in ("query", "clock", "workspace")})
        return d

    def save(self, path):
        foundation = {k: getattr(self.foundation, k)
                      for k in ("kind", "hidden", "key_dim", "value_dim", "read_hidden")}
        meta = {"format": 1, "foundation": foundation, "kind": self.kind,
                "hidden": self.hidden, "max_ticks": self.max_ticks,
                "idle_hidden": self.idle_hidden,
                "freeze_foundation": self.freeze_foundation}
        arrays = {k: p.detach().cpu().numpy().copy()
                  for k, p in self.state_dict().items()}
        if any(a.dtype != np.float32 or not np.isfinite(a).all() for a in arrays.values()):
            raise ValueError("model tensors must be finite float32")
        arrays["__meta__"] = np.frombuffer(json.dumps(meta, sort_keys=True).encode(), dtype=np.uint8)
        # Save only model architecture/slow weights, never per-episode memory.
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrays)


def load_deliberation(path):
    """Safe numeric model load, architecture reconstructed from bounded metadata."""
    try:
        from models.core import Core
    except ModuleNotFoundError as exc:
        if exc.name not in ("models", "models.core"):
            raise
        from core import Core
    with np.load(path, allow_pickle=False) as z:
        m = z["__meta__"]
        if m.dtype != np.uint8 or m.size > 2048:
            raise ValueError("checkpoint metadata")
        meta = json.loads(m.tobytes())
        expect = {"format", "foundation", "kind", "hidden", "max_ticks",
                  "idle_hidden", "freeze_foundation"}
        if set(meta) != expect or meta.pop("format") != 1:
            raise ValueError("model format")
        foundation = meta.pop("foundation")
        if set(foundation) != {"kind", "hidden", "key_dim", "value_dim", "read_hidden"}:
            raise ValueError("foundation config")
        if not 1 <= int(meta["idle_hidden"]) <= 256:
            raise ValueError("idle hidden")
        model = DeliberationModel(Core(**foundation), **meta)
        tmpl = model.state_dict()
        if set(z.files) - {"__meta__"} != set(tmpl):
            raise ValueError("checkpoint keys")
        new = {}
        for k, v in tmpl.items():
            a = z[k]
            if a.dtype != np.float32 or a.shape != tuple(v.shape) or not np.isfinite(a).all():
                raise ValueError(f"invalid tensor: {k}")
            new[k] = torch.from_numpy(a.copy())
        model.load_state_dict(new, strict=True)
    return model.eval()

# Flat staged N-closed worker uses the same fixed safe loader name.
load_core = load_deliberation
