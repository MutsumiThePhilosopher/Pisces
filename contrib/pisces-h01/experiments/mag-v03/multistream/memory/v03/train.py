"""Teacher-forced MAG training with intact writer gradients across KV resets."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as recompute
from transformers import DynamicCache

from ..n02 import WIDTH


class WriterGradientError(RuntimeError):
    """The query objective no longer reaches the assignment segment."""


@dataclass
class Sample:
    # A history segment contains either I tokens or consumed [I, T, A] rows.
    # Every query starts with the desk's actual initial row.
    history: list[list[int] | list[list[int]]]
    query: list[list[int]]
    thought: bool = False

    @property
    def positions(self):
        return (len(self.query) - 1) * (2 if self.thought else 1)


def _pack(segments, silent, device):
    length = max(map(len, segments))
    grid = torch.full((len(segments), length, 3), silent, dtype=torch.long)
    for index, segment in enumerate(segments):
        tokens = torch.as_tensor(segment, dtype=torch.long)
        if tokens.ndim == 1:
            grid[index, :len(segment), 0] = tokens
        elif tokens.shape == (len(segment), 3):
            grid[index, :len(segment)] = tokens
        else:
            raise ValueError('A segment must contain either I tokens or complete I/T/A rows.')
    valid = torch.arange(length)[None, :] < torch.tensor(list(map(len, segments)))[:, None]
    return grid.to(device), valid.to(device)


def _segment(engine, state, segments, checkpoint, *, watch=None, thought=None, cutoff=None):
    """One fresh KV per segment. Restart each replay chunk from immutable KV tensors."""
    silent = engine.tok.eos_token_id
    grid, valid = _pack(segments, silent, engine.device)
    count = grid.shape[1] - int(thought is not None)
    if count < 1:
        raise ValueError('Empty segment or query without a next row.')
    first_event = None
    if watch is not None:
        events = grid[:, :, 0].ne(silent).any(0).nonzero()
        if not len(events):
            raise ValueError('Assignment segment has no visible input.')
        first_event = int(events[0, 0])
    use_thought = thought is not None and any(thought)
    if use_thought:
        thought_mask = torch.tensor(thought, device=engine.device, dtype=torch.bool)

    def chunk(initial, prior_kv, start, end, observe):
        if cutoff is not None:
            cutoff.check()
        # DynamicCache.update replaces its own slots. Reconstruct the container
        # on recomputation, without detaching any earlier key or value tensors.
        cache = DynamicCache(prior_kv) if prior_kv else None
        current = initial
        loss = initial.new_zeros(())
        gate_sum = initial.new_zeros(2)
        for step in range(start, end):
            row = grid[:, step]
            hidden, cache, gates = engine.forward_row(row, step, cache, current)
            eligible = valid[:, step if thought is None else step + 1, None]
            gate_sum = gate_sum + (gates.detach() * eligible).sum(0)
            current = engine.memory.update(current, hidden, row, valid[:, step], silent,
                                           watch=watch if observe and step == first_event else None)
            if thought is None:
                continue
            # The logits at step t predict only t+1. Zero-weight padding can
            # appear only at the tail, so no later loss sees it as a KV input.
            first_column = 1 if use_thought else 2
            targets = grid[:, step + 1, first_column:]
            logits = engine.head(hidden[:, first_column:])
            ce = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(),
                                 reduction='none').reshape_as(targets)
            weights = torch.where(targets == silent, 0.1, 1.0)
            if use_thought:
                weights[:, 0] = torch.where(targets[:, 0] == silent, 0.1, 0.3) * thought_mask
            loss = loss + (ce * weights * valid[:, step + 1, None]).sum()
        next_kv = tuple((layer.keys, layer.values) for layer in cache.layers) if end < count else ()
        return current, next_kv, loss, gate_sum

    total = state.new_zeros(())
    gate_total = state.new_zeros(2)
    past = ()
    start = 0
    while start < count:
        observe = first_event is not None and start <= first_event
        end = first_event + 1 if observe else min(count, start + 8)
        if checkpoint and not observe:
            state, past, loss, gates = recompute(chunk, state, past, start, end, False,
                                                  use_reentrant=False, preserve_rng_state=False)
        else:
            state, past, loss, gates = chunk(state, past, start, end, observe)
        total = total + loss
        gate_total = gate_total + gates
        start = end
    return state, total, gate_total, sum(map(len, segments)) - (len(segments) if thought is not None else 0)


def _first_gradient(watch):
    if len(watch) != 1 or watch[0][0].grad is None:
        raise WriterGradientError('The first assignment projection is disconnected from the action loss.')
    projected, normalized = watch[0]
    # These are the three linear weight gradients for that first write alone,
    # before contributions from other rows are added to the shared parameters.
    derivative = projected.grad.view(len(projected), 3, 128).transpose(0, 1)
    local = torch.bmm(derivative.transpose(1, 2), normalized.float().transpose(0, 1))
    norm = float(local.double().norm())
    if not np.isfinite(norm) or norm == 0:
        raise WriterGradientError('Zero or non-finite gradient at the first assignment projection.')
    return norm


def _signature(engine):
    return dict(kind=engine.kind, update=engine.memory.update_mode,
                hidden=engine.core.config.hidden_size, layer=engine.layer_number, width=WIDTH)


def _config(config):
    return json.loads(json.dumps(config, sort_keys=True, allow_nan=False, default=str))


def load_memory(engine, path, config=None):
    record = torch.load(path, map_location='cpu', weights_only=True)
    if record['schema'] != 'pisces-mag-v03/1' or record['architecture'] != _signature(engine):
        raise ValueError('Incompatible MAG checkpoint.')
    if config is not None and record['config'] != _config(config):
        raise ValueError('Checkpoint configuration mismatch.')
    if any(not torch.isfinite(tensor).all() for tensor in record['memory'].values()):
        raise ValueError('Non-finite memory parameters.')
    engine.memory.load_state_dict(record['memory'], strict=True)
    engine.reset(1)
    return record


class Trainer:
    def __init__(self, engine, lr=3e-4, seed=17, microbatch=1, checkpoint=True, cutoff=None):
        if microbatch < 1 or lr <= 0:
            raise ValueError('Microbatch and learning rate must be positive.')
        self.engine = engine
        self.microbatch = microbatch
        self.checkpoint = checkpoint
        self.cutoff = cutoff
        self.step = 0
        self.seed = seed
        self.optimizer = torch.optim.AdamW(engine.memory.parameters(), lr=lr)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    def _sync(self):
        if self.engine.device.type == 'cuda':
            torch.cuda.synchronize(self.engine.device)

    def update(self, samples, *, detach_writer=False):
        if not samples or any(not sample.history or len(sample.query) < 2 for sample in samples):
            raise ValueError('Training requires history and a next-row query for each sample.')
        self._sync()
        started = time.perf_counter()
        forward_seconds = backward_seconds = 0.0
        engine = self.engine
        engine.reset(1)
        memory = engine.memory
        self.optimizer.zero_grad(set_to_none=True)
        positions = sum(sample.positions for sample in samples)
        gate_total = memory.init(1).new_zeros(2)
        rows = 0
        total_loss = state_norm = 0.0
        first_gradients = []
        for start in range(0, len(samples), self.microbatch):
            batch = samples[start:start + self.microbatch]
            state = memory.init(len(batch))
            watch = []
            before = time.perf_counter()
            for idx in range(max(len(sample.history) for sample in batch)):
                segments = [s.history[idx] if idx < len(s.history) else [] for s in batch]
                state, _, gates, count = _segment(engine, state, segments, self.checkpoint,
                                                   watch=watch if idx == 0 else None, cutoff=self.cutoff)
                gate_total += gates
                rows += count
            state_norm += float(state.detach().norm(dim=1).sum())
            if detach_writer:
                state = state.detach()
            _, loss, gates, count = _segment(engine, state, [sample.query for sample in batch],
                                             self.checkpoint, thought=[sample.thought for sample in batch],
                                             cutoff=self.cutoff)
            loss = loss / positions
            gate_total += gates
            rows += count
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite query loss.')
            self._sync()
            middle = time.perf_counter()
            if not loss.requires_grad:
                raise WriterGradientError('The complete query is disconnected from the writer.')
            loss.backward()
            self._sync()
            forward_seconds += middle - before
            backward_seconds += time.perf_counter() - middle
            first_gradients.append(_first_gradient(watch))
            total_loss += float(loss.detach())
        writer_grad = float(memory.writers[0].weight.grad.norm())
        grad_norm = float(nn.utils.clip_grad_norm_(memory.parameters(), 1.0, error_if_nonfinite=True))
        if self.cutoff is not None:
            self.cutoff.check()
        self.optimizer.step()
        self.step += 1
        self._sync()
        elapsed = time.perf_counter() - started
        return dict(step=self.step, loss=total_loss, rows=rows, positions=positions, samples=len(samples),
                    microbatch=self.microbatch, first_writer_grad=min(first_gradients),
                    writer_grad=writer_grad, grad_norm=grad_norm, state_norm=state_norm / len(samples),
                    gates=(gate_total / rows).tolist(), seconds=elapsed, rows_per_second=rows / elapsed,
                    forward_seconds=forward_seconds, backward_seconds=backward_seconds,
                    activation_checkpointing=self.checkpoint, truncated=False, auxiliary_loss=0.0)

    def save(self, path, config):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        numpy_rng = np.random.get_state()
        state = dict(schema='pisces-mag-v03/1', architecture=_signature(self.engine),
                     memory=self.engine.memory.state_dict(), optimizer=self.optimizer.state_dict(),
                     step=self.step, seed=self.seed, config=_config(config),
                     python_rng=random.getstate(), torch_rng=torch.get_rng_state(),
                     numpy_rng=(numpy_rng[0], numpy_rng[1].tolist(), *numpy_rng[2:]),
                     cuda_rng=torch.cuda.get_rng_state_all() if self.engine.device.type == 'cuda' else [])
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix='.tmp') as handle:
            pending = Path(handle.name)
            try:
                torch.save(state, handle)
                handle.flush()
                os.fsync(handle.fileno())
            except BaseException:
                handle.close()
                pending.unlink(missing_ok=True)
                raise
        try:
            os.replace(pending, path)
        finally:
            pending.unlink(missing_ok=True)

    def load(self, path, config):
        saved = load_memory(self.engine, path, config)
        self.optimizer.load_state_dict(saved['optimizer'])
        self.step = saved['step']
        self.seed = saved['seed']
        random.setstate(saved['python_rng'])
        np.random.set_state(saved['numpy_rng'])
        torch.set_rng_state(saved['torch_rng'])
        if self.engine.device.type == 'cuda' and saved['cuda_rng']:
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
        return self.step


class StructuredProjector(nn.Module):
    """Diagnostic only. Map known fields into the same frozen memory reader."""

    def __init__(self, dim):
        super().__init__()
        self.linear = nn.Linear(dim, WIDTH)

    def forward(self, features):
        return torch.tanh(self.linear(features.float()))


def fit_projection(engine, projector, inputs, samples, lr=3e-4, microbatch=1, optimizer=None, cutoff=None):
    if not samples or len(samples) != len(inputs) or microbatch < 1:
        raise ValueError('Need a structured vector per query.')
    optimizer = optimizer or torch.optim.AdamW(projector.parameters(), lr=lr)
    optimizer.zero_grad(set_to_none=True)
    positions = sum(sample.positions for sample in samples)
    total = 0.0
    previous = [parameter.requires_grad for parameter in engine.memory.parameters()]
    engine.memory.requires_grad_(False)
    try:
        for start in range(0, len(samples), microbatch):
            batch = samples[start:start + microbatch]
            vectors = torch.as_tensor(inputs[start:start + microbatch], device=engine.device)
            state = projector(vectors)
            _, loss, _, _ = _segment(engine, state, [sample.query for sample in batch], True,
                                      thought=[sample.thought for sample in batch], cutoff=cutoff)
            loss = loss / positions
            loss.backward()
            total += float(loss.detach())
        nn.utils.clip_grad_norm_(projector.parameters(), 1.0, error_if_nonfinite=True)
        if cutoff is not None:
            cutoff.check()
        optimizer.step()
    finally:
        for parameter, trainable in zip(engine.memory.parameters(), previous):
            parameter.requires_grad_(trainable)
    return total
