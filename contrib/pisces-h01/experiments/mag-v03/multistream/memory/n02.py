"""M1 writer, gated residual reader and fixed-size FP32 snapshots."""

import base64
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch
from torch import nn


SCHEMA = 'pisces-mag-m1-state/v1'
WIDTH = 512
BYTES = WIDTH * 4


class RecurrentMemory(nn.Module):
    def __init__(self, hidden_size, update_mode='event'):
        super().__init__()
        if update_mode not in ('event', 'row'):
            raise ValueError('Choose event or row updates.')
        self.update_mode = update_mode
        self.writers = nn.ModuleList(nn.Linear(hidden_size, 128) for _ in range(3))
        self.gru = nn.GRUCell(3 * 128 + 3, WIDTH)
        self.projection = nn.Linear(WIDTH, hidden_size, bias=False)
        self.gate = nn.Linear(hidden_size, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -3)

    def init(self, batch):
        return self.projection.weight.new_zeros(batch, WIDTH)

    def features(self, hidden, visible):
        projected = [torch.tanh(writer(hidden[..., stream, :].float())) * visible[..., stream, None]
                     for stream, writer in enumerate(self.writers)]
        return torch.cat([*projected, visible.float()], dim=-1)

    def advance(self, state, features, visible, valid):
        update = valid & visible[..., 0] if self.update_mode == 'event' else valid
        proposal = self.gru(features, state)
        return torch.where(update[..., None], proposal, state)

    def update(self, state, hidden, visible, valid):
        return self.advance(state, self.features(hidden, visible), visible, valid)

    def scan(self, state, hidden, visible, valid):
        features = self.features(hidden, visible)
        for i in range(hidden.shape[1]):
            state = self.advance(state, features[:, i], visible[:, i], valid[:, i])
        return state

    def read(self, hidden, state):
        hidden32 = hidden.float()
        gate = torch.sigmoid(self.gate(torch.nn.functional.layer_norm(hidden32, (hidden.shape[-1],))))
        values = torch.nn.functional.layer_norm(self.projection(state), (hidden.shape[-1],))
        positions = torch.arange(hidden.shape[1], device=hidden.device)
        use = positions.remainder(3).ne(0)[None, :, None]
        return hidden + (gate * values[:, None, :] * use).to(hidden.dtype)


class MemoryInterface:
    """Attach to the middle decoder block and the actual final normalization."""

    def __init__(self, model, memory):
        self.memory = memory
        self.core = model.get_base_model().model
        self.layer = self.core.layers[(len(self.core.layers) + 1) // 2 - 1]

    @contextmanager
    def reading(self, state):
        hook = self.layer.register_forward_hook(lambda _module, _args, output: self.memory.read(output, state))
        try:
            yield
        finally:
            hook.remove()

    @contextmanager
    def capturing(self):
        values = []

        def capture(_module, _args, output):
            values.append(output)

        hook = self.core.norm.register_forward_hook(capture)
        try:
            yield values
        finally:
            hook.remove()


def export_state(state):
    if state.ndim != 2 or state.shape[1] != WIDTH or state.dtype != torch.float32:
        raise ValueError('M1 state must have shape [batch,512] and dtype float32.')
    if not bool(torch.isfinite(state).all()):
        raise ValueError('M1 state must be finite.')
    cpu = state.detach().cpu().contiguous().numpy().astype('<f4', copy=False)
    return [base64.b64encode(row.tobytes()).decode('ascii') for row in cpu]


def restore_state(records, device):
    if not records:
        raise ValueError('M1 requires a nonempty batch of snapshots.')
    data = bytearray()
    for record in records:
        raw = base64.b64decode(record, validate=True)
        if len(raw) != BYTES:
            raise ValueError('Invalid M1 payload size.')
        data.extend(raw)
    result = torch.frombuffer(data, dtype=torch.float32).reshape(-1, WIDTH).clone().to(device)
    if not bool(torch.isfinite(result).all()):
        raise ValueError('M1 payload contains non-finite values.')
    return result


def envelope(payload, model_id):
    data = base64.b64decode(payload, validate=True)
    if len(data) != BYTES:
        raise ValueError('Invalid M1 payload size.')
    return dict(schema=SCHEMA, shape=[WIDTH], dtype='float32-le', model_id=model_id,
                sha256=hashlib.sha256(data).hexdigest(), payload=payload)


def checked_payload(record, model_id):
    if record != envelope(record['payload'], model_id):
        raise ValueError('M1 snapshot schema, model compatibility or digest mismatch.')
    return record['payload']


def load_weights(directory, hidden_size, baseline_id, device):
    from safetensors.torch import load_file

    directory = Path(directory)
    config = json.loads((directory / 'config.json').read_text(encoding='utf-8'))
    if config['baseline_id'] != baseline_id or config['hidden_size'] != hidden_size or config['width'] != WIDTH:
        raise ValueError('M1 checkpoint is incompatible with the frozen T0 model.')
    memory = RecurrentMemory(hidden_size, config['update_mode']).to(device)
    memory.load_state_dict(load_file(directory / 'memory.safetensors'))
    return memory.eval()
