"""One complete I/T/A row at a time, with a 2 KiB state at segment boundaries."""

import torch
from torch import nn
import torch.nn.functional as F

from ... import pisces_3stream_p0 as p0
from ..n02 import WIDTH, export_state, restore_state


class Memory(nn.Module):
    """Project consumed tokens and inject the previous state into T and A only."""

    def __init__(self, hidden, update):
        super().__init__()
        if update not in ('row', 'event'):
            raise ValueError('Choose row or event updates.')
        self.update_mode = update
        self.writers = nn.ModuleList(nn.Linear(hidden, 128) for _ in range(3))
        self.gates = nn.ModuleList(nn.Linear(hidden, 1) for _ in range(2))
        for gate in self.gates:
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, -3)

    def init(self, batch):
        return self.writers[0].weight.new_zeros(batch, WIDTH)

    def update(self, state, normalized, inputs, valid, silent, *, watch=None):
        projected = torch.cat([writer(normalized[:, i].float())
                               for i, writer in enumerate(self.writers)], dim=-1)
        if watch is not None and projected.requires_grad:
            projected.retain_grad()
            watch.append((projected, normalized.detach()))
        event = inputs[:, 0].ne(silent)
        write = valid & event if self.update_mode == 'event' else valid
        return torch.where(write[:, None], self.advance(state, projected), state)

    def read(self, hidden, state):
        # Rows can be flattened here for the full-prefix audit. Every position
        # has its own earlier state, produced by a causally completed prefix.
        rows = hidden.reshape(-1, 3, hidden.shape[-1])
        streams = rows[:, 1:].float()
        normalized = F.layer_norm(streams, (streams.shape[-1],))
        gates = torch.sigmoid(torch.stack([gate(normalized[:, i])
                                           for i, gate in enumerate(self.gates)], dim=1))
        residual = gates * self.retrieve(normalized, state.reshape(-1, WIDTH))
        changed = rows[:, 1:] + residual.to(rows.dtype)
        return torch.cat([rows[:, :1], changed], dim=1).reshape_as(hidden), gates.squeeze(-1)


class M1(Memory):
    def __init__(self, hidden, update='row'):
        super().__init__(hidden, update)
        self.gru = nn.GRUCell(384, WIDTH)
        self.projection = nn.Linear(WIDTH, hidden, bias=False)

    def advance(self, state, features):
        return self.gru(features, state)

    def retrieve(self, queries, state):
        return self.projection(state)[:, None, :]


class M2(Memory):
    """N03 reader. Empty slots are represented by zero, without an index vector."""

    def __init__(self, hidden, update='row', hard=False):
        super().__init__(hidden, update)
        self.hard = hard
        self.gru = nn.GRUCell(384, 64)
        self.address = nn.Linear(384, 8)
        self.write_query = nn.Linear(384, 64, bias=False)
        self.query = nn.Linear(hidden, 128, bias=False)
        self.keys = nn.Parameter(torch.empty(8, 64, 128))
        self.values = nn.Parameter(torch.empty(8, 64, 128))
        nn.init.normal_(self.keys, std=64**-0.5)
        nn.init.normal_(self.values, std=64**-0.5)
        self.output = nn.Linear(128, hidden, bias=False)

    def advance(self, state, features):
        slots = state.view(-1, 8, 64)
        content = (slots * self.write_query(features)[:, None]).sum(-1) / 8
        weights = (self.address(features) + content).softmax(-1)
        if self.hard:
            chosen = F.one_hot(weights.argmax(-1), 8).float()
            # Straight-through estimator for single-slot addressing.
            weights = chosen + (weights - weights.detach())
        repeated = features[:, None].expand(-1, 8, -1).reshape(-1, 384)
        candidates = self.gru(repeated, slots.reshape(-1, 64)).view_as(slots)
        return torch.lerp(slots, candidates, weights[..., None]).reshape(-1, WIDTH)

    def retrieve(self, queries, state):
        slots = state.view(-1, 8, 64)
        occupied = slots.ne(0).any(-1)
        query = self.query(queries).view(-1, 2, 4, 32).transpose(1, 2)
        keys = torch.einsum('bsd,sdh->bsh', slots, self.keys).view(-1, 8, 4, 32)
        values = torch.einsum('bsd,sdh->bsh', slots, self.values).view(-1, 8, 4, 32)
        scores = query @ keys.permute(0, 2, 3, 1) / (32**0.5)
        mask = occupied[:, None, None, :]
        # A finite sentinel keeps an all-empty softmax differentiable.
        weights = scores.masked_fill(~mask, torch.finfo(scores.dtype).min).softmax(-1) * mask
        result = weights @ values.transpose(1, 2)
        return self.output(result.transpose(1, 2).reshape(-1, 2, 128))


class Engine:
    """Frozen Qwen/T0 and trainable memory. A reset drops all prior KV and positions."""

    def __init__(self, model, channel, tok, device, kind='m1', update='row'):
        if kind not in ('m1', 'm2', 'm2-hard'):
            raise ValueError('Unknown memory type.')
        self.device = torch.device(device)
        self.model = model.eval().requires_grad_(False)
        self.channel = channel.eval().requires_grad_(False)
        self.tok = tok
        self.kind = kind
        self.cache_kw = p0.cache_argument(model)
        base = model.get_base_model() if hasattr(model, 'get_base_model') else model
        self.core = base.model
        self.head = base.get_output_embeddings()
        hidden = self.core.config.hidden_size
        self.layer_number = (len(self.core.layers) + 1) // 2
        self.layer = self.core.layers[self.layer_number - 1]
        self.memory = M1(hidden, update) if kind == 'm1' else M2(hidden, update, hard=kind == 'm2-hard')
        self.memory.to(device=device, dtype=torch.float32)
        self.streams = torch.arange(3, device=self.device)
        self.peers = self.streams[:, None] != self.streams[None, :]
        self.reset(1)

    def reset(self, batch, payloads=None, enabled=True, freeze=False):
        if batch < 1 or (payloads is not None and len(payloads) != batch):
            raise ValueError('Invalid memory batch size.')
        if not enabled and payloads is not None:
            raise ValueError('Cannot supply a state to the bypassed model.')
        self.enabled = enabled
        self.freeze = freeze
        self.past = None
        self.index = 0
        self.state = self.memory.init(batch) if payloads is None else restore_state(payloads, self.device)
        self.positions = torch.zeros(batch, dtype=torch.long, device=self.device)
        self.live_rows = torch.empty((batch, 0), dtype=torch.bool, device=self.device)

    def export(self):
        if not self.enabled:
            raise ValueError('Bypassed memory has no snapshot.')
        return export_state(self.state)

    def forward_row(self, row, step, past, state, positions=None, live_rows=None):
        """Return final normalized hidden states before publishing any state changes."""
        base = self.model.get_input_embeddings()(row)
        embeds = base + self.channel(self.streams).to(base.dtype)[None]
        batch = 1 if live_rows is None else len(row)
        mask = base.new_zeros(batch, 1, 3, 3 * (step + 1))
        mask[..., -3:].masked_fill_(self.peers, float('-inf'))
        if live_rows is not None and step:
            mask[..., :-3].masked_fill_(~live_rows.repeat_interleave(3, dim=1)[:, None, None], float('-inf'))
        times = torch.full_like(row, step) if positions is None else positions[:, None].expand_as(row)
        gates = None

        def inject(module, args, output):
            nonlocal gates
            result, gates = self.memory.read(output, state)
            return result

        hook = self.layer.register_forward_hook(inject) if state is not None else None
        try:
            result = self.core(inputs_embeds=embeds, attention_mask=mask, position_ids=times,
                               use_cache=True, **{self.cache_kw: past})
        finally:
            if hook is not None:
                hook.remove()
        return result.last_hidden_state, getattr(result, self.cache_kw), gates

    @torch.inference_mode()
    def logits(self, rows, valid=None):
        grid = torch.as_tensor(rows, dtype=torch.long, device=self.device)
        batch = self.state.shape[0]
        if grid.shape != (batch, 3):
            raise ValueError('Expected one I/T/A triple per sample.')
        if valid is None:
            valid = torch.ones(batch, device=self.device, dtype=torch.bool)
        else:
            valid = torch.as_tensor(valid, device=self.device, dtype=torch.bool)
            if valid.shape != (batch,):
                raise ValueError('Validity mask must have one entry per sample.')
        prior = self.state if self.enabled else None
        hidden, self.past, _ = self.forward_row(grid, self.index, self.past, prior,
                                                self.positions, self.live_rows)
        if self.enabled and not self.freeze:
            self.state = self.memory.update(prior, hidden, grid, valid, self.tok.eos_token_id)
        # Mask every padded KV row on all future calls, including after resumption.
        self.positions = self.positions + valid
        self.live_rows = torch.cat((self.live_rows, valid[:, None]), dim=1)
        self.index += 1
        return self.head(hidden[:, 1:])

    def consume(self, rows, valid=None):
        return self.logits(rows, valid).argmax(-1).tolist()
