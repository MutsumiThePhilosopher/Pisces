"""A recurrent stochastic world model with a shared workspace and an action policy.

This is an offline research candidate. All inputs are already-permitted features.
It cannot request tools, store a transcript, or execute a proposed action.
"""
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Shape:
    width: int = 128
    hidden: int = 512
    thought: int = 256
    action: int = 64
    body: int = 32
    slots: int = 8
    traces: int = 32
    groups: int = 16
    classes: int = 4
    heads: int = 4
    priors: int = 3

    @property
    def codes(self):
        return self.groups * self.classes


class State(NamedTuple):
    recurrent: Tensor
    posterior: Tensor
    workspace: Tensor
    memory: Tensor
    thought: Tensor
    intent: Tensor


class View(NamedTuple):
    patches: Tensor       # [batch, available patches, width], fixed encoder space
    visible: Tensor       # [batch, available patches], bool
    body: Tensor          # [batch, body], standardized measurements
    measured: Tensor      # [batch, body], bool
    covered: Tensor       # [batch, 1], bool, enough visibility to observe absence


class Prediction(NamedTuple):
    origin: State
    hidden: Tensor
    priors: Tensor        # [batch, heads, groups, classes]
    mean: Tensor          # [batch, width + body]
    variance: Tensor
    arrival_logit: Tensor


class Update(NamedTuple):
    state: State
    error: Tensor         # sensory, body, event surprisal (masked)
    known: Tensor         # which of the three were measured
    divergence: Tensor    # posterior vs pooled prior, in nats
    heads_js: Tensor      # disagreement proxy only


class Proposals(NamedTuple):
    focus: Tensor
    recall: Tensor
    logits: Tensor        # last column always means 'no issue'
    forecast: Prediction | None  # flattened candidate axis, no null action


class Branch(NamedTuple):
    hidden: Tensor
    code: Tensor
    mean: Tensor
    arrival_logit: Tensor


def masked(values, valid):
    return torch.where(valid, values, torch.zeros_like(values))


def average(values, valid, dim):
    return masked(values, valid).sum(dim) / valid.sum(dim).clamp_min(1)


def divergence(p, q):
    return (p * (p.clamp_min(1e-8).log() - q.clamp_min(1e-8).log())).sum((-1, -2))


def block(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, outputs))


class Workspace(nn.Module):
    """Fixed-size queries compete for content, then broadcast to downstream readers."""

    def __init__(self, c):
        super().__init__()
        d = c.width
        self.query = nn.Parameter(torch.randn(c.slots, d) * .02)
        self.empty = nn.Parameter(torch.zeros(1, 1, d))
        self.read = nn.MultiheadAttention(d, c.heads, batch_first=True, dropout=0.)
        self.norm = nn.LayerNorm(d)
        self.mix = block(d, d * 4, d)
        self.keep = nn.Linear(2 * d, d)
        self.final = nn.LayerNorm(d)

    def forward(self, old, guide, entries, valid):
        # A null entry prevents undefined softmax for an empty source.
        entries = masked(entries, valid.unsqueeze(-1))
        bank = torch.cat((entries, self.empty.expand(len(entries), -1, -1)), 1)
        padding = F.pad(~valid, (0, 1), value=False)
        query = self.norm(old + self.query + guide.unsqueeze(1))
        new = self.read(query, bank, bank, key_padding_mask=padding, need_weights=False)[0]
        gate = self.keep(torch.cat((query, new), -1)).sigmoid()
        written = torch.lerp(old, new + self.mix(new), gate)
        return self.final(written)


class Core(nn.Module):
    """Shared parameters for sensing, remembering, deliberating and evaluating options."""

    def __init__(self, config=Shape()):
        super().__init__()
        c = self.c = config
        d, h, r, a, k = c.width, c.hidden, c.thought, c.action, c.codes
        y = d + c.body
        # A learned address prior breaks symmetry, without assigning entities to rows.
        self.address = nn.Parameter(torch.randn(c.traces, d) * .02)
        self.remind = nn.Linear(h + k, d)
        self.store = nn.Linear(d, 2 * d + 1)
        self.key = nn.Linear(d, d, bias=False)
        self.rate = nn.Parameter(torch.full((h,), -6.))
        self.step = nn.GRUCell(k + a + d + 1, h)
        self.prior = nn.ModuleList(block(h, d, k) for _ in range(c.priors))
        self.emission = block(h, h, 2 * y + 1)
        self.effect = nn.Parameter(torch.randn(c.groups, c.classes, y) * .04)
        self.guide = nn.Linear(h + r + 2 * d, d)
        self.body_token = nn.Linear(c.body * 2, d)
        self.innovation = nn.Linear(6, d)
        self.workspace = Workspace(c)
        self.evidence = block(h + d, h, k)
        self.content = block(h + k + 2 * d, d * 2, d)
        self.ponder = nn.GRUCell(3 * d, r)
        self.motive = block(2 * d + r, 2 * d, 2 * d)
        self.request = block(2 * d + r, h, 2 * d)
        self.value = block(h + k + r + 2 * d + a + 2 * y + 2, h, 1)
        self.no_issue = nn.Linear(2 * d + r, 1)

    def initial(self, batch=1):
        c = self.c
        zeros = self.address.new_zeros
        return State(zeros(batch, c.hidden),
                     zeros(batch, c.groups, c.classes).fill_(1. / c.classes),
                     zeros(batch, c.slots, c.width), zeros(batch, c.traces, c.width),
                     zeros(batch, c.thought), zeros(batch, c.width))

    def _weights(self, memory, cue):
        keys = self.key(memory) + self.address
        return (F.normalize(keys, dim=-1) * F.normalize(cue, dim=-1)[:, None]).sum(-1).mul(8).softmax(-1)

    def _read(self, state):
        cue = self.remind(torch.cat((state.recurrent, state.posterior.flatten(1)), -1))
        return (self._weights(state.memory, cue).unsqueeze(-1) * state.memory).sum(1)

    def _write(self, old, summary):
        d = self.c.width
        cue, value, gate = self.store(summary).split((d, d, 1), -1)
        rate = self._weights(old, cue) * gate.sigmoid()
        return torch.lerp(old, value.tanh()[:, None], rate.unsqueeze(-1))

    def _advance(self, recurrent, code, memory_read, action, seconds):
        elapsed = seconds.reshape(-1, 1).to(recurrent).clamp_min(0).log1p()
        carry = recurrent * torch.exp(-F.softplus(self.rate) * elapsed)
        x = torch.cat((code.flatten(1), action, memory_read, elapsed), -1)
        h = self.step(x, carry)
        logits = torch.stack([layer(h) for layer in self.prior], 1)
        p = logits.reshape(len(h), self.c.priors, self.c.groups, self.c.classes).softmax(-1)
        return h, p

    def _decode(self, h, probabilities):
        # Exact marginal moments for independent categorical factors and additive
        # emissions. A Gaussian score on those moments is only an approximation.
        y = self.c.width + self.c.body
        base, scale, arrived = self.emission(h).split((y, y, 1), -1)
        terms = torch.einsum('bgk,gky->bgy', probabilities, self.effect)
        second = torch.einsum('bgk,gky->bgy', probabilities, self.effect.square())
        variance = F.softplus(scale) + 1e-4 + (second - terms.square()).clamp_min(0).sum(1)
        return base + terms.sum(1), variance, arrived

    def predict(self, state, action, seconds):
        """Seal a forecast using only the snapshot, an action and a specified horizon."""
        h, p = self._advance(state.recurrent, state.posterior, self._read(state), action, seconds)
        return Prediction(state, h, p, *self._decode(h, p.mean(1)))

    def _compare(self, plan, view):
        d = self.c.width
        seen = view.visible.any(1, keepdim=True)
        live = view.covered | seen
        known = torch.cat((seen, view.measured.any(1, keepdim=True), live), -1)
        scene = average(view.patches, view.visible.unsqueeze(-1), 1)
        target = torch.cat((scene, masked(view.body, view.measured)), -1)
        nll = .5 * (plan.variance.log() + (target - plan.mean).square() / plan.variance
                    + 1.8378770664093453)
        visual = masked(nll[:, :d].mean(-1, keepdim=True), seen)
        body = average(nll[:, d:], view.measured, 1).unsqueeze(-1)
        arrival = F.binary_cross_entropy_with_logits(plan.arrival_logit, seen.float(), reduction='none')
        return torch.cat((visual, body, masked(arrival, live)), -1), known

    def observe(self, plan, view):
        """Consume new evidence after scoring. Time alone never writes a memory."""
        c, s = self.c, plan.origin
        error, known = self._compare(plan, view)
        guide = self.guide(torch.cat((plan.hidden, s.thought, s.intent, self._read(s)), -1))
        body = self.body_token(torch.cat((masked(view.body, view.measured), view.measured.float()), -1))
        error_feature = self.innovation(torch.cat((error.detach().asinh(), known.float()), -1))
        entries = torch.cat((view.patches, body[:, None], error_feature[:, None]), 1)
        present = known.any(1, keepdim=True)
        valid = torch.cat((view.visible, known[:, 1:2], present), 1)
        output = self.workspace(s.workspace, guide, entries, valid)
        w = torch.where(present[:, :, None], output, s.workspace)
        summary = w.mean(1)
        prior = plan.priors.mean(1)
        correction = self.evidence(torch.cat((plan.hidden, summary), -1)).reshape_as(prior)
        updated = (prior.clamp_min(1e-8).log() + correction).softmax(-1)
        z = torch.where(present[:, :, None], updated, prior)
        m = torch.where(present[:, :, None], self._write(s.memory, summary), s.memory)
        now = State(plan.hidden, z, w, m, s.thought, s.intent)
        js = divergence(plan.priors, prior[:, None]).mean(1)
        return Update(now, error, known, divergence(z, prior), js)

    def _broadcast(self, state):
        return self.content(torch.cat((state.recurrent, state.posterior.flatten(1),
                                       state.workspace.mean(1), self._read(state)), -1))

    def think(self, state, recalled, accessible):
        """Route recall and internal proposals without turning them into observations."""
        s = state
        broadcast = self._broadcast(s)
        guide = self.guide(torch.cat((s.recurrent, s.thought, s.intent, self._read(s)), -1))
        private = self.workspace(s.workspace, guide, recalled, accessible).mean(1)
        thought = self.ponder(torch.cat((broadcast, private, s.intent), -1), s.thought)
        change, gate = self.motive(torch.cat((broadcast, private, thought), -1)).chunk(2, -1)
        intent = torch.lerp(s.intent, change.tanh(), gate.sigmoid())
        return s._replace(thought=thought, intent=intent)

    def propose(self, state, options, allowed, seconds):
        """Score supplied low-level affordances. The final choice can always abstain."""
        s = state
        b, n, a = options.shape
        context = torch.cat((self._broadcast(s), s.thought, s.intent), -1)
        focus, recall = self.request(context).chunk(2, -1)
        if n == 0:
            return Proposals(focus, recall, self.no_issue(context), None)
        clean = masked(options, allowed[:, :, None])
        flat = State(*(x.repeat_interleave(n, dim=0) for x in s))
        dt = seconds.reshape(b, 1).expand(b, n).reshape(-1)
        f = self.predict(flat, clean.reshape(b * n, a), dt)
        js = divergence(f.priors, f.priors.mean(1, keepdim=True)).mean(1, keepdim=True)
        features = torch.cat((f.hidden, f.priors.mean(1).flatten(1), context.repeat_interleave(n, 0),
                              clean.flatten(0, 1), f.mean, f.variance.log(), f.arrival_logit, js), -1)
        scores = self.value(features).view(b, n).masked_fill(~allowed, float('-inf'))
        logits = torch.cat((scores, self.no_issue(context)), -1)
        return Proposals(focus, recall, logits, f)

    @torch.no_grad()
    def imagine(self, origin, actions, horizons, generator):
        """Open-loop sampled branches. No observation, policy or evidence-store write."""
        if len(actions) != len(horizons):
            raise ValueError("one horizon per imagined step")
        recurrent, latent = origin.recurrent, origin.posterior
        branch = []
        for action, dt in zip(actions, horizons):
            read = self._read(origin._replace(recurrent=recurrent, posterior=latent))
            recurrent, probs = self._advance(recurrent, latent, read, action, dt)
            p = probs.mean(1)
            idx = torch.multinomial(p.flatten(0, 1), 1, generator=generator)
            latent = F.one_hot(idx.view(p.shape[:2]), self.c.classes).to(p)
            mean, _, logit = self._decode(recurrent, latent)
            branch.append(Branch(recurrent, latent, mean, logit))
        return branch
