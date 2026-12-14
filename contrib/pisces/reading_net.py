"""Small CPU recurrent models for the paired desktop reading experiment.

All four families see the same current texture, preceding chosen read and
legal choices. Training uses the measured branches, never notification labels.
The optional dependency is confined to this experiment.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from reading_policy import benefit, observation, outcome

FAMILIES = ("direct", "discrete", "continuous", "regularized")
SIZE, ENCODE, HIDDEN = 45, 16, 24


def projections(z, generator):
    """Sliced characteristic-function penalty against independent unit Gaussians."""
    directions = torch.randn(ENCODE, 32, generator=generator)
    projected = z @ F.normalize(directions, dim=0)
    frequencies = torch.linspace(0., 3., 13)
    phase = projected.unsqueeze(-1)*frequencies
    target = torch.exp(-frequencies.square()/2)
    error = (phase.cos().mean(0)-target).square()+phase.sin().mean(0).square()
    return torch.trapezoid(error*target, frequencies).mean()


def decode(logits):
    q, duration, useful, expensive = logits.unbind(-1)
    return torch.stack([q.sigmoid(), F.softplus(duration), useful.sigmoid(), expensive.sigmoid()], -1)


def distance(predictions, target):
    # Continuous readings have fixed observation scales. The two events
    # are Bernoulli observations. Treat this as a composite training score.
    delta = predictions[..., :2]-target[..., :2]
    err = 8*delta[..., 0].square() + 4*delta[..., 1].square()
    prob, truth = torch.broadcast_tensors(predictions[..., 2:], target[..., 2:])
    return err + F.binary_cross_entropy(prob.clamp(1e-6, 1-1e-6), truth, reduction="none").sum(-1)


class Net(nn.Module):
    def __init__(self, family, mean, scale):
        super().__init__()
        self.family = family
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        self.encoder = nn.Sequential(nn.Linear(SIZE, ENCODE), nn.SiLU())
        self.cell = nn.GRUCell(ENCODE+7, HIDDEN)
        self.register_buffer("actions", torch.eye(2))
        widths = dict(direct=(44, 1), discrete=(34, 8), continuous=(27, ENCODE),
                      regularized=(27, ENCODE))
        width, output = widths[family]
        self.branch = nn.Sequential(nn.Linear(HIDDEN+2, width), nn.SiLU(), nn.Linear(width, output))
        if family == "discrete":
            self.emissions = nn.Parameter(torch.randn(8, 4))
        elif family != "direct":
            self.decoder = nn.Linear(ENCODE, 4)

    def initial(self, n=1):
        return torch.zeros(n, HIDDEN), torch.zeros(n, 7)

    def encode(self, x):
        return self.encoder(((x-self.mean)/self.scale).clamp(-6, 6))

    def propose(self, state, encoded):
        h, feedback = state
        h = self.cell(torch.cat([encoded, feedback], -1), h)
        x = torch.cat([h.unsqueeze(1).expand(-1, 2, -1), self.actions.expand(len(h), -1, -1)], -1)
        z = self.branch(x)
        if self.family == "direct":
            return h, z.squeeze(-1), None, None
        if self.family == "discrete":
            distribution = z.softmax(-1)
            # Exact sum over all eight sampled-state alternatives.
            forecast = distribution @ decode(self.emissions)
            return h, benefit(forecast), forecast, distribution
        forecast = decode(self.decoder(z))
        return h, benefit(forecast), forecast, z

    def posterior(self, prior, observed):
        score = distance(decode(self.emissions), observed.unsqueeze(-2))
        return F.log_softmax(prior.clamp_min(1e-12).log()-score, -1).exp()

    def receive(self, proposal, action, result):
        h, value, prediction, z = proposal
        indices = torch.arange(len(h)), (action-1).clamp_min(0)
        active = (action > 0).unsqueeze(-1)
        actual = result[:, :2]
        if self.family == "direct":
            diff = benefit(result)-value[indices]
            innovation = torch.stack([diff, torch.zeros_like(diff)], -1)
        elif self.family == "discrete":
            # Only the selected, already observed outcome can enter memory.
            posterior = self.posterior(z[indices], result)
            corrected = posterior @ decode(self.emissions)[:, :2]
            innovation = corrected-prediction[indices][:, :2]
        else:
            innovation = actual-prediction[indices][:, :2]
        evidence = torch.cat([actual, innovation], -1)*active
        feedback = torch.cat([F.one_hot(action, 3).float(), evidence.detach()], -1)
        return h, feedback

    def losses(self, proposal, observed, future, valid):
        _, value, prediction, z = proposal
        if self.family == "direct":
            return (value-benefit(observed)).square().mean(-1)
        if self.family == "discrete":
            mismatch = distance(decode(self.emissions), observed.unsqueeze(-2))
            return -torch.logsumexp(z.clamp_min(1e-12).log()-mismatch, -1).mean(-1)
        prediction_loss = distance(prediction, observed).mean(-1)
        future_loss = (z-future.detach().unsqueeze(1)).square().mean((1, 2))
        return prediction_loss + valid*future_loss


def batches(traces, steps):
    parts = [trace[i:i+steps] for trace in traces for i in range(0, len(trace), steps)]
    features = torch.zeros(steps+1, len(parts), SIZE)
    present = torch.zeros(steps+1, len(parts))
    truth = torch.zeros(steps, len(parts), 2, 4)
    for b, part in enumerate(parts):
        for i, row in enumerate(part):
            present[i, b] = 1.
            features[i, b] = torch.from_numpy(observation(row))
            truth[i, b] = torch.from_numpy(np.stack([outcome(o) for o in row["outcomes"]]))
    return features, truth, present


def train(traces, family, seed, epochs=90, steps=12):
    torch.manual_seed(seed)
    sequence = torch.Generator().manual_seed(seed+1)
    projections_rng = torch.Generator().manual_seed(seed+2)
    x, target, present = batches(traces, steps)
    valid = present.bool()
    model = Net(family, x[valid].mean(0), x[valid].std(0).clamp_min(.025))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.008)
    size = len(x[0])
    stats = {}
    for epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        enc = model.encode(x)
        choices = torch.randint(3, (steps, size), generator=sequence)
        state = model.initial(size)
        loss = 0.
        for i in range(steps):
            proposal = model.propose(state, enc[i])
            per_case = model.losses(proposal, target[i], enc[i+1], present[i+1])
            loss = loss+(per_case*present[i]).sum()
            action = choices[i]
            selected = target[i, torch.arange(size), (action-1).clamp_min(0)]
            state = model.receive(proposal, action, selected*(action > 0).unsqueeze(1))
        loss = loss/present.sum()
        if family == "regularized":
            loss = loss + .6*projections(enc[valid], projections_rng)
        if not torch.isfinite(loss):
            raise ArithmeticError("nonfinite loss")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.)
        optimizer.step()
        if epoch in (0, epochs-1):
            stats[epoch+1] = round(float(loss.detach()), 7)
    with torch.no_grad():
        spread = model.encode(x[valid]).std(0)
    return model.eval(), dict(losses=stats, parameters=sum(p.numel() for p in model.parameters()),
                              encoder_std=round(float(spread.mean()), 6))


class Acting:
    def __init__(self, model, intervention=None):
        self.model = model
        self.state = model.initial()
        self.intervention = intervention
        self.proposal = None

    @torch.no_grad()
    def decide(self, x, allowed):
        if self.proposal is not None:
            raise ValueError("unsettled previous action")
        source = torch.from_numpy(x).reshape(1, -1)
        self.proposal = self.model.propose(self.state, self.model.encode(source))
        _, values, predictions, z = self.proposal
        if self.intervention == "uniform" and self.model.family == "discrete":
            predictions = decode(self.model.emissions).mean(0).expand(1, 2, -1)
            values = benefit(predictions)
        if self.intervention == "free" and predictions is not None:
            values = values+.08*predictions[..., 1]
        best, which = values[0].max(0)
        action = int(which)+1 if allowed and float(best) > 0 else 0
        data = dict(value=values[0].tolist())
        if predictions is not None:
            data["means"] = predictions[0].tolist()
        if self.model.family == "discrete":
            data["weights"] = z[0].tolist()
        return action, data

    @torch.no_grad()
    def feedback(self, action, result):
        if self.proposal is None:
            raise ValueError("no pending decision")
        if self.intervention == "mute":
            self.state = self.proposal[0], torch.zeros((1, 7))
        else:
            self.state = self.model.receive(self.proposal, torch.tensor([action]),
                                            torch.from_numpy(result).reshape(1, -1))
        self.proposal = None
